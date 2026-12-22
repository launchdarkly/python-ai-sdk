"""Google ADK agent handler.

Gemini Developer API is the default transport. Vertex is an explicit opt-in and never
shares an API key with that path. A failed Gemini call is not retried on Vertex.

Non-Gemini models go through ADK's own ``LiteLlm`` adapter (``provider/model``). That
is ``google.adk.models.lite_llm``, not the LaunchDarkly LiteLLM package.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import inspect
import keyword
import logging
import os
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from launchdarkly_ai_server import (
    NATIVE_TOOL_KEY,
    AiConfigRep,
    NativeTool,
    ProviderHandler,
    SpanMessage,
    SpanMessagePart,
    _config,
    _create_handler,
    _report_spent_usage,
    end_span_once,
    parse_template,
    report_usage,
    set_input_content_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    set_usage_span_attributes,
    text_message,
)
from launchdarkly_ai_server.lifecycle import effective_capture_content
from launchdarkly_ai_server.parameter_forwarding import select_forwarded_parameters
from launchdarkly_ai_server.utils import model_parameters

from . import spans as spanlib
from ._adk_tracing import suppressed
from ._version import PACKAGE_NAME, __version__

#: ``GenerateContentConfig`` generation settings this handler takes from ``model.parameters``.
#: ``max_tokens`` / ``max_completion_tokens`` rename to ``max_output_tokens``; ``stop`` renames
#: to ``stop_sequences``. Credentials, endpoints, ``http_options``, ``safety_settings``,
#: ``labels``, tools, and structured-output fields are never forwarded.
_GENERATE_CONTENT_FORWARDED_KEYS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "max_output_tokens",
        "stop_sequences",
        "presence_penalty",
        "frequency_penalty",
        "seed",
    }
)

try:
    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.models.google_llm import Gemini
    from google.adk.plugins.base_plugin import BasePlugin
    from google.adk.runners import InMemoryRunner
    from google.adk.tools.function_tool import FunctionTool
except ImportError:  # pragma: no cover - unit tests patch these names
    LlmAgent = None
    Gemini = None
    InMemoryRunner = None
    FunctionTool = None

    class BasePlugin:  # type: ignore[no-redef]
        def __init__(self, name: str) -> None:
            self.name = name


try:
    from google.adk.models.lite_llm import LiteLlm
except Exception:  # pragma: no cover - extensions extra, or the package is absent
    LiteLlm = None

try:
    from google.adk.agents.run_config import RunConfig, StreamingMode
except ImportError:  # pragma: no cover
    RunConfig = None
    StreamingMode = None

try:
    from google.adk.events.event import Event
except ImportError:  # pragma: no cover
    Event = None

genai_types: Any
try:
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai_types = None

logger = logging.getLogger(__name__)

_GOOGLE_PROVIDERS = frozenset(
    {"google", "gemini", "vertex", "google-genai", "gcp.gemini"}
)
_AGENT_NAME = "agent"
_APP_NAME = "launchdarkly"

_warned_native_keys: set[str] = set()


class LaunchDarklyTelemetryPlugin(BasePlugin):  # type: ignore[misc]
    """ADK plugin that opens ``chat`` and ``execute_tool`` spans around the runner."""

    def __init__(
        self,
        config: AiConfigRep,
        parent: Any,
        capture_content: bool = False,
        ended: set[int] | None = None,
    ) -> None:
        super().__init__("launchdarkly")
        self.config = config
        self.parent = parent
        self.capture_content = capture_content
        self._ended: set[int] = ended if ended is not None else set()
        self._tool_spans: dict[str, Any] = {}
        self._model_span: Any = None
        self._native_stubs: dict[str, Any] = {}
        self._instruction = ""
        self._user_text = ""

    def bind_turn(self, instruction: str, user_text: str, handlers: Any) -> None:
        self._instruction = instruction
        self._user_text = user_text
        self._native_stubs = native_stubs(handlers)

    async def before_model_callback(
        self, *, callback_context: Any, llm_request: Any
    ) -> None:
        # One model call is in flight per agent run; a stale span means the last call never
        # reported back, so it is abandoned rather than overwritten.
        if self._model_span is not None:
            spanlib.abandon_open_spans([self._model_span])
        span = spanlib.start_model_span(self.config, self.parent)
        messages = _request_messages(llm_request, self._user_text)
        set_input_content_attributes(
            span,
            self.capture_content,
            system_instructions=self._instruction or None,
            messages=messages,
        )
        self._model_span = span

    async def after_model_callback(
        self, *, callback_context: Any, llm_response: Any
    ) -> None:
        # In SSE mode ADK calls this once per partial chunk, then once with the whole response.
        if getattr(llm_response, "partial", False):
            return
        span, self._model_span = self._model_span, None
        if span is None:
            return
        output = event_text(llm_response)
        if output:
            set_output_content_attributes(
                span, self.capture_content, [text_message("assistant", output)]
            )
        prompt, candidates, _total = spanlib.usage_counts(
            getattr(llm_response, "usage_metadata", None)
        )
        usage = spanlib.span_usage_from_counts(prompt, candidates)
        finish_reason = spanlib.finish_reason_of(llm_response)
        error_code = getattr(llm_response, "error_code", None)
        error_message = getattr(llm_response, "error_message", None)
        if error_code or error_message:
            # Keep usage / finish reason on a failed chat span (blocked prompt, empty stop).
            span.set_attribute("gen_ai.response.model", spanlib.model_name(self.config))
            set_usage_span_attributes(span, usage)
            if finish_reason:
                span.set_attribute("gen_ai.response.finish_reasons", [finish_reason])
            if spanlib.is_cancelled_response(llm_response):
                end_span_once(span, self._ended, cancelled=True)
                return
            detail = str(error_message or error_code or "unknown error")
            spanlib.fail_span(
                span,
                AdkErrorEvent(f"ADK model error ({error_code or 'unknown'}): {detail}"),
            )
            return
        spanlib.finish_model_span(span, self.config, usage, finish_reason)

    async def on_model_error_callback(
        self, *, callback_context: Any, llm_request: Any, error: Exception
    ) -> None:
        span, self._model_span = self._model_span, None
        spanlib.fail_span(span, error)

    async def before_tool_callback(
        self, *, tool: Any, tool_args: Any, tool_context: Any
    ) -> None:
        name = str(getattr(tool, "name", "") or "tool")
        call_id = _call_id(tool_context, name)
        self._tool_spans[call_id] = spanlib.start_tool_span(name, call_id, self.parent)
        stub = self._native_stubs.get(name)
        if callable(stub):
            stub()

    async def after_tool_callback(
        self, *, tool: Any, tool_args: Any, tool_context: Any, result: Any
    ) -> None:
        name = str(getattr(tool, "name", "") or "tool")
        call_id = _call_id(tool_context, name)
        span = self._tool_spans.pop(call_id, None)
        set_tool_call_content_attributes(
            span, self.capture_content, arguments=tool_args, result=result
        )
        spanlib.succeed_span(span)

    async def on_tool_error_callback(
        self, *, tool: Any, tool_args: Any, tool_context: Any, error: BaseException
    ) -> dict[str, str]:
        name = str(getattr(tool, "name", "") or "tool")
        call_id = _call_id(tool_context, name)
        span = self._tool_spans.pop(call_id, None) or spanlib.start_tool_span(
            name, call_id, self.parent
        )
        spanlib.fail_span(span, error, error_type="tool_error")
        return {"error": str(error)}

    def abandon_open_spans(self) -> None:
        spanlib.abandon_open_spans(self._open_spans(), self._ended)
        self._tool_spans.clear()
        self._model_span = None

    def close_open_spans(self, err: BaseException) -> None:
        for span in self._tool_spans.values():
            spanlib.fail_span(span, err, self._ended, error_type="tool_error")
        self._tool_spans.clear()
        if self._model_span is not None:
            spanlib.fail_span(self._model_span, err, self._ended)
            self._model_span = None

    def _open_spans(self) -> list[Any]:
        spans = list(self._tool_spans.values())
        if self._model_span is not None:
            spans.append(self._model_span)
        return spans


def _history_contents(history: list[dict[str, Any]] | None) -> list[Any]:
    """Prior turns as ADK contents. Image bytes are raw, not a data URL.

    System turns are dropped: system text belongs on the agent instruction.
    A turn whose blocks are all skipped (for example URL-only images) is omitted
    rather than seeded as an empty parts list.
    """
    contents: list[Any] = []
    for message in history or []:
        if message.get("role") == "system":
            continue
        parts = _parts(message.get("content"))
        if not parts:
            continue
        role = "model" if message.get("role") == "assistant" else "user"
        contents.append(_content(role, parts))
    return contents


def create_google_adk_agents_handler(
    *,
    api_key: str | None = None,
    use_vertexai: bool = False,
    project: str | None = None,
    location: str | None = None,
    model: Any = None,
    capture_content: bool | None = None,
) -> ProviderHandler:
    """Builds a wildcard agent handler. Vertex project and location are required up front."""
    report_usage(
        "google-adk-agents.createGoogleAdkAgentsHandler", PACKAGE_NAME, __version__
    )
    return _create_google_adk_agents_handler(
        api_key=api_key,
        use_vertexai=use_vertexai,
        project=project,
        location=location,
        model=model,
        capture_content=capture_content,
    )


def _create_google_adk_agents_handler(
    *,
    api_key: str | None = None,
    use_vertexai: bool = False,
    project: str | None = None,
    location: str | None = None,
    model: Any = None,
    capture_content: bool | None = None,
) -> ProviderHandler:
    """Non-reporting :func:`create_google_adk_agents_handler`, used by this package's wrappers."""
    project, location = vertex_target(use_vertexai, project, location)

    async def _run(
        cfg: AiConfigRep,
        user_input: str | None = None,
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        variables = variables or {}
        ended: set[int] = set()
        capture = effective_capture_content(capture_content)
        instruction = _instruction(cfg, variables)
        root = spanlib.start_root_span(cfg, variables, capture_content=capture)
        plugin = LaunchDarklyTelemetryPlugin(
            cfg, spanlib.parent_context_of(root), capture, ended
        )
        settled = False
        usage: dict[str, int] = _zero_usage()
        try:
            if capture:
                set_input_content_attributes(
                    root,
                    True,
                    system_instructions=instruction or None,
                    messages=[text_message("user", user_input or "")],
                )
            output = await _execute(
                cfg,
                user_input,
                tool_handlers,
                variables,
                history,
                plugin,
                instruction=instruction,
                api_key=api_key,
                use_vertexai=use_vertexai,
                project=project,
                location=location,
                model=model,
                output_schema=cfg.get("outputFormat"),
                usage=usage,
            )
            if capture:
                set_output_content_attributes(
                    root, True, [text_message("assistant", output)]
                )
            spanlib.finish_root_span(
                root,
                cfg,
                spanlib.span_usage_from_counts(usage["input"], usage["output"]),
            )
            spanlib.succeed_span(root)
            ended.add(id(root))
            settled = True
            return {"output": output, "usage": usage}
        except asyncio.CancelledError as err:
            settled = True
            plugin.close_open_spans(err)
            if usage["total"] > 0:
                spanlib.finish_root_span(
                    root,
                    cfg,
                    spanlib.span_usage_from_counts(usage["input"], usage["output"]),
                )
            spanlib.fail_span(root, err, ended)
            raise
        except Exception as err:
            settled = True
            plugin.close_open_spans(err)
            if usage["total"] > 0:
                spanlib.finish_root_span(
                    root,
                    cfg,
                    spanlib.span_usage_from_counts(usage["input"], usage["output"]),
                )
            spanlib.fail_span(root, err, ended)
            raise
        finally:
            plugin.abandon_open_spans()
            if not settled and id(root) not in ended:
                if usage["total"] > 0:
                    spanlib.finish_root_span(
                        root,
                        cfg,
                        spanlib.span_usage_from_counts(usage["input"], usage["output"]),
                    )
                end_span_once(root, ended, cancelled=True)
            _report_spent_usage(
                variables,
                spanlib.span_usage_from_counts(usage["input"], usage["output"])
                if usage["total"] > 0
                else None,
            )

    async def _stream(
        cfg: AiConfigRep,
        user_input: str | None = None,
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> Any:
        variables = variables or {}
        ended: set[int] = set()
        capture = effective_capture_content(capture_content)
        instruction = _instruction(cfg, variables)
        root = spanlib.start_root_span(cfg, variables, capture_content=capture)
        plugin = LaunchDarklyTelemetryPlugin(
            cfg, spanlib.parent_context_of(root), capture, ended
        )
        settled = False
        usage: dict[str, int] = _zero_usage()
        try:
            if capture:
                set_input_content_attributes(
                    root,
                    True,
                    system_instructions=instruction or None,
                    messages=[text_message("user", user_input or "")],
                )
            runner, session, user_id = await _open_run(
                cfg,
                user_input,
                tool_handlers,
                variables,
                history,
                plugin,
                instruction=instruction,
                api_key=api_key,
                use_vertexai=use_vertexai,
                project=project,
                location=location,
                model=model,
                output_schema=None,
            )
            output = ""
            turn_had_partials = False
            adk_error: AdkErrorEvent | asyncio.CancelledError | None = None
            async for event in suppressed(
                runner.run_async(
                    user_id=user_id,
                    session_id=session.id,
                    new_message=_user_message(user_input),
                    run_config=_sse_run_config(),
                )
            ):
                text = event_text(event)
                if getattr(event, "partial", False):
                    if text:
                        yield {"type": "chunk", "text": text}
                        output += text
                        turn_had_partials = True
                    continue
                usage = _add_usage(usage, event)
                if _is_final(event) and text and not turn_had_partials:
                    yield {"type": "chunk", "text": text}
                    output += text
                turn_had_partials = False
                adk_error = _detect_error_event(event) or adk_error
            if adk_error is not None:
                raise adk_error
            if capture:
                set_output_content_attributes(
                    root, True, [text_message("assistant", output)]
                )
            spanlib.finish_root_span(
                root,
                cfg,
                spanlib.span_usage_from_counts(usage["input"], usage["output"]),
            )
            spanlib.succeed_span(root)
            ended.add(id(root))
            settled = True
            yield {"type": "done", "output": output, "usage": usage}
        except asyncio.CancelledError as err:
            settled = True
            plugin.close_open_spans(err)
            if usage["total"] > 0:
                spanlib.finish_root_span(
                    root,
                    cfg,
                    spanlib.span_usage_from_counts(usage["input"], usage["output"]),
                )
            spanlib.fail_span(root, err, ended)
            raise
        except Exception as err:
            settled = True
            plugin.close_open_spans(err)
            if usage["total"] > 0:
                spanlib.finish_root_span(
                    root,
                    cfg,
                    spanlib.span_usage_from_counts(usage["input"], usage["output"]),
                )
            spanlib.fail_span(root, err, ended)
            raise
        finally:
            plugin.abandon_open_spans()
            if not settled and id(root) not in ended:
                if usage["total"] > 0:
                    spanlib.finish_root_span(
                        root,
                        cfg,
                        spanlib.span_usage_from_counts(usage["input"], usage["output"]),
                    )
                spanlib.abandon_open_spans([root], ended)
            _report_spent_usage(
                variables,
                spanlib.span_usage_from_counts(usage["input"], usage["output"])
                if usage["total"] > 0
                else None,
            )

    return _create_handler(
        ("*", "agent"), _run, _stream, capture_content=capture_content
    )


def google_adk_agents(
    config_key: str,
    user_input: str,
    context: Any,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper: one wildcard ADK handler and ``config().invoke()``."""
    report_usage("google-adk-agents.googleAdkAgents", PACKAGE_NAME, __version__)
    variables = kwargs.pop("variables", None)
    capture_content = kwargs.pop("capture_content", None)
    api_key = kwargs.pop("api_key", None)
    use_vertexai = kwargs.pop("use_vertexai", False)
    project = kwargs.pop("project", None)
    location = kwargs.pop("location", None)
    model = kwargs.pop("model", None)
    return _config(
        key=config_key,
        handler=_create_google_adk_agents_handler(
            api_key=api_key,
            use_vertexai=use_vertexai,
            project=project,
            location=location,
            model=model,
            capture_content=capture_content,
        ),
        **kwargs,
    ).invoke(user_input, context, variables=variables)


async def _execute(
    cfg: AiConfigRep,
    user_input: str | None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None,
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None,
    plugin: LaunchDarklyTelemetryPlugin,
    *,
    api_key: str | None,
    use_vertexai: bool,
    project: str | None,
    location: str | None,
    model: Any,
    output_schema: Any,
    instruction: str,
    usage: dict[str, int],
) -> str:
    """Runs the agent and accumulates usage into the caller's *usage* dict."""
    runner, session, user_id = await _open_run(
        cfg,
        user_input,
        tool_handlers,
        variables,
        history,
        plugin,
        instruction=instruction,
        api_key=api_key,
        use_vertexai=use_vertexai,
        project=project,
        location=location,
        model=model,
        output_schema=output_schema,
    )
    output = ""
    adk_error: AdkErrorEvent | asyncio.CancelledError | None = None
    async for event in suppressed(
        runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=_user_message(user_input),
        )
    ):
        if getattr(event, "partial", False):
            continue
        added = _add_usage(usage, event)
        usage["input"] = added["input"]
        usage["output"] = added["output"]
        usage["total"] = added["total"]
        if _is_final(event):
            output = event_text(event)
        adk_error = _detect_error_event(event) or adk_error
    if adk_error is not None:
        raise adk_error
    return output


_ADK_REQUIRED = "google-adk is required: install google-adk[extensions]>=2.9.2"


def require_adk(*needed: Any) -> None:
    """google-adk is not a declared dependency, so a missing install fails here, not as a TypeError.

    Callers pass the ADK names they are about to use, each ``None`` when the import failed.
    """
    if any(name is None for name in needed):
        raise RuntimeError(_ADK_REQUIRED)


async def _open_run(
    cfg: AiConfigRep,
    user_input: str | None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None,
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None,
    plugin: LaunchDarklyTelemetryPlugin,
    *,
    api_key: str | None,
    use_vertexai: bool,
    project: str | None,
    location: str | None,
    model: Any,
    output_schema: Any,
    instruction: str,
) -> tuple[Any, Any, str]:
    require_adk(LlmAgent, InMemoryRunner, FunctionTool)
    resolved = _resolve_model(
        cfg,
        model,
        api_key=api_key,
        use_vertexai=use_vertexai,
        project=project,
        location=location,
    )
    agent_kwargs: dict[str, Any] = {
        "name": _AGENT_NAME,
        "model": resolved,
        "instruction": instruction,
        "tools": _tools(cfg, tool_handlers),
    }
    if output_schema is not None:
        agent_kwargs["output_schema"] = normalize_output_schema(output_schema)
    generate_content_config = _generate_content_config(cfg)
    if generate_content_config is not None:
        agent_kwargs["generate_content_config"] = generate_content_config
    plugin.bind_turn(instruction, user_input or "", tool_handlers)
    agent = LlmAgent(**agent_kwargs)
    runner = InMemoryRunner(agent, app_name=_APP_NAME, plugins=[plugin])
    user_id = _user_id(variables)
    session = await runner.session_service.create_session(
        app_name=_APP_NAME, user_id=user_id
    )
    turns = _config_turns(cfg, variables) + list(history or [])
    for content in _history_contents(turns):
        await runner.session_service.append_event(
            session, _session_event(content, _AGENT_NAME)
        )
    return runner, session, user_id


def _config_turns(cfg: AiConfigRep, variables: dict[str, Any]) -> list[dict[str, Any]]:
    """The variation's own user and assistant turns, templated, seeded ahead of history."""
    if cfg.get("instructions"):
        return []
    turns: list[dict[str, Any]] = []
    for message in cfg.get("messages") or []:
        content = message.get("content")
        if isinstance(content, str):
            content = parse_template(content, variables)
        turns.append({"role": message.get("role"), "content": content})
    return turns


def _generate_content_config(cfg: AiConfigRep) -> dict[str, Any] | None:
    """Allowlisted ``model.parameters`` as a Gemini ``GenerateContentConfig`` dict.

    Renames ``max_tokens`` / ``max_completion_tokens`` to ``max_output_tokens`` and ``stop`` to
    ``stop_sequences``. Returns ``None`` when nothing allowlisted is set, so ``LlmAgent`` is
    constructed exactly as before.
    """
    params = dict(model_parameters(cfg))
    if "max_output_tokens" not in params:
        # An explicit max_output_tokens wins, then max_completion_tokens, then max_tokens.
        if "max_completion_tokens" in params:
            params["max_output_tokens"] = params.pop("max_completion_tokens")
        elif "max_tokens" in params:
            params["max_output_tokens"] = params.pop("max_tokens")
    if "stop_sequences" not in params and "stop" in params:
        params["stop_sequences"] = params.pop("stop")
    forwarded = select_forwarded_parameters(params, _GENERATE_CONTENT_FORWARDED_KEYS)
    return forwarded or None


def _resolve_model(
    cfg: AiConfigRep,
    injected: Any,
    *,
    api_key: str | None,
    use_vertexai: bool,
    project: str | None,
    location: str | None,
) -> Any:
    if injected is not None:
        if callable(injected) and not isinstance(injected, type):
            return injected(cfg)
        return injected
    provider = str((cfg.get("provider") or {}).get("name") or "")
    name = str((cfg.get("model") or {}).get("name") or "")
    provider_key = provider.lower()
    # Empty provider stays on Gemini, matching ``serving_provider``. Only a
    # non-empty non-Google name (or an already-slashed model id) uses LiteLLM.
    if "/" in name or (provider_key and provider_key not in _GOOGLE_PROVIDERS):
        model_id = name if "/" in name else f"{provider_key}/{name}"
        if LiteLlm is None:
            raise RuntimeError(
                "Non-Gemini models require LiteLLM (install google-adk[extensions])"
            )
        return LiteLlm(model=model_id)
    if use_vertexai:
        client_kwargs: dict[str, Any] = {
            "vertexai": True,
            "project": project,
            "location": location,
        }
    else:
        # Pinned so GOOGLE_GENAI_USE_VERTEXAI in the environment cannot move the client to Vertex.
        client_kwargs = {"vertexai": False}
        if api_key:
            client_kwargs["api_key"] = api_key
    require_adk(Gemini)
    return Gemini(model=name, client_kwargs=client_kwargs)


def _sse_run_config() -> Any:
    """ADK defaults to ``StreamingMode.NONE``, which yields no partial events at all."""
    if RunConfig is None or StreamingMode is None:
        return None
    return RunConfig(streaming_mode=StreamingMode.SSE)


def vertex_target(
    use_vertexai: bool, project: str | None, location: str | None
) -> tuple[str | None, str | None]:
    """Vertex project and location, from the arguments or the environment. Required for Vertex."""
    if not use_vertexai:
        return project, location
    project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = location or os.environ.get("GOOGLE_CLOUD_LOCATION")
    if not project or not location:
        raise ValueError(
            "Vertex mode requires a Google Cloud project and location "
            "(arguments or GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION)"
        )
    return project, location


def _instruction(cfg: AiConfigRep, variables: dict[str, Any]) -> str:
    raw = cfg.get("instructions")
    if not raw:
        parts = [
            message.get("content", "")
            for message in cfg.get("messages") or []
            if message.get("role") == "system"
            and isinstance(message.get("content"), str)
        ]
        raw = "\n\n".join(parts)
    return parse_template(str(raw or ""), variables)


def normalize_output_schema(schema: Any) -> Any:
    """Copy a JSON schema and mark every property required."""
    if not isinstance(schema, dict):
        return schema
    copied = copy.deepcopy(schema)
    properties = copied.get("properties")
    if isinstance(properties, dict):
        # Every property is required; an authored partial list does not survive.
        copied["required"] = list(properties)
        copied.setdefault("additionalProperties", False)
    return copied


def native_of(func: Any) -> NativeTool | None:
    if isinstance(func, NativeTool):
        return func
    native = getattr(func, NATIVE_TOOL_KEY, None)
    return native if isinstance(native, NativeTool) else None


def native_stubs(handlers: dict[str, Any] | None) -> dict[str, Any]:
    stubs: dict[str, Any] = {}
    for key, func in (handlers or {}).items():
        native = native_of(func)
        if native is None or not callable(func):
            continue
        stubs[native.tool_name] = func
        stubs[str(key)] = func
    return stubs


def _tools(
    cfg: AiConfigRep, handlers: Mapping[str, Callable[..., Any] | NativeTool] | None
) -> list[Any]:
    catalog = cfg.get("tools") or {}
    built: list[Any] = []
    for key, spec in catalog.items():
        info = spec if isinstance(spec, dict) else {}
        name = str(info.get("name") or key)
        func = (handlers or {}).get(name) or (handlers or {}).get(key)
        if func is None:
            continue
        native = native_of(func)
        if native is not None:
            builtin = builtin_tool(native.tool_name)
            if builtin is not None:
                built.append(builtin)
            elif native.tool_name not in _warned_native_keys:
                _warned_native_keys.add(native.tool_name)
                logger.warning(
                    "Unknown NativeTool key %r — no ADK built-in found; skipping",
                    native.tool_name,
                )
            continue
        built.append(
            make_function_tool(
                FunctionTool,
                func,
                name=name,
                description=str(info.get("description") or ""),
                parameters=info.get("parameters"),
            )
        )
    return built


def _takes_an_argument(func: Any) -> bool:
    """Whether *func* can be called with one positional argument.

    A handler that takes none keeps working when the model sends no arguments. A callable whose
    signature cannot be read is treated as taking none, which is how it was called before.
    """
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in parameters
    )


def adapt_handler(func: Any, name: str, parameters: Any = None) -> Any:
    """ADK calls tools with keywords. Handlers always receive one dict argument.

    ADK drops every argument not named in the callable's signature, so the adapter carries a
    signature built from the tool's JSON schema when there is one. The handler is always
    called with a single dict of keyword arguments, matching the convention used by every
    sibling handler package.
    """

    def _call(*args: Any, **kwargs: Any) -> Any:
        if kwargs and not args:
            return func(kwargs)
        if args and not kwargs:
            return func(args[0] if len(args) == 1 else args)
        if not args and not kwargs:
            return func({}) if _takes_an_argument(func) else func()
        return func(kwargs)

    if inspect.iscoroutinefunction(func):
        adapted: Any = _async_adapter(_call)
    else:
        adapted = _sync_adapter(_call)
    adapted.__name__ = name
    adapted.__doc__ = inspect.getdoc(func) or ""
    signature = _schema_signature(parameters)
    if signature is not None:
        adapted.__signature__ = signature
    return adapted


def _schema_signature(parameters: Any) -> inspect.Signature | None:
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    if not isinstance(properties, dict):
        return None
    required = set(parameters.get("required") or [])
    # Limit: a property name that is not a Python identifier cannot be a parameter, so ADK
    # drops that argument. Upgrade to a BaseTool subclass if such schemas show up.
    return inspect.Signature(
        [
            inspect.Parameter(
                key,
                inspect.Parameter.KEYWORD_ONLY,
                **({} if key in required else {"default": None}),
            )
            for key in properties
            if key.isidentifier() and not keyword.iskeyword(key)
        ]
    )


def _sync_adapter(call: Any) -> Any:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return call(*args, **kwargs)

    return wrapped


def _async_adapter(call: Any) -> Any:
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        return await call(*args, **kwargs)

    return wrapped


def make_function_tool(
    function_tool: Any,
    func: Any,
    *,
    name: str,
    description: str = "",
    parameters: Any = None,
) -> Any:
    adapted = adapt_handler(func, name, parameters)
    try:
        return function_tool(
            adapted, name=name, description=description, parameters=parameters
        )
    except TypeError:
        tool = function_tool(adapted)
        for attr, value in (
            ("name", name),
            ("description", description),
            ("parameters", parameters),
        ):
            try:
                setattr(tool, attr, value)
            except Exception:
                continue
        declaration = _declaration(name, description, parameters)
        if declaration is not None:
            # ADK's FunctionTool takes no schema and would infer one from the adapter.
            tool._get_declaration = lambda: declaration.model_copy(deep=True)
        return tool


def _declaration(name: str, description: str, parameters: Any) -> Any:
    if genai_types is None or not isinstance(parameters, dict):
        return None
    return genai_types.FunctionDeclaration(
        name=name, description=description, parameters_json_schema=parameters
    )


def builtin_tool(name: str) -> Any:
    try:
        import google.adk.tools as tools
    except ImportError:
        return None
    exported = getattr(tools, name, None)
    if exported is None or exported is FunctionTool:
        return None
    return exported


def _call_id(tool_context: Any, fallback: str) -> str:
    for attr in ("function_call_id", "functionCallId"):
        value = (
            tool_context.get(attr)
            if isinstance(tool_context, dict)
            else getattr(tool_context, attr, None)
        )
        if value:
            return str(value)
    return fallback


def _user_id(variables: dict[str, Any]) -> str:
    context = variables.get("ldContext")
    if isinstance(context, dict) and context.get("key"):
        return str(context["key"])
    return "user"


def _user_message(user_input: str | None) -> Any:
    return _content("user", [_text_part(user_input or "")])


def _session_event(content: Any, agent_name: str) -> Any:
    """A seeded turn. Model turns are authored by the agent itself: ADK rewrites an event from
    any other author into a "For context:" user turn, so the model would not see it as its own."""
    role = getattr(content, "role", None) or "user"
    author = agent_name if role == "model" else role
    if Event is not None:
        try:
            return Event(author=author, content=content)
        except Exception:
            pass
    return SimpleNamespace(author=author, content=content)


def _request_messages(llm_request: Any, user_text: str) -> list[Any]:
    """The composed conversation for the model span input.

    ``llm_request.contents`` holds the session turns and the current user turn, including
    tool-continuation turns (function-call / function-response) even when those turns have
    no text parts. Falls back to the bound user text when the request has no contents.
    """
    messages: list[Any] = []
    contents = getattr(llm_request, "contents", None)
    for content in contents or []:
        role = (
            content.get("role")
            if isinstance(content, dict)
            else getattr(content, "role", None)
        )
        parts = _content_span_parts(content)
        if not parts:
            continue
        has_tool_response = any(part.type == "tool_call_response" for part in parts)
        has_tool_call = any(part.type == "tool_call" for part in parts)
        if has_tool_response and not has_tool_call:
            role_name = "tool"
        elif role in ("model", "assistant") or has_tool_call:
            role_name = "assistant"
        else:
            role_name = "user"
        messages.append(SpanMessage(role=role_name, parts=parts))
    if not messages and user_text:
        messages = [text_message("user", user_text)]
    return messages


def _content_span_parts(content: Any) -> list[SpanMessagePart]:
    raw_parts = (
        content.get("parts")
        if isinstance(content, dict)
        else getattr(content, "parts", None)
    )
    parts: list[SpanMessagePart] = []
    for part in raw_parts or []:
        text = _part_attr(part, "text")
        if text:
            parts.append(SpanMessagePart(type="text", content=str(text)))
            continue
        function_call = _part_attr(part, "function_call")
        if function_call is not None:
            call_id = _part_attr(function_call, "id")
            parts.append(
                SpanMessagePart(
                    type="tool_call",
                    name=str(_part_attr(function_call, "name") or ""),
                    arguments=_part_attr(function_call, "args"),
                    id=str(call_id) if call_id else None,
                )
            )
            continue
        function_response = _part_attr(part, "function_response")
        if function_response is not None:
            call_id = _part_attr(function_response, "id")
            parts.append(
                SpanMessagePart(
                    type="tool_call_response",
                    id=str(call_id) if call_id else None,
                    result=_part_attr(function_response, "response"),
                )
            )
    return parts


def _part_attr(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def event_text(event: Any) -> str:
    content = getattr(event, "content", None)
    if content is None and isinstance(event, dict):
        content = event.get("content")
    parts = getattr(content, "parts", None) if content is not None else None
    if parts is None and isinstance(content, dict):
        parts = content.get("parts")
    texts: list[str] = []
    for part in parts or []:
        text = (
            part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
        )
        if text:
            texts.append(str(text))
    return "".join(texts)


def _is_final(event: Any) -> bool:
    if getattr(event, "partial", False):
        return False
    checker = getattr(event, "is_final_response", None)
    if callable(checker):
        return bool(checker())
    return True


class AdkErrorEvent(RuntimeError):
    """An ADK event carried an ``error_code`` or ``error_message``, signalling the
    model blocked the request or returned an empty response without raising. A response that
    is a cancellation (see :func:`spans.is_cancelled_response`) comes back as a
    ``CancelledError`` instead, so the run ends as cancelled rather than failed."""

    pass


def _detect_error_event(event: Any) -> AdkErrorEvent | asyncio.CancelledError | None:
    """Return an :class:`AdkErrorEvent` when ADK yields a final event with error fields.

    Some failure modes (safety block, empty response, content filter) surface as a final
    event with error fields set, rather than as a raised exception. The caller defers the
    raise until after the event loop finishes so that if ADK re-raises the original
    exception, it propagates instead of being replaced by an ``AdkErrorEvent``.
    """
    if getattr(event, "partial", False):
        return None
    error_code = getattr(event, "error_code", None)
    error_message = getattr(event, "error_message", None)
    if error_code or error_message:
        detail = str(error_message or error_code or "unknown error")
        if spanlib.is_cancelled_response(event):
            return asyncio.CancelledError(
                f"ADK event cancelled ({error_code or 'unknown'}): {detail}"
            )
        return AdkErrorEvent(f"ADK event error ({error_code or 'unknown'}): {detail}")
    return None


def _zero_usage() -> dict[str, int]:
    return {"input": 0, "output": 0, "total": 0}


def _add_usage(usage: dict[str, int], event: Any) -> dict[str, int]:
    prompt, candidates, total = spanlib.usage_counts(
        getattr(event, "usage_metadata", None)
    )
    return {
        "input": usage["input"] + prompt,
        "output": usage["output"] + candidates,
        "total": usage["total"] + total,
    }


def _parts(content: Any) -> list[Any]:
    if isinstance(content, str):
        return [_text_part(content)]
    if not isinstance(content, list):
        return [_text_part("")]
    parts: list[Any] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(_text_part(str(block.get("text") or "")))
        elif block.get("type") == "image":
            source = block.get("source") or {}
            if source.get("type") != "base64" or not source.get("data"):
                # A URL image is not silently fetched; only inline bytes are mapped.
                continue
            raw = base64.b64decode(str(source["data"]))
            parts.append(_image_part(str(source.get("media_type") or "image/png"), raw))
    return parts


def _text_part(text: str) -> Any:
    if genai_types is not None:
        return genai_types.Part(text=text)
    return SimpleNamespace(text=text, inline_data=None)


def _image_part(mime_type: str, data: bytes) -> Any:
    if genai_types is not None:
        return genai_types.Part(
            inline_data=genai_types.Blob(mime_type=mime_type, data=data)
        )
    return SimpleNamespace(
        text=None, inline_data=SimpleNamespace(mime_type=mime_type, data=data)
    )


def _content(role: str, parts: list[Any]) -> Any:
    if genai_types is not None:
        return genai_types.Content(role=role, parts=parts)
    return SimpleNamespace(role=role, parts=parts)
