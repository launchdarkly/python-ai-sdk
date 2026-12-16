from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

from agents import ModelSettings, RunConfig
from agents.agent_output import AgentOutputSchemaBase
from agents.extensions.models.litellm_model import LitellmModel
from agents.lifecycle import RunHooksBase
from openai.types.shared import Reasoning
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from pydantic import ValidationError

from launchdarkly_ai_server import (
    AiConfigRep,
    LDContext,
    NativeTool,
    ProviderHandler,
    SpanUsage,
    _config,
    _create_handler,
    _report_spent_usage,
    _set_error_attributes,
    content_to_text,
    end_span_once,
    image_block_to_url,
    is_function_tool,
    parse_template,
    report_usage,
    set_input_content_attributes,
    set_ld_span_attributes,
    set_model_identity_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    set_usage_span_attributes,
    text_message,
)
from launchdarkly_ai_server.lifecycle import effective_capture_content
from launchdarkly_ai_server.parameter_forwarding import select_forwarded_parameters
from launchdarkly_ai_server.utils import litellm_model_name, model_parameters

from ._version import PACKAGE_NAME, __version__

ModelFactory = Callable[[str, dict[str, Any]], Any]

#: Every field ``agents.ModelSettings`` declares, classified by hand into exactly one of: forwarded
#: (below) or excluded. These are the fields ``LitellmModel`` actually sends to
#: ``litellm.acompletion``. ``max_turns`` is not a ``ModelSettings`` field: it is read separately
#: for ``Runner.run``. ``TestModelSettingsAcceptsExactlyTheseFields`` in this package's tests
#: asserts this classification stays exhaustive as the SDK's own dataclass changes.
_MODEL_SETTINGS_FORWARDED_KEYS = frozenset(
    {
        "frequency_penalty",
        "max_tokens",
        "parallel_tool_calls",
        "presence_penalty",
        "reasoning",
        "temperature",
        "tool_choice",
        "top_p",
    }
)

#: Forwarded keys whose value must be an object. A config value of any other type is malformed
#: and dropped rather than passed to ``ModelSettings``.
_MODEL_SETTINGS_MAPPING_KEYS = frozenset({"reasoning"})

#: Declared by ``ModelSettings`` but never forwarded, and why:
#: * ``verbosity``: ``LitellmModel`` never reads it, so it would be silently dropped.
#: * ``context_management``, ``truncation``: server-side state.
#: * ``store``, ``prompt_cache_retention``: data retention.
#: * ``metadata``: identity and attribution. ``LitellmModel`` passes it to ``acompletion``.
#: * ``include_usage``: runtime wiring. It changes how usage is reported back to the handler.
#: * ``response_include``, ``top_logprobs``: API-shape switch. They add output the handler does not
#:   read.
#: * ``retry``: client/connection configuration.
#: * ``extra_headers``, ``extra_query``, ``extra_body``, ``extra_args``: raw request overrides.
#:   ``extra_args`` is merged straight into the ``acompletion`` call, where it would reach
#:   ``api_base``, ``mock_response`` and the rest.
#:
#: Named for the drift test and for review, not read at runtime.
_MODEL_SETTINGS_EXCLUDED_KEYS = frozenset(
    {
        "verbosity",
        "context_management",
        "truncation",
        "store",
        "prompt_cache_retention",
        "metadata",
        "include_usage",
        "response_include",
        "top_logprobs",
        "retry",
        "extra_headers",
        "extra_query",
        "extra_body",
        "extra_args",
    }
)
_RUN_CONFIG = RunConfig(tracing_disabled=True)


def _json_schema(output_format: dict[str, Any]) -> dict[str, Any]:
    """Coerce an AI Config outputFormat into a JSON Schema object.

    LaunchDarkly stores structured-output metadata with ``type: json_schema``. Providers require
    a real JSON Schema root type, so that sentinel is rewritten to ``object``.
    """
    schema = dict(output_format)
    if schema.get("type") in (None, "json_schema", "json"):
        schema["type"] = "object"
    return schema


class _JsonSchemaOutput(AgentOutputSchemaBase):
    """Agents SDK output type that keeps the evaluated JSON Schema without looking like a dict.

    Inheriting from ``dict`` made ``isinstance(output_type, dict)`` true, so the SDK treated the
    envelope as the schema itself and OpenAI rejected ``type: json_schema``.
    """

    def __init__(self, schema: dict[str, Any]) -> None:
        self._schema = schema

    def __getitem__(self, key: str) -> Any:
        if key != "schema":
            raise KeyError(key)
        return self._schema

    def is_plain_text(self) -> bool:
        return False

    def name(self) -> str:
        return "output"

    def json_schema(self) -> dict[str, Any]:
        return self._schema

    def is_strict_json_schema(self) -> bool:
        return False

    def validate_json(self, json_str: str) -> Any:
        return json.loads(json_str)


def _model_config(config_value: AiConfigRep) -> tuple[str, dict[str, Any]]:
    """The model name and the forwarded ``model.parameters``: the ``ModelSettings`` keys plus
    ``max_turns`` for the run. The handler and the native graph both call this, so they forward
    the same keys."""
    parameters = select_forwarded_parameters(
        model_parameters(config_value),
        _MODEL_SETTINGS_FORWARDED_KEYS | {"max_turns"},
        mapping_keys=_MODEL_SETTINGS_MAPPING_KEYS,
    )
    return litellm_model_name(config_value), parameters


def _litellm_model(
    name: str, *, base_url: str | None = None, api_key: str | None = None
) -> Any:
    # Connection settings come from the handler, never from model.parameters.
    kwargs: dict[str, Any] = {"model": name}
    if base_url is not None:
        kwargs["base_url"] = base_url
    if api_key is not None:
        kwargs["api_key"] = api_key
    return LitellmModel(**kwargs)


def _model_settings(parameters: dict[str, Any]) -> ModelSettings:
    """Builds ``ModelSettings`` from the forwarded parameters.

    ``reasoning`` keeps only ``effort``, rebuilt as the SDK's ``Reasoning`` type: ``LitellmModel``
    sends it as ``reasoning_effort`` and logs a warning on every call that also sets ``summary``.
    A ``reasoning`` with no ``effort``, or one the ``Reasoning`` type rejects, is dropped. ``tool_choice`` is forwarded only as a string;
    ``ModelSettings`` rejects an object value while the Agent is built, so one is dropped.
    """
    settings = select_forwarded_parameters(parameters, _MODEL_SETTINGS_FORWARDED_KEYS)
    reasoning = settings.pop("reasoning", None)
    if isinstance(reasoning, Mapping) and reasoning.get("effort") is not None:
        try:
            settings["reasoning"] = Reasoning(effort=reasoning["effort"])
        except ValidationError:
            pass
    if not isinstance(settings.get("tool_choice", ""), str):
        del settings["tool_choice"]
    return ModelSettings(**settings)


def _instructions(config_value: AiConfigRep, variables: dict[str, Any]) -> str | None:
    if config_value.get("instructions"):
        return parse_template(config_value["instructions"], variables)
    system = [
        message
        for message in (config_value.get("messages") or [])
        if message.get("role") == "system"
    ]
    if not system:
        return None
    return "\n".join(
        parse_template(str(message.get("content", "")), variables) for message in system
    )


def _map_agent_content(role: str, content: Any) -> Any:
    if role == "assistant":
        if isinstance(content, list):
            text = content_to_text(content)
        else:
            text = str(content or "")
        return [{"type": "output_text", "text": text}]
    if not isinstance(content, list):
        return content
    parts: list[dict[str, Any]] = []
    for block in content:
        if block.get("type") == "image":
            parts.append(
                {"type": "input_image", "image_url": image_block_to_url(block)}
            )
        elif block.get("type") == "text":
            parts.append({"type": "input_text", "text": block.get("text", "")})
    return parts


def _prompt(
    config_value: AiConfigRep,
    user_input: str | None,
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None,
) -> str | list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    if not config_value.get("instructions"):
        for message in config_value.get("messages") or []:
            if message.get("role") == "system":
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                content = parse_template(content, variables)
            turns.append({"role": message.get("role", "user"), "content": content})
    if history:
        turns.extend(
            {
                "role": message.get("role", "user"),
                "content": message.get("content", ""),
            }
            for message in history
            if message.get("role") != "system"
        )
    if turns:
        if user_input:
            turns.append({"role": "user", "content": user_input})
        return [
            {
                "role": turn["role"],
                "content": _map_agent_content(str(turn["role"]), turn["content"]),
            }
            for turn in turns
        ]
    return user_input or ""


async def _call_tool(handler: Any, arguments: dict[str, Any]) -> Any:
    result = handler(arguments)
    return await result if inspect.isawaitable(result) else result


def _tools(config_value: AiConfigRep, handlers: Mapping[str, Any]) -> list[Any]:
    import importlib

    FunctionTool = importlib.import_module("agents").FunctionTool
    tools: list[Any] = []
    for name, definition in (config_value.get("tools") or {}).items():
        handler = handlers.get(name)
        if not is_function_tool(handler, name):
            continue

        async def invoke(_context: Any, args: str, _handler: Any = handler) -> Any:
            try:
                arguments = json.loads(args or "{}")
            except json.JSONDecodeError as exc:
                raise ValueError("Tool arguments must be valid JSON") from exc
            return await _call_tool(_handler, arguments)

        tools.append(
            FunctionTool(
                name=name,
                description=definition.get("description", "") or "",
                params_json_schema=definition.get("parameters") or {},
                on_invoke_tool=invoke,
            )
        )
    return tools


def _usage(result: Any) -> SpanUsage:
    wrapper = getattr(result, "context_wrapper", None)
    raw = getattr(wrapper, "usage", None)
    return SpanUsage(
        input=int(getattr(raw, "input_tokens", 0) or 0),
        output=int(getattr(raw, "output_tokens", 0) or 0),
    )


def _direct_usage(raw: Any) -> SpanUsage:
    return SpanUsage(
        input=int(getattr(raw, "input_tokens", 0) or 0),
        output=int(getattr(raw, "output_tokens", 0) or 0),
    )


def _provider_name(config_value: AiConfigRep) -> str:
    """The configured provider, lower-cased, with Bedrock and Gemini as their semconv values
    ``aws.bedrock`` and ``gcp.gemini``."""
    provider = str(
        (config_value.get("provider") or {}).get("name") or "litellm"
    ).lower()
    return {"bedrock": "aws.bedrock", "gemini": "gcp.gemini"}.get(provider, provider)


def _root_span(
    config_value: AiConfigRep,
    variables: dict[str, Any],
    *,
    capture_content: bool = False,
) -> Any:
    model_name = _model_config(config_value)[0]
    provider = _provider_name(config_value)
    span = trace.get_tracer("@launchdarkly/ai-litellm-agents").start_span(
        "invoke_agent"
    )
    span.set_attribute("gen_ai.operation.name", "invoke_agent")
    set_model_identity_attributes(span, provider, model_name, "litellm")
    set_ld_span_attributes(span, variables, capture_content=capture_content)
    return span


def _parent_context(span: Any) -> Any:
    return trace.set_span_in_context(span)


def _model_span(config_value: AiConfigRep, parent: Any) -> Any:
    model_name = _model_config(config_value)[0]
    provider = _provider_name(config_value)
    span = trace.get_tracer("@launchdarkly/ai-litellm-agents").start_span(
        f"chat {model_name}", context=parent
    )
    span.set_attribute("gen_ai.operation.name", "chat")
    set_model_identity_attributes(span, provider, model_name, "litellm")
    return span


def _tool_span(name: str, call_id: str, parent: Any) -> Any:
    span = trace.get_tracer("@launchdarkly/ai-litellm-agents").start_span(
        f"execute_tool {name}", context=parent
    )
    span.set_attribute("gen_ai.operation.name", "execute_tool")
    span.set_attribute("gen_ai.tool.name", name)
    span.set_attribute("gen_ai.tool.call.id", call_id)
    return span


def _finish(span: Any, model_name: str, usage: SpanUsage, ended: set[int]) -> None:
    span.set_attribute("gen_ai.response.model", model_name)
    set_usage_span_attributes(span, usage)
    span.set_status(StatusCode.OK)
    end_span_once(span, ended)


def _succeed(span: Any, ended: set[int]) -> None:
    span.set_status(StatusCode.OK)
    end_span_once(span, ended)


def _fail(
    span: Any, error: BaseException, ended: set[int], *, error_type: str | None = None
) -> None:
    span.record_exception(error)
    _set_error_attributes(span, error, error_type=error_type)
    span.set_status(StatusCode.ERROR, str(error))
    end_span_once(span, ended)


class _SpanningHooks(RunHooksBase[Any, Any]):
    def __init__(
        self,
        config_value: AiConfigRep,
        parent: Any,
        capture_content: bool,
        ended: set[int],
    ) -> None:
        self.config = config_value
        self.parent = parent
        self.capture_content = capture_content
        self.ended = ended
        self.open_model: Any = None
        self.open_tools: dict[str, Any] = {}
        self.total = SpanUsage()
        self.usage_reported = False

    async def on_llm_start(
        self,
        context: Any,
        agent: Any,
        system_prompt: str | None,
        input_items: Any,
    ) -> None:
        del context, agent
        span = _model_span(self.config, self.parent)
        self.open_model = span
        if self.capture_content:
            set_input_content_attributes(
                span,
                True,
                system_instructions=system_prompt,
                messages=[text_message("user", str(input_items))],
            )

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        del context, agent
        span = self.open_model
        self.open_model = None
        if span is None:
            return
        try:
            usage = _direct_usage(getattr(response, "usage", None))
            self.total.input += usage.input
            self.total.output += usage.output
            self.usage_reported = (
                self.usage_reported or getattr(response, "usage", None) is not None
            )
            if self.capture_content:
                set_output_content_attributes(
                    span,
                    True,
                    [text_message("assistant", str(response.output or ""))],
                )
            _finish(
                span,
                _model_config(self.config)[0],
                usage,
                self.ended,
            )
        except Exception as exc:
            _fail(span, exc, self.ended)
            raise

    @staticmethod
    def _tool_key(context: Any, tool: Any) -> str:
        return str(
            getattr(context, "tool_call_id", None)
            or getattr(tool, "name", None)
            or "tool"
        )

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        del agent
        key = self._tool_key(context, tool)
        name = str(
            getattr(context, "tool_name", None) or getattr(tool, "name", None) or "tool"
        )
        span = _tool_span(name, key, self.parent)
        self.open_tools[key] = span
        if self.capture_content:
            raw = getattr(context, "tool_arguments", None)
            if raw is not None:
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else raw
                except json.JSONDecodeError:
                    arguments = raw
                set_tool_call_content_attributes(span, True, arguments=arguments)

    async def on_tool_end(
        self, context: Any, agent: Any, tool: Any, result: Any
    ) -> None:
        del agent
        span = self.open_tools.pop(self._tool_key(context, tool), None)
        if span is None:
            return
        try:
            if self.capture_content:
                set_tool_call_content_attributes(span, True, result=result)
            _succeed(span, self.ended)
        except Exception as exc:
            _fail(span, exc, self.ended, error_type="tool_error")
            raise

    def fail_open(self, error: BaseException) -> None:
        for span in self.open_tools.values():
            _fail(span, error, self.ended, error_type="tool_error")
        self.open_tools.clear()
        if self.open_model is not None:
            _fail(self.open_model, error, self.ended)
            self.open_model = None

    def close_open(self, *, abandoned: bool = False, cancelled: bool = False) -> None:
        for span in self.open_tools.values():
            end_span_once(
                span,
                self.ended,
                abandoned=abandoned,
                cancelled=cancelled,
            )
        self.open_tools.clear()
        if self.open_model is not None:
            end_span_once(
                self.open_model,
                self.ended,
                abandoned=abandoned,
                cancelled=cancelled,
            )
            self.open_model = None


def _agent_and_prompt(
    config_value: AiConfigRep,
    user_input: str | None,
    handlers: Mapping[str, Any],
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None,
    model_factory: ModelFactory,
) -> tuple[Any, Any, str | None, int]:
    import importlib

    Agent = importlib.import_module("agents").Agent
    name, parameters = _model_config(config_value)
    model = model_factory(name, dict(parameters))
    instructions = _instructions(config_value, variables)
    output_format = config_value.get("outputFormat")
    output_type = (
        _JsonSchemaOutput(_json_schema(output_format)) if output_format else None
    )
    agent = Agent(
        name="assistant",
        model=model,
        model_settings=_model_settings(parameters),
        **({"instructions": instructions} if instructions else {}),
        **(
            {"tools": _tools(config_value, handlers)}
            if config_value.get("tools")
            else {}
        ),
        **({"output_type": output_type} if output_type is not None else {}),
    )
    return (
        agent,
        _prompt(config_value, user_input, variables, history),
        instructions,
        int(parameters.get("max_turns", 10)),
    )


def create_litellm_agents_handler(
    *,
    model_factory: ModelFactory | None = None,
    capture_content: bool | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ProviderHandler:
    report_usage("litellm-agents.createLiteLLMAgentsHandler", PACKAGE_NAME, __version__)
    return _create_litellm_agents_handler(
        model_factory=model_factory,
        capture_content=capture_content,
        base_url=base_url,
        api_key=api_key,
    )


def _create_litellm_agents_handler(
    *,
    model_factory: ModelFactory | None = None,
    capture_content: bool | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ProviderHandler:
    """Non-reporting :func:`create_litellm_agents_handler`, used by this package's wrappers."""
    content_override = capture_content
    if model_factory is None:

        def model_factory(name: str, _parameters: dict[str, Any]) -> Any:
            return _litellm_model(name, base_url=base_url, api_key=api_key)

    factory = model_factory

    async def call(
        config_value: AiConfigRep,
        user_input: str | None = None,
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        capture_content = effective_capture_content(content_override)
        import importlib

        values = variables or {}
        agent, prompt, instructions, max_turns = _agent_and_prompt(
            config_value,
            user_input,
            tool_handlers or {},
            values,
            history,
            factory,
        )
        span = _root_span(config_value, values, capture_content=capture_content)
        parent = _parent_context(span)
        model_name = _model_config(config_value)[0]
        ended: set[int] = set()
        hooks = _SpanningHooks(config_value, parent, capture_content, ended)
        try:
            if capture_content:
                set_input_content_attributes(
                    span,
                    True,
                    system_instructions=instructions,
                    messages=[text_message("user", str(prompt))],
                )
            result = await importlib.import_module("agents").Runner.run(
                agent,
                prompt,
                max_turns=max_turns,
                hooks=hooks,
                run_config=_RUN_CONFIG,
            )
            output = result.final_output
            if capture_content:
                set_output_content_attributes(
                    span, True, [text_message("assistant", str(output or ""))]
                )
            usage = _usage(result)
            if not (usage.input or usage.output) and hooks.usage_reported:
                usage = hooks.total
            _finish(span, model_name, usage, ended)
            return {
                "output": output,
                "usage": {
                    "input_tokens": usage.input,
                    "output_tokens": usage.output,
                },
            }
        except Exception as exc:
            hooks.fail_open(exc)
            if hooks.usage_reported:
                span.set_attribute("gen_ai.response.model", model_name)
                set_usage_span_attributes(span, hooks.total)
            _fail(span, exc, ended)
            raise
        finally:
            # A no-op once the success or failure path ended the root. On a cancellation every
            # open span ends ERROR with error.type cancelled, and the root still reports what the
            # completed turns were billed for.
            hooks.close_open(cancelled=True)
            if hooks.usage_reported:
                if id(span) not in ended:
                    span.set_attribute("gen_ai.response.model", model_name)
                    set_usage_span_attributes(span, hooks.total)
                # config() tracks these tokens only when the run failed or was cancelled.
                _report_spent_usage(values, hooks.total)
            end_span_once(span, ended, cancelled=True)

    def stream(
        config_value: AiConfigRep,
        user_input: str | None = None,
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        return _stream(
            config_value,
            user_input,
            tool_handlers or {},
            variables or {},
            history,
            factory,
            capture_content=effective_capture_content(content_override),
        )

    return _create_handler(
        ("*", "agent"),
        call,
        stream,
        capture_content=content_override,
    )


async def _stream(
    config_value: AiConfigRep,
    user_input: str | None,
    handlers: Mapping[str, Any],
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None,
    model_factory: ModelFactory,
    *,
    capture_content: bool,
) -> AsyncGenerator[dict[str, Any], None]:
    import importlib

    agent, prompt, instructions, max_turns = _agent_and_prompt(
        config_value, user_input, handlers, variables, history, model_factory
    )
    span = _root_span(config_value, variables, capture_content=capture_content)
    parent = _parent_context(span)
    streamed: Any = None
    completed = False
    ended: set[int] = set()
    hooks = _SpanningHooks(config_value, parent, capture_content, ended)
    cancelled = False
    try:
        if capture_content:
            set_input_content_attributes(
                span,
                True,
                system_instructions=instructions,
                messages=[text_message("user", str(prompt))],
            )
        streamed = importlib.import_module("agents").Runner.run_streamed(
            agent, prompt, max_turns=max_turns, hooks=hooks, run_config=_RUN_CONFIG
        )
        collected = ""
        async for event in streamed.stream_events():
            if getattr(event, "type", None) != "raw_response_event":
                continue
            data = getattr(event, "data", None)
            if getattr(data, "type", None) == "response.output_text.delta":
                delta = getattr(data, "delta", "")
                if isinstance(delta, str) and delta:
                    collected += delta
                    yield {"type": "chunk", "text": delta}
        output = streamed.final_output
        if output is None:
            output = collected
        usage = _usage(streamed)
        if not (usage.input or usage.output) and hooks.usage_reported:
            usage = hooks.total
        _finish(span, _model_config(config_value)[0], usage, ended)
        completed = True
        yield {
            "type": "done",
            "output": output,
            "usage": {
                "input_tokens": usage.input,
                "output_tokens": usage.output,
            },
        }
    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception as exc:
        hooks.fail_open(exc)
        if hooks.usage_reported:
            span.set_attribute("gen_ai.response.model", _model_config(config_value)[0])
            set_usage_span_attributes(span, hooks.total)
        _fail(span, exc, ended)
        completed = True
        raise
    finally:
        if streamed is not None and not completed:
            try:
                streamed.cancel()
            except Exception:
                pass
        # Abandoned or cancelled: every open span ends ERROR with error.type cancelled.
        hooks.close_open(abandoned=not completed, cancelled=cancelled)
        if hooks.usage_reported:
            # config() tracks these tokens only when the run failed, was cancelled or was
            # abandoned.
            _report_spent_usage(variables, hooks.total)
        if not completed:
            if hooks.usage_reported:
                span.set_attribute(
                    "gen_ai.response.model", _model_config(config_value)[0]
                )
                set_usage_span_attributes(span, hooks.total)
            end_span_once(span, ended, abandoned=True, cancelled=cancelled)


def litellm_agents(
    config_key: str,
    user_input: str,
    context: LDContext,
    **kwargs: Any,
) -> Any:
    variables = kwargs.pop("variables", None)
    capture_content = kwargs.pop("capture_content", None)
    model_factory = kwargs.pop("model_factory", None)
    base_url = kwargs.pop("base_url", None)
    api_key = kwargs.pop("api_key", None)
    report_usage("litellm-agents.litellmAgents", PACKAGE_NAME, __version__)
    return _config(
        key=config_key,
        handler=_create_litellm_agents_handler(
            model_factory=model_factory,
            capture_content=capture_content,
            base_url=base_url,
            api_key=api_key,
        ),
        **kwargs,
    ).invoke(user_input, context, variables)
