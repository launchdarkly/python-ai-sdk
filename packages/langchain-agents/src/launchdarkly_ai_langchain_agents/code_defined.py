"""``resolve_langchain_prompt``: a code-defined system prompt and chat model, resolved
against an AI Config.

A compiled LangChain agent's system prompt cannot change after ``create_agent``, so
this form returns the pieces the application passes to ``create_agent`` and to the
run: the prompt, the chat model, and ``callbacks`` to pass in the run's
``config={"callbacks": ...}``. The callbacks track each run through the seams the
handler already uses (``build_span_callbacks``): the root chain's start and end, chat
model start and end, and tool start, end and error. LangChain reports a failed run
exactly (the root chain's error), so this form needs no end-of-run fallback.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from launchdarkly_ai_server import (
    AiConfigRep,
    JudgeTask,
    LDContext,
    ProviderHandler,
    ResolvedSource,
    ShadowTask,
    lang_chain_content_text,
    lang_chain_span_usage,
    report_usage,
    tool_result_string,
)
from launchdarkly_ai_server.code_defined import (
    _cannot_run,
    _CannotRun,
    _check_drift,
    _log_once,
    _options,
    _Resolution,
    _resolve,
    _Run,
    _sdk_failed,
    _served_prompt,
    _Tracker,
    _tracker_for,
)
from launchdarkly_ai_server.utils import model_parameters

from ._version import PACKAGE_NAME, __version__
from .handler import (
    _config_for_model_call,
    _create_langchain_agents_handler,
    _make_default_chat_model,
)
from .spans import (
    TRACER_NAME,
    SpanCallbackHandler,
    extract_llm_usage,
    generated_messages,
    serving_provider,
    to_tool_definitions,
)

try:
    from langchain_core.callbacks import AsyncCallbackHandler
except ImportError:  # pragma: no cover - langchain-core is a dependency
    AsyncCallbackHandler = object  # type: ignore[assignment,misc]

logger = logging.getLogger("launchdarkly_ai_langchain_agents.code_defined")

#: Providers the LangChain handler builds itself; any other goes through
#: ``init_chat_model``.
_HANDLER_PROVIDERS = frozenset({"", "openai", "anthropic", "bedrock"})
#: Parameters passed to ``init_chat_model`` for another provider.
_GENERIC_PARAMETERS = ("temperature", "max_tokens", "top_p")


@dataclass(frozen=True)
class LangChainResolvedPrompt:
    """What :func:`resolve_langchain_prompt` decided for one request.

    Pass ``prompt`` and ``model`` to ``create_agent`` (or use them directly), and
    ``callbacks`` in the run's ``config={"callbacks": callbacks}``. ``source`` is
    ``linked``, ``variation`` or ``fallback``; on ``fallback`` the code's own prompt
    and model come back and ``callbacks`` is empty."""

    prompt: str | list[dict[str, Any]]
    model: Any
    callbacks: list[Any] = field(default_factory=list)
    source: ResolvedSource = "fallback"
    variation_key: str | None = None


async def resolve_langchain_prompt(
    prompt: str | list[dict[str, Any]],
    *,
    key: str,
    context: LDContext,
    linked_variation: str,
    model: Any = None,
    variables: Mapping[str, Any] | None = None,
    handlers: Sequence[ProviderHandler] | None = None,
    skip_judges: bool = False,
    on_judge_task: Callable[[JudgeTask], Any] | None = None,
    skip_shadows: bool = False,
    on_shadow_task: Callable[[ShadowTask], Any] | None = None,
    shadow_timeout_seconds: float = 30.0,
    capture_content: bool | None = None,
    run_timeout_seconds: float = 600.0,
) -> LangChainResolvedPrompt:
    """Resolves the code's LangChain system *prompt* (a string or a message list) and
    chat *model* against AI Config *key*.

    * **The linked variation, code-owned** (its key equals *linked_variation* and its
      ``_ldMeta.managedInCode`` is not ``false``): the code's prompt and model,
      unchanged, tracked under that variation.
    * **The linked variation, LaunchDarkly-owned** (``managedInCode: false``): built
      exactly like another variation.
    * **Another variation**: its prompt (rendered with *variables* and ``ldContext``)
      and a chat model built from its provider, model and parameters, as the LangChain
      handler builds one. A provider no installed integration can build means the code's
      values run instead.
    * **Off, missing, unreachable or invalid**: the code's prompt and model, untracked.

    The variation's tools are not applied: the application binds its own. Each run that
    receives ``callbacks`` is tracked as one AI run, and the variation's judges, then its
    sampled shadows, run in the background after it succeeds. *run_timeout_seconds* is
    accepted for parity with the other forms and not used: LangChain reports every
    run's end exactly, so a model call still in flight is never ended early.

    Never raises for a LaunchDarkly condition; raises ``ValueError`` for an empty
    *linked_variation* or a skip flag without its callback.
    """
    report_usage("langchain-agents.resolveLangChainPrompt", PACKAGE_NAME, __version__)
    options = _options(
        linked_variation=linked_variation,
        variables=variables,
        handlers=handlers,
        skip_judges=skip_judges,
        on_judge_task=on_judge_task,
        skip_shadows=skip_shadows,
        on_shadow_task=on_shadow_task,
        shadow_timeout_seconds=shadow_timeout_seconds,
        capture_content=capture_content,
        run_timeout_seconds=run_timeout_seconds,
        # This package's own handler always runs its deferred shadows.
        own_handler=True,
    )
    fallback = LangChainResolvedPrompt(prompt=prompt, model=model)
    resolution = await _resolve(key, context, linked_variation, options)
    if not resolution.tracked:
        return fallback
    try:
        if resolution.source == "linked":
            resolution = _check_drift(resolution, prompt, _model_name(model))
            served_prompt: str | list[dict[str, Any]] = prompt
            served_model = model
        else:
            served_prompt = _served_prompt(resolution, prompt)
            served_model = _variation_model(resolution, model)
            if (resolution.config or {}).get("tools"):
                _log_once(
                    logging.WARNING,
                    (key, "langchain_tools", resolution.variation_key),
                    "Variation %r of AI Config %r selects tools; resolve_langchain_prompt "
                    "does not apply them, so bind the tools on your agent",
                    resolution.variation_key,
                    key,
                )
    except _CannotRun as err:
        _cannot_run(resolution, str(err))
        return fallback
    except Exception as err:
        _sdk_failed(resolution, err)
        return fallback

    try:
        tracker = _tracker_for(
            resolution,
            tracer_name=TRACER_NAME,
            provider=serving_provider(resolution.config or {}),
            legacy_system="langchain",
            own_handler=_create_langchain_agents_handler(
                capture_content=capture_content
            ),
            system_prompt=served_prompt if isinstance(served_prompt, str) else None,
            exact_end=True,
        )
        callbacks = [_ResolvedCallbackHandler(tracker, _model_name(served_model))]
        return LangChainResolvedPrompt(
            prompt=served_prompt,
            model=served_model,
            callbacks=callbacks,
            source=resolution.source,
            variation_key=resolution.variation_key,
        )
    except Exception as err:
        _sdk_failed(resolution, err)
        return fallback


def _model_name(model: Any) -> str | None:
    for attribute in ("model_name", "model", "model_id"):
        value = getattr(model, attribute, None)
        if isinstance(value, str) and value:
            return value
    return None


def _variation_model(resolution: _Resolution, code_model: Any) -> Any:
    """The chat model a served variation names, built as the handler builds one."""
    config: AiConfigRep = resolution.config or {}
    model = config.get("model") or {}
    name = model.get("name") if isinstance(model, Mapping) else None
    if not isinstance(name, str) or not name.strip():
        return code_model
    provider = str((config.get("provider") or {}).get("name") or "").strip()
    try:
        if provider.lower() in _HANDLER_PROVIDERS:
            return _make_default_chat_model(_config_for_model_call(config))
        from langchain.chat_models import init_chat_model

        parameters = model_parameters(config)
        return init_chat_model(
            name,
            model_provider=provider.lower(),
            **{k: parameters[k] for k in _GENERIC_PARAMETERS if k in parameters},
        )
    except Exception as err:
        raise _CannotRun(
            f"no installed LangChain integration builds provider {provider!r}: {err}"
        ) from err


def _role(message: Any) -> str:
    kind = getattr(message, "type", None)
    return {"human": "user", "ai": "assistant", "system": "system"}.get(
        str(kind), str(kind or "user")
    )


class _LangChainRun:
    def __init__(self, run: _Run, spans: SpanCallbackHandler, chat_root: bool) -> None:
        self.run = run
        self.spans = spans
        #: The run is a bare chat model call, not a chain: its end is the run's end.
        self.chat_root = chat_root
        self.last_text: str | None = None
        self.input_set = False


class _ResolvedCallbackHandler(AsyncCallbackHandler):
    """Tracks each root run that receives these callbacks. Every method catches its own
    errors: a tracking failure never reaches LangChain."""

    def __init__(self, tracker: _Tracker, model_name: str | None) -> None:
        self._tracker = tracker
        self._model_name = model_name
        self._runs: dict[str, _LangChainRun] = {}
        self._root_of: dict[str, str] = {}

    # ── bookkeeping ──

    def _start(self, root: str, chat_root: bool) -> _LangChainRun | None:
        run = self._tracker.start_run()
        if run is None:
            return None
        config = dict(self._tracker.resolution.config or {})
        if self._model_name:
            config["model"] = {**(config.get("model") or {}), "name": self._model_name}
        spans = SpanCallbackHandler(
            config, run.parent, run.capture, to_tool_definitions({}), run.usage
        )
        state = _LangChainRun(run, spans, chat_root)
        self._runs[root] = state
        self._root_of[root] = root
        return state

    def _link(self, run_id: Any, parent_run_id: Any) -> _LangChainRun | None:
        key = str(run_id)
        if parent_run_id is not None:
            root = self._root_of.get(str(parent_run_id))
            if root is not None:
                self._root_of[key] = root
        root = self._root_of.get(key)
        return self._runs.get(root) if root is not None else None

    def _forget(self, root: str) -> None:
        self._runs.pop(root, None)
        for key in [k for k, r in self._root_of.items() if r == root]:
            self._root_of.pop(key, None)

    # ── chains ──

    async def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            if parent_run_id is None:
                self._start(str(run_id), chat_root=False)
            else:
                self._link(run_id, parent_run_id)
        except Exception:
            logger.warning("Code-defined tracking failed at chain start", exc_info=True)

    async def on_chain_end(
        self,
        outputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            key = str(run_id)
            if parent_run_id is not None or key not in self._runs:
                return
            state = self._runs[key]
            self._forget(key)
            output = _chain_output_text(outputs)
            if output is None:
                output = state.last_text
            state.run.succeed(output, judge_output=output is not None)
        except Exception:
            logger.warning("Code-defined tracking failed at chain end", exc_info=True)

    async def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            key = str(run_id)
            if parent_run_id is not None or key not in self._runs:
                return
            state = self._runs[key]
            self._forget(key)
            state.spans.close_open_spans(error)
            state.run.fail(error)
        except Exception:
            logger.warning("Code-defined tracking failed at chain error", exc_info=True)

    # ── model turns ──

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            state = self._link(run_id, parent_run_id)
            if state is None and parent_run_id is None:
                state = self._start(str(run_id), chat_root=True)
            if state is None:
                return
            if not state.input_set:
                state.input_set = True
                self._record_input(state, messages)
            await state.spans.on_chat_model_start(
                serialized, messages, run_id=run_id, **kwargs
            )
        except Exception:
            logger.warning("Code-defined tracking failed at model start", exc_info=True)

    def _record_input(self, state: _LangChainRun, messages: list[list[Any]]) -> None:
        flat = [m for group in messages or [] for m in (group or [])]
        system = [
            lang_chain_content_text(m.content) for m in flat if _role(m) == "system"
        ]
        turns = [
            {"role": _role(m), "content": lang_chain_content_text(m.content)}
            for m in flat
            if _role(m) in ("user", "assistant")
        ]
        user_input = None
        if turns and turns[-1]["role"] == "user":
            user_input = str(turns.pop()["content"])
        state.run.set_input(user_input, turns, "\n".join(system) or None)

    async def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            state = self._link(run_id, parent_run_id)
            if state is None:
                return
            # The span handler adds this turn's usage to the run's accumulator.
            usage = lang_chain_span_usage(extract_llm_usage(response))
            if usage is None:
                state.run.signal()
            texts = [
                lang_chain_content_text(getattr(m, "content", ""))
                for m in generated_messages(response)
            ]
            if any(texts):
                state.last_text = "".join(texts)
            await state.spans.on_llm_end(response, run_id=run_id, **kwargs)
            if state.chat_root:
                self._forget(str(run_id))
                state.run.succeed(
                    state.last_text, judge_output=state.last_text is not None
                )
        except Exception:
            logger.warning("Code-defined tracking failed at model end", exc_info=True)

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            state = self._link(run_id, parent_run_id)
            if state is None:
                return
            await state.spans.on_llm_error(error, run_id=run_id, **kwargs)
            if state.chat_root:
                self._forget(str(run_id))
                state.run.fail(error)
        except Exception:
            logger.warning("Code-defined tracking failed at model error", exc_info=True)

    # ── tools ──

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        name: str | None = None,
        tool_call_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            state = self._link(run_id, parent_run_id)
            if state is None:
                return
            tool_name = name or (serialized or {}).get("name") or "tool"
            state.run.tool_called(
                str(run_id), str(tool_name), kwargs.get("inputs") or input_str
            )
            await state.spans.on_tool_start(
                serialized,
                input_str,
                run_id=run_id,
                name=name,
                tool_call_id=tool_call_id,
                **kwargs,
            )
        except Exception:
            logger.warning("Code-defined tracking failed at tool start", exc_info=True)

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            state = self._link(run_id, parent_run_id)
            if state is None:
                return
            content = getattr(output, "content", output)
            state.run.tool_finished(str(run_id), result=tool_result_string(content))
            await state.spans.on_tool_end(output, run_id=run_id, **kwargs)
        except Exception:
            logger.warning("Code-defined tracking failed at tool end", exc_info=True)

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            state = self._link(run_id, parent_run_id)
            if state is None:
                return
            state.run.tool_finished(str(run_id), error=str(error))
            await state.spans.on_tool_error(error, run_id=run_id, **kwargs)
        except Exception:
            logger.warning("Code-defined tracking failed at tool error", exc_info=True)


def _chain_output_text(outputs: Any) -> str | None:
    """The final answer of a root chain: the last message of an agent's state, or a
    message or string the chain returned."""
    if isinstance(outputs, str):
        return outputs
    messages = outputs.get("messages") if isinstance(outputs, Mapping) else None
    if isinstance(messages, list) and messages:
        return lang_chain_content_text(getattr(messages[-1], "content", ""))
    content = getattr(outputs, "content", None)
    if content is not None:
        return lang_chain_content_text(content)
    return None
