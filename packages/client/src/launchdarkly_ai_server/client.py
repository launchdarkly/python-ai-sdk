from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing
from typing import Any

from .agui import StableProjector, judge_completed_stream
from .conversation import bind_conversation_id
from .judge_scoring import judge_text
from .judges import _build_judge_tasks, run_judges
from .registry import resolve_handlers, resolve_tools
from .sdk_usage import report_usage
from .shadows import (
    _check_timeout,
    _Evaluation,
    _prepare_tasks,
)
from .shadows import _evaluate as _evaluate_with_shadows
from .shadows import _start as _start_shadows
from .skills_core import _config_with_skill_tools
from .tracking import execute_and_stream, execute_and_track
from .types import (
    AiConfigRep,
    LDContext,
    NativeTool,
    ProviderHandler,
    ProviderResponse,
    ShadowTask,
    StreamEvent,
    VariationMeta,
)
from .utils import (
    _resolve_output_format_response,
    select_handler,
    to_usage_dict,
)

_PENDING_SHADOWS = "__ld_pending_shadows"


class ConfigInstance:
    """Return type of ``config()``."""

    def __init__(
        self,
        key: str,
        handler: ProviderHandler | list[ProviderHandler] | None,
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None,
        registry: Any,  # Registry | None
        skip_judges: bool = False,
        skip_shadows: bool = False,
        shadow_timeout_seconds: float = 30.0,
    ) -> None:
        self._key = key
        self._handler = handler
        self._tool_handlers = tool_handlers
        self._registry = registry
        self._skip_judges = skip_judges
        self._skip_shadows = skip_shadows
        self._shadow_timeout_seconds = shadow_timeout_seconds

    def _normalize_handlers(self) -> list[ProviderHandler] | None:
        if self._handler is None:
            return None
        if isinstance(self._handler, list):
            return self._handler
        return [self._handler]

    async def _evaluate(self, context: LDContext) -> _Evaluation:
        """Evaluates the AI Config once, with its reason, so the shadows of the
        matched rule or fallthrough can be selected from the same evaluation."""
        return await _evaluate_with_shadows(self._key, context)

    def _shadows(
        self,
        evaluation: _Evaluation,
        primary_track_data: dict[str, Any] | None,
        handlers: list[ProviderHandler],
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None,
        history: list[dict[str, Any]] | None,
    ) -> list[ShadowTask] | None:
        """Selects the sampled shadows of a served call that succeeded.

        Starts them in the background and returns ``None``, or with
        ``skip_shadows`` returns them without running any."""
        tasks = _prepare_tasks(
            config_key=self._key,
            evaluation=evaluation,
            primary_track_data=primary_track_data,
            handlers=handlers,
            user_input=user_input,
            context=context,
            variables=variables,
            history=history,
            timeout_seconds=self._shadow_timeout_seconds,
        )
        if self._skip_shadows:
            return tasks
        _start_shadows(tasks, handlers)
        return None

    async def invoke(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> ProviderResponse[Any]:
        report_usage("client.config.invoke")
        return await self._invoke(user_input, context, variables, history)

    async def _invoke(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> ProviderResponse[Any]:
        resolved_handler_list = resolve_handlers(
            self._registry, self._normalize_handlers()
        )
        resolved_tools = resolve_tools(self._registry, self._tool_handlers)

        evaluation = await self._evaluate(context)
        variation = evaluation.variation
        config: AiConfigRep = _config_with_skill_tools(self._key, variation["config"])
        meta: VariationMeta = variation["meta"]

        if not resolved_handler_list:
            raise ValueError("No handlers provided to config()")
        handler = select_handler(config, meta, resolved_handler_list)

        result = await execute_and_track(
            config_key=self._key,
            config=config,
            meta=meta,
            user_context=context,
            handler=handler,
            user_input=user_input,
            tool_handlers=resolved_tools,
            variables=variables,
            history=history,
            evaluated_value=variation.get("value"),
        )

        raw_response = result["response"]
        usage: dict[str, int] = result["usage"]
        track_data = result["track_data"]

        parsed_response = _resolve_output_format_response(
            raw_response,
            config.get("outputFormat") if isinstance(config, dict) else None,
        )

        # The same text an offline judge reads, so a rubric sees one spelling.
        llm_str = judge_text(parsed_response)

        usage_obj = to_usage_dict(usage)

        if self._skip_judges:
            judge_tasks = await _build_judge_tasks(
                config=config,
                user_context=context,
                handler=handler,
                handlers=resolved_handler_list,
                llm_response=llm_str,
                base_track_data=track_data,
                user_input=user_input,
                trajectory=result.get("trajectory", ""),
            )
            return ProviderResponse(
                response=parsed_response,
                usage=usage_obj,
                judge_tasks=judge_tasks,
                track_data=track_data,
                shadow_tasks=self._shadows(
                    evaluation,
                    track_data,
                    resolved_handler_list,
                    user_input,
                    context,
                    variables,
                    history,
                ),
            )

        judge_results = await run_judges(
            config=config,
            user_context=context,
            handler=handler,
            handlers=resolved_handler_list,
            user_input=user_input,
            trajectory=result.get("trajectory", ""),
            llm_response=llm_str,
            base_track_data=track_data,
            tool_handlers=resolved_tools,
        )
        return ProviderResponse(
            response=parsed_response,
            usage=usage_obj,
            judge_results=judge_results if judge_results else None,
            track_data=track_data,
            shadow_tasks=self._shadows(
                evaluation,
                track_data,
                resolved_handler_list,
                user_input,
                context,
                variables,
                history,
            ),
        )

    def stream(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream events for this config.

        Deliberately not an ``async def`` with ``yield``: a generator body does not run until the
        first ``__anext__``, by which point a :func:`conversation_id` block wrapped around this
        call has already exited. Binding here — at call time — is what lets a caller hand the
        generator off and iterate it later. The usage report runs here for the same reason: it
        fires on the call, before any iteration.
        """
        report_usage("client.config.stream")
        return self._stream(user_input, context, variables, history)

    def _stream(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Non-reporting :meth:`stream`: binds the conversation id at call time."""
        return bind_conversation_id(
            self._stream_events(user_input, context, variables, history)
        )

    async def _execute_stream(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None,
        history: list[dict[str, Any]] | None,
        sink: dict[str, Any],
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield handler events and the internal ``done``.

        Fills *sink* with the resolved config and handler before the first event,
        so both ``config().stream()`` and the AG-UI reader run judges from one
        pass.
        """
        resolved_handler_list = resolve_handlers(
            self._registry, self._normalize_handlers()
        )
        resolved_tools = resolve_tools(self._registry, self._tool_handlers)

        evaluation = await self._evaluate(context)
        variation = evaluation.variation
        config: AiConfigRep = _config_with_skill_tools(self._key, variation["config"])
        meta: VariationMeta = variation["meta"]

        if not resolved_handler_list:
            raise ValueError("No handlers provided to config()")
        handler = select_handler(config, meta, resolved_handler_list)
        provider = ""
        model = ""
        if isinstance(config, dict):
            provider = str((config.get("provider") or {}).get("name") or "")
            model = str((config.get("model") or {}).get("name") or "")
        sink["config"] = config
        sink["handler"] = handler
        sink["handlers"] = resolved_handler_list
        sink["tools"] = resolved_tools
        sink["provider"] = provider
        sink["model"] = model

        async with aclosing(
            execute_and_stream(
                config_key=self._key,
                config=config,
                meta=meta,
                user_context=context,
                handler=handler,
                user_input=user_input,
                tool_handlers=resolved_tools,
                variables=variables,
                history=history,
                evaluated_value=variation.get("value"),
            )
        ) as source:
            async for event in source:
                if event.get("type") == "done":
                    sink[_PENDING_SHADOWS] = (
                        evaluation,
                        event.get("track_data"),
                        user_input,
                        variables,
                        history,
                    )
                yield event

    async def _judge_stream(
        self,
        sink: dict[str, Any],
        done: dict[str, Any],
        user_input: str | None,
        context: LDContext,
    ) -> dict[str, Any]:
        """Run a finished stream's judges, then its shadows. Every stream reader
        calls this. With ``skip_shadows`` the shadow tasks are left in *sink* under
        ``"shadow_tasks"``."""
        judge_results = await judge_completed_stream(
            self, sink, done, user_input, context
        )
        pending = sink.pop(_PENDING_SHADOWS, None)
        if pending is not None:
            evaluation, track_data, user_input, variables, history = pending
            tasks = self._shadows(
                evaluation,
                track_data,
                sink.get("handlers") or [],
                user_input,
                context,
                variables,
                history,
            )
            if tasks is not None:
                sink["shadow_tasks"] = tasks
        return judge_results

    async def _stream_events(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        sink: dict[str, Any] = {}
        projector = StableProjector()
        async with aclosing(
            self._execute_stream(user_input, context, variables, history, sink)
        ) as source:
            async for event in source:
                for stable in projector.feed(event):
                    yield stable
        done_event = projector.done

        if done_event:
            judge_results = await self._judge_stream(
                sink, done_event, user_input, context
            )
            done: StreamEvent = {
                "type": "done",
                "response": done_event.get("response", ""),
                "usage": done_event.get("usage"),
                "judge_results": judge_results if judge_results else None,
            }
            if self._skip_shadows:
                done["shadow_tasks"] = sink.get("shadow_tasks", [])
            yield done


class _InternalConfigInstance(ConfigInstance):
    """A ``ConfigInstance`` whose ``invoke`` and ``stream`` do not report usage.

    Returned by :func:`_config` for SDK wrappers: the wrapper reports itself, and the
    config call it makes is not a call from the application.
    """

    async def invoke(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> ProviderResponse[Any]:
        return await self._invoke(user_input, context, variables, history)

    def stream(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        return self._stream(user_input, context, variables, history)


def config(
    *,
    key: str,
    handler: ProviderHandler | list[ProviderHandler] | None = None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    registry: Any = None,
    skip_judges: bool = False,
    skip_shadows: bool = False,
    shadow_timeout_seconds: float = 30.0,
) -> ConfigInstance:
    """
    Creates a ``ConfigInstance`` bound to *key*. Accepts a single handler or a
    list of handlers. When a list is provided the correct handler is selected
    at call time based on the variation's provider and mode. Calling
    ``.invoke()`` or ``.stream()`` fetches the AI config from LD and dispatches
    to the appropriate handler.

    Pass ``skip_judges=True`` to suppress automatic judge evaluations during
    ``.invoke()`` / ``.stream()``. When set, ``invoke()`` returns
    ``judge_tasks: list[JudgeTask]`` — pre-packaged tasks ready for a background
    thread calling ``run_judge(task, handlers)``.

    When the matched targeting rule or the fallthrough has shadows attached and the
    context is in a shadow's sample, each sampled shadow runs the same input on its
    own variation in the background once the served call succeeds, with no tools
    and with its own judges, under ``$ld:ai-shadow:*`` event keys. A shadow never
    delays or changes the served response. Each one gets *shadow_timeout_seconds*
    seconds. Pass ``skip_shadows=True`` to run none: ``invoke()`` then returns
    ``shadow_tasks: list[ShadowTask]`` to run later with
    ``run_shadow(task, handlers)``, and the final ``stream()`` event carries them
    under ``"shadow_tasks"``. ``agui.stream()`` has no place for the tasks, so with
    ``skip_shadows=True`` it neither runs the shadows nor returns them, just as
    ``skip_judges=True`` there runs no judges and returns no judge tasks.

    A background shadow runs on the caller's event loop, so
    ``asyncio.run(config(...).invoke(...))`` cancels it when the loop closes and it
    sends no events. Keep the loop running, or pass ``skip_shadows=True`` and run
    the tasks from your own worker. A provider's convenience function, such as
    ``openai_messages()``, runs shadows too, but it brings only its own provider's
    handler, so a shadow on another provider runs only if you pass a *registry*
    with a handler for it, and is skipped otherwise.
    """
    _check_timeout(shadow_timeout_seconds)
    return ConfigInstance(
        key=key,
        handler=handler,
        tool_handlers=tool_handlers,
        registry=registry,
        skip_judges=skip_judges,
        skip_shadows=skip_shadows,
        shadow_timeout_seconds=shadow_timeout_seconds,
    )


def _config(
    *,
    key: str,
    handler: ProviderHandler | list[ProviderHandler] | None = None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    registry: Any = None,
    skip_judges: bool = False,
    skip_shadows: bool = False,
    shadow_timeout_seconds: float = 30.0,
) -> ConfigInstance:
    """Non-reporting :func:`config` for SDK wrappers."""
    _check_timeout(shadow_timeout_seconds)
    return _InternalConfigInstance(
        key=key,
        handler=handler,
        tool_handlers=tool_handlers,
        registry=registry,
        skip_judges=skip_judges,
        skip_shadows=skip_shadows,
        shadow_timeout_seconds=shadow_timeout_seconds,
    )
