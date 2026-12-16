from __future__ import annotations

import asyncio
import functools
import inspect
import os
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from typing import Any

from .agui import HANDLER_RICH_TYPES, TEXT_MESSAGE_CONTENT, TEXT_TYPES
from .trajectory import HANDOFF_TOOL_PREFIX, TrajectoryRecorder, render_trajectory
from .types import (
    NATIVE_TOOL_KEY,
    AiConfigRep,
    ExecuteStreamEvent,
    LDContext,
    NativeTool,
    ProviderHandler,
    TrackData,
    VariationMeta,
)
from .utils import (
    _NO_FEATURE_FLAG_EVENT_KEY,
    _SPAN_ATTRIBUTES_KEY,
    _SPENT_USAGE_KEY,
    _spent_usage,
    _without_span_attributes,
    model_stamps_from_meta,
    parse_usage,
    to_ld_context,
)


@asynccontextmanager
async def _closing_stream(stream: Any) -> AsyncIterator[Any]:
    """Close a handler stream when it implements ``aclose``.

    ``contextlib.aclosing`` always awaits ``aclose``. A handler may return a
    plain async iterator, which has no such method, and that call then raises
    ``AttributeError`` after the loop has already succeeded.
    """
    try:
        yield stream
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


def _try_get_environment_id() -> str | None:
    """
    Returns the LaunchDarkly environment MongoDB ObjectId used to set
    ``feature_flag.set.id`` on OTel spans for AI Config Monitoring trace
    correlation.

    Checks the ``LD_ENVIRONMENT_ID`` environment variable.  The Python ldclient
    SDK does not expose the environment ID through any public or stable private
    API after initialisation, so manual configuration is required.
    """
    return os.environ.get("LD_ENVIRONMENT_ID") or None


def _same_event_key(key: str) -> str:
    return key


def _is_reported_failure(error: BaseException, cancel_and_spent: bool) -> bool:
    """Whether *error* ends a call that is tracked as failed.

    Every ``Exception`` is. With *cancel_and_spent*, so is a cancellation: an
    ``asyncio.CancelledError`` (a timeout, ``task.cancel()``) or the ``GeneratorExit`` a
    stream gets when its caller stops reading or closes it. Anything else that is a bare
    ``BaseException`` (``KeyboardInterrupt``, ``SystemExit``) is the process going away and
    sends nothing.
    """
    if isinstance(error, Exception):
        return True
    return cancel_and_spent and isinstance(
        error, (asyncio.CancelledError, GeneratorExit)
    )


def _track_tokens(
    client: Any,
    event_key: Callable[[str], str],
    ld_ctx: Any,
    track_data: TrackData,
    usage: Mapping[str, Any],
) -> None:
    """Tracks the ``$ld:ai:tokens:*`` events of a parsed usage, each only when non-zero."""
    if usage.get("total", 0) > 0:
        client.track(
            event_key("$ld:ai:tokens:total"), ld_ctx, track_data, usage["total"]
        )
    if usage.get("input", 0) > 0:
        client.track(
            event_key("$ld:ai:tokens:input"), ld_ctx, track_data, usage["input"]
        )
    if usage.get("output", 0) > 0:
        client.track(
            event_key("$ld:ai:tokens:output"), ld_ctx, track_data, usage["output"]
        )


def _track_failure(
    client: Any,
    event_key: Callable[[str], str],
    ld_ctx: Any,
    track_data: TrackData,
    start_time: float,
    spent: Mapping[str, Any] | None,
) -> None:
    """Tracks one failed or cancelled call: its duration, the error, then the tokens it had
    already spent, when a handler reported any. Sent once per call."""
    elapsed_ms = int((time.monotonic() - start_time) * 1000)
    client.track(event_key("$ld:ai:duration:total"), ld_ctx, track_data, elapsed_ms)
    client.track(event_key("$ld:ai:generation:error"), ld_ctx, track_data, 1)
    if spent:
        _track_tokens(client, event_key, ld_ctx, track_data, spent)


def wrap_tool_handlers(
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None,
    user_context: LDContext,
    track_data: TrackData,
) -> dict[str, Callable[..., Any]]:
    """
    Wraps each tool handler so that invoking it emits a ``$ld:ai:tool_call``
    tracking event.

    - Regular callables are wrapped with a function that tracks before delegating.
    - ``NativeTool`` values become zero-arg tracking stubs; the original
      ``NativeTool`` instance is stashed on the stub under ``NATIVE_TOOL_KEY``
      so handler packages can recover the provider tool name.
    - Tools whose name starts with ``__handoff_`` skip tracking (synthetic
      graph-routing tools must not pollute ``$ld:ai:tool_call`` metrics).
    """
    if not tool_handlers:
        return {}

    from .lifecycle import get_client  # late import to avoid circular deps

    wrapped: dict[str, Callable[..., Any]] = {}

    for name, fn in tool_handlers.items():
        if isinstance(fn, NativeTool):
            native = fn

            def _make_native_stub(
                tool_name: str, native_tool: NativeTool
            ) -> Callable[..., Any]:
                def stub(*args: Any, **kwargs: Any) -> None:
                    get_client().track(
                        "$ld:ai:tool_call",
                        user_context,
                        {**track_data, "toolKey": tool_name},
                        1,
                    )

                setattr(stub, NATIVE_TOOL_KEY, native_tool)
                return stub

            wrapped[name] = _make_native_stub(name, native)
        else:

            def _make_regular_wrapper(
                tool_name: str, original: Callable[..., Any]
            ) -> Callable[..., Any]:
                # Synthetic graph handoff tools are sync and skipped for tool_call metrics.
                # Keep them sync so a bare handoff() records the chosen edge (stream and
                # invoke share the same surface; an async wrapper would leave `chosen` empty).
                def _copy_signature(wrapped: Callable[..., Any]) -> None:
                    # Builtins / C callables raise ValueError; leave Signature unset.
                    try:
                        wrapped.__signature__ = inspect.signature(original)  # type: ignore[attr-defined]
                    except (TypeError, ValueError):
                        pass

                if tool_name.startswith(HANDOFF_TOOL_PREFIX):

                    @functools.wraps(original)
                    def handoff_wrapper(*args: Any, **kwargs: Any) -> Any:
                        return original(*args, **kwargs)

                    # wraps does not copy Signature; adapters that sniff mapping-style
                    # handlers (e.g. ADK adapt_handler) need the original shape.
                    _copy_signature(handoff_wrapper)
                    return handoff_wrapper

                @functools.wraps(original)
                async def wrapper(*args: Any, **kwargs: Any) -> Any:
                    get_client().track(
                        "$ld:ai:tool_call",
                        user_context,
                        {**track_data, "toolKey": tool_name},
                        1,
                    )
                    result = original(*args, **kwargs)
                    return await result if inspect.isawaitable(result) else result

                _copy_signature(wrapper)
                return wrapper

            wrapped[name] = _make_regular_wrapper(name, fn)

    return wrapped


def _scope_tool_handlers(
    config: AiConfigRep,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None,
) -> dict[str, Callable[..., Any] | NativeTool]:
    """The registered tools the active config attaches, and no others.

    ``config()`` and ``graph()`` resolve every tool the application registered,
    across all variations. ``config["tools"]`` is the allowlist for this one, so
    a handler only ever receives the tools in it: a tool the model names that
    this variation did not attach has no implementation to reach. No ``tools``
    means no tools.
    """
    tools = config.get("tools") if isinstance(config, dict) else None
    if not isinstance(tools, dict) or not tool_handlers:
        return {}
    return {key: tool_handlers[key] for key in tools if key in tool_handlers}


def _exposed_tool_keys(
    config: AiConfigRep,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None,
) -> list[str]:
    """The tool keys this config offered the model, in declaration order.

    Doubles as the "Tools available" list itself, so it holds only what the
    model could call: a config tool with a function implementation. A tool the
    config declares but nothing implements is never offered, so listing it
    would show a judge a tool the model never had. Excludes a routed graph
    node's synthetic ``__handoff_`` tools, for the same reason
    ``TrajectoryRecorder.wrap`` excludes them from what it records, and a
    ``NativeTool``: the provider executes it directly, so no local recording is
    possible and listing it as available would read as unused even when the
    model used it.
    """
    tools = config.get("tools") if isinstance(config, dict) else None
    if not isinstance(tools, dict):
        return []
    handlers = tool_handlers or {}
    return [
        key
        for key in tools
        if not key.startswith(HANDOFF_TOOL_PREFIX)
        and callable(handlers.get(key))
        and not isinstance(handlers.get(key), NativeTool)
    ]


def _handler_captures_content(handler: Any) -> bool:
    """Effective content capture for a call made through *handler*.

    A :class:`ProviderHandler` answers with its own override, else the process
    default. A plain function has no setting, so it follows the process
    default. The raw variation only reaches a handler that captures content.
    """
    capture = getattr(handler, "capture_content", None)
    if isinstance(capture, bool):
        return capture
    from .lifecycle import effective_capture_content

    return effective_capture_content(None)


def make_track_data(
    *,
    config_key: str,
    config: AiConfigRep,
    meta: VariationMeta,
    graph_key: str | None = None,
    run_id: str | None = None,
    extra_track_data: dict[str, Any] | None = None,
) -> TrackData:
    """The ``TrackData`` every event of one run of *config* carries."""
    track_data: TrackData = {
        "runId": run_id or str(uuid.uuid4()),
        "configKey": config_key,
        "variationKey": meta.get("variationKey", "") if isinstance(meta, dict) else "",
        "version": meta.get("version", 1) if isinstance(meta, dict) else 1,
        "modelName": config.get("model", {}).get("name", "")
        if isinstance(config, dict)
        else "",
        "providerName": config.get("provider", {}).get("name", "")
        if isinstance(config, dict)
        else "",
        **model_stamps_from_meta(meta),
    }
    if graph_key:
        track_data["graphKey"] = graph_key
    environment_id = _try_get_environment_id()
    if environment_id:
        track_data["environmentId"] = environment_id
    if extra_track_data:
        track_data.update(extra_track_data)
    return track_data


async def execute_and_track(
    *,
    config_key: str,
    config: AiConfigRep,
    meta: VariationMeta,
    user_context: LDContext,
    handler: ProviderHandler,
    user_input: str | None = None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    variables: dict[str, Any] | None = None,
    graph_key: str | None = None,
    history: list[dict[str, Any]] | None = None,
    run_id: str | None = None,
    extra_track_data: dict[str, Any] | None = None,
    span_attributes: dict[str, Any] | None = None,
    feature_flag_event: bool = True,
    evaluated_value: Any = None,
) -> dict[str, Any]:
    """
    Calls *handler*, emits LD telemetry events, and returns
    ``{usage, response, track_data}``. *evaluated_value* is the variation as
    the LD SDK returned it; with content capture on it becomes the root
    span's ``feature_flag.result.value``. ``feature_flag_event=False`` keeps
    the ``feature_flag`` event off the handler's root span.

    A handler that raises, or a call that is cancelled (``asyncio.CancelledError``),
    tracks ``$ld:ai:duration:total`` and ``$ld:ai:generation:error`` once, then the
    ``$ld:ai:tokens:*`` the handler reported through :func:`_report_spent_usage`, if
    any, and re-raises.
    """
    return await _execute_and_track(
        config_key=config_key,
        config=config,
        meta=meta,
        user_context=user_context,
        handler=handler,
        user_input=user_input,
        tool_handlers=tool_handlers,
        variables=variables,
        graph_key=graph_key,
        history=history,
        run_id=run_id,
        extra_track_data=extra_track_data,
        span_attributes=span_attributes,
        feature_flag_event=feature_flag_event,
        evaluated_value=evaluated_value,
    )


async def _execute_and_track(
    *,
    config_key: str,
    config: AiConfigRep,
    meta: VariationMeta,
    user_context: LDContext,
    handler: ProviderHandler,
    user_input: str | None = None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    variables: dict[str, Any] | None = None,
    graph_key: str | None = None,
    history: list[dict[str, Any]] | None = None,
    run_id: str | None = None,
    extra_track_data: dict[str, Any] | None = None,
    span_attributes: dict[str, Any] | None = None,
    feature_flag_event: bool = True,
    evaluated_value: Any = None,
    event_key: Callable[[str], str] | None = None,
    cancel_and_spent: bool = True,
) -> dict[str, Any]:
    """:func:`execute_and_track`, with each event key passed through
    *event_key* before it is tracked. By default every key is sent as is. The
    handler's tool-call events are not mapped.

    With *cancel_and_spent* (the default, and what ``config()``, shadows and graph
    nodes use) a cancelled call is tracked as a failure, and a failed or cancelled call
    also tracks the tokens its handler reported through :func:`_report_spent_usage`.
    ``False`` keeps the earlier behaviour, for judges: only an ``Exception`` is
    tracked, with no token events."""
    event_key = event_key or _same_event_key
    from .lifecycle import get_client

    track_data = make_track_data(
        config_key=config_key,
        config=config,
        meta=meta,
        graph_key=graph_key,
        run_id=run_id,
        extra_track_data=extra_track_data,
    )

    client = get_client()
    ld_ctx = to_ld_context(client, user_context)

    # Recording composes *inside* wrap_tool_handlers, on the original map, so
    # the recorder still sees a NativeTool and skips it -- wrapping the tracked
    # map would record the callable stub instead and show a judge a tool call
    # with an empty result. One recorder per invocation; they run concurrently.
    tool_handlers = _scope_tool_handlers(config, tool_handlers)
    exposed_tool_keys = _exposed_tool_keys(config, tool_handlers)
    recorder = TrajectoryRecorder()
    tracked_tool_handlers = wrap_tool_handlers(
        recorder.wrap(tool_handlers, exposed=exposed_tool_keys),
        ld_ctx,
        track_data,
    )
    merged_variables: dict[str, Any] = {
        **_without_span_attributes(variables),
        "ldContext": {**user_context},
        "__ld": track_data,
    }
    if span_attributes:
        merged_variables[_SPAN_ATTRIBUTES_KEY] = dict(span_attributes)
    if not feature_flag_event:
        merged_variables[_NO_FEATURE_FLAG_EVENT_KEY] = True
    # ``__ldValue`` is SDK-owned like ``__ld``: a caller-supplied one never
    # reaches the handler.
    merged_variables.pop("__ldValue", None)
    if evaluated_value is not None and _handler_captures_content(handler):
        merged_variables["__ldValue"] = evaluated_value
    # Filled by the handler, through _report_spent_usage, when the run ends without
    # returning: the tokens the turns that did complete were billed for.
    spent_sink: dict[str, Any] | None = None
    if cancel_and_spent:
        spent_sink = {}
        merged_variables[_SPENT_USAGE_KEY] = spent_sink

    start_time = time.monotonic()

    try:
        result = await handler(
            config, user_input, tracked_tool_handlers, merged_variables, history
        )
    except BaseException as err:
        # BaseException, not Exception: a CancelledError walks past `except Exception`,
        # and a call the application cancelled is a failed call.
        if _is_reported_failure(err, cancel_and_spent):
            _track_failure(
                client,
                event_key,
                ld_ctx,
                track_data,
                start_time,
                _spent_usage(spent_sink),
            )
        raise

    elapsed_ms = int((time.monotonic() - start_time) * 1000)
    client.track(event_key("$ld:ai:duration:total"), ld_ctx, track_data, elapsed_ms)
    client.track(event_key("$ld:ai:generation:success"), ld_ctx, track_data, 1)

    usage = parse_usage(result.get("usage") or {})
    _track_tokens(client, event_key, ld_ctx, track_data, usage)

    raw_output = result.get("output")
    response = raw_output if raw_output is not None else ""
    return {
        "usage": usage,
        "response": response,
        "track_data": track_data,
        # Rendered, not structural: message_history is the only consumer, and
        # a JudgeTask must stay picklable.
        "trajectory": render_trajectory(
            recorder.invocations,
            observable_tools=exposed_tool_keys,
            omitted=recorder.omitted,
        ),
    }


async def execute_and_stream(
    *,
    config_key: str,
    config: AiConfigRep,
    meta: VariationMeta,
    user_context: LDContext,
    handler: ProviderHandler,
    user_input: str | None = None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    variables: dict[str, Any] | None = None,
    graph_key: str | None = None,
    history: list[dict[str, Any]] | None = None,
    evaluated_value: Any = None,
) -> AsyncGenerator[ExecuteStreamEvent, None]:
    """
    Streaming counterpart to ``execute_and_track``. Yields ``chunk`` events,
    the AG-UI text and tool subset when the handler emits it, then a single
    ``done`` event once the stream completes and LD telemetry has been flushed.
    ``config().stream()`` projects that subset back to ``chunk`` then ``done``.

    Falls back to calling the blocking handler when the handler has no
    ``stream`` implementation.

    A stream that fails, or that the application cancels or stops reading,
    tracks ``$ld:ai:duration:total`` and ``$ld:ai:generation:error`` once, plus
    the tokens already spent when the handler reported any, and the error
    propagates.
    """
    async with aclosing(
        _execute_and_stream(
            config_key=config_key,
            config=config,
            meta=meta,
            user_context=user_context,
            handler=handler,
            user_input=user_input,
            tool_handlers=tool_handlers,
            variables=variables,
            graph_key=graph_key,
            history=history,
            evaluated_value=evaluated_value,
        )
    ) as source:
        async for event in source:
            yield event


async def _execute_and_stream(
    *,
    config_key: str,
    config: AiConfigRep,
    meta: VariationMeta,
    user_context: LDContext,
    handler: ProviderHandler,
    user_input: str | None = None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    variables: dict[str, Any] | None = None,
    graph_key: str | None = None,
    history: list[dict[str, Any]] | None = None,
    evaluated_value: Any = None,
    cancel_and_spent: bool = True,
) -> AsyncGenerator[ExecuteStreamEvent, None]:
    """:func:`execute_and_stream`. *cancel_and_spent* is as for
    :func:`_execute_and_track`: ``False`` tracks only an ``Exception``, with no
    token events."""
    from .lifecycle import get_client

    track_data = make_track_data(
        config_key=config_key, config=config, meta=meta, graph_key=graph_key
    )

    client = get_client()
    ld_ctx = to_ld_context(client, user_context)

    tool_handlers = _scope_tool_handlers(config, tool_handlers)
    exposed_tool_keys = _exposed_tool_keys(config, tool_handlers)
    recorder = TrajectoryRecorder()
    tracked_tool_handlers = wrap_tool_handlers(
        recorder.wrap(tool_handlers, exposed=exposed_tool_keys),
        ld_ctx,
        track_data,
    )
    merged_variables: dict[str, Any] = {
        **_without_span_attributes(variables),
        "ldContext": {**user_context},
        "__ld": track_data,
    }
    # ``__ldValue`` is SDK-owned like ``__ld``: a caller-supplied one never
    # reaches the handler.
    merged_variables.pop("__ldValue", None)
    if evaluated_value is not None and _handler_captures_content(handler):
        merged_variables["__ldValue"] = evaluated_value
    spent_sink: dict[str, Any] | None = None
    if cancel_and_spent:
        spent_sink = {}
        merged_variables[_SPENT_USAGE_KEY] = spent_sink

    start_time = time.monotonic()
    full_text = ""
    raw_usage: dict[str, Any] = {}
    had_usage = False
    saw_text = False

    try:
        if handler.has_stream:
            stream_gen = await handler.stream(
                config, user_input, tracked_tool_handlers, merged_variables, history
            )
            async with _closing_stream(stream_gen) as agen:
                async for event in agen:
                    typ = event.get("type")
                    if typ in TEXT_TYPES:
                        saw_text = True
                    if typ == "chunk":
                        if saw_text:
                            continue
                        text = event.get("text", "")
                        if not isinstance(text, str):
                            continue
                        full_text += text
                        yield {"type": "chunk", "text": text}
                    elif typ == TEXT_MESSAGE_CONTENT:
                        delta = event.get("delta") or ""
                        if isinstance(delta, str):
                            full_text += delta
                        yield event
                    elif typ in HANDLER_RICH_TYPES:
                        yield event
                    elif typ == "done":
                        if event.get("output") is not None:
                            full_text = event["output"]
                        usage_value = event.get("usage")
                        if isinstance(usage_value, dict) and usage_value:
                            raw_usage = usage_value
                            had_usage = True
        else:
            result = await handler(
                config, user_input, tracked_tool_handlers, merged_variables, history
            )
            out = result.get("output")
            full_text = str(out) if out is not None else ""
            usage_value = result.get("usage")
            if isinstance(usage_value, dict) and usage_value:
                raw_usage = usage_value
                had_usage = True
            if full_text:
                yield {"type": "chunk", "text": full_text}
    except BaseException as err:
        # GeneratorExit (the caller stopped reading or closed the stream) and
        # CancelledError both walk past `except Exception`. By the time either lands
        # here, `_closing_stream` has closed the handler's generator, so its cleanup
        # has already reported what the run spent.
        if _is_reported_failure(err, cancel_and_spent):
            spent = _spent_usage(spent_sink)
            if spent is None and cancel_and_spent and had_usage:
                # The handler's `done` arrived, so its usage is the run's spend.
                spent = parse_usage(raw_usage)
            _track_failure(
                client,
                _same_event_key,
                ld_ctx,
                track_data,
                start_time,
                spent,
            )
        raise

    elapsed_ms = int((time.monotonic() - start_time) * 1000)
    client.track("$ld:ai:duration:total", ld_ctx, track_data, elapsed_ms)
    client.track("$ld:ai:generation:success", ld_ctx, track_data, 1)

    usage = parse_usage(raw_usage)
    _track_tokens(client, _same_event_key, ld_ctx, track_data, usage)

    yield {
        "type": "done",
        "response": full_text,
        "usage": usage,
        "track_data": track_data,
        "trajectory": render_trajectory(
            recorder.invocations,
            observable_tools=exposed_tool_keys,
            omitted=recorder.omitted,
        ),
        "_had_usage": had_usage,
    }
