"""How ``config()`` tracks a call that fails or that the application cancels.

A cancelled call (``asyncio.CancelledError`` during ``invoke()``, a stream the caller
stops reading, closes or cancels) is a failure: ``$ld:ai:generation:error`` and
``$ld:ai:duration:total`` once each, and the ``CancelledError`` still reaches the caller.
A failed or cancelled call also tracks the tokens its handler had already spent, once,
when the handler reported any through ``_report_spent_usage``. A failure before any usage
sends no token events.

The handlers here open their spans the way the provider packages do, so the tests also
check what each span ends as: a cancelled run ends ERROR with ``error.type`` ``cancelled``
and ``launchdarkly.run.cancelled``, and a stream the caller stopped reading also gets
``launchdarkly.stream.abandoned``. Work that runs after the handler finished (the
judges, AG-UI's closing events) does not turn a finished generation into a failure.
"""

import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_server import (
    ProviderHandler,
    SpanUsage,
    _report_spent_usage,
    agui,
    config,
    end_span_once,
    end_unfinished_spans,
)
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage
from launchdarkly_ai_server.tracking import _execute_and_track
from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

CONTEXT = {"kind": "user", "key": "u1"}
BOOKKEEPING = {"$ld:ai:sdk:usage", "$ld:ai:sdk:info"}
TOKENS = ("$ld:ai:tokens:total", "$ld:ai:tokens:input", "$ld:ai:tokens:output")
VARIATION = {
    "model": {"name": "gpt-4"},
    "provider": {"name": "TestProvider"},
    "instructions": "Be helpful.",
    "_ldMeta": {"enabled": True, "variationKey": "v1", "version": 1, "mode": "agent"},
}

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
_tracer = _provider.get_tracer("test")


@pytest.fixture(autouse=True)
def client() -> Iterator[MagicMock]:
    lifecycle_module._reset_for_testing()
    reset_sdk_usage()
    c = MagicMock()
    c.variation_detail = None  # config() reads variation() and runs no shadows
    c.track = MagicMock()
    c.flush = AsyncMock()
    c.close = AsyncMock()
    c.variation = AsyncMock(return_value=VARIATION)
    lifecycle_module._set_client_for_testing(c)
    _exporter.clear()
    yield c
    _exporter.clear()
    lifecycle_module._reset_for_testing()


def _events(client: MagicMock) -> list[tuple[str, Any]]:
    return [
        (c[0][0], c[0][3])
        for c in client.track.call_args_list
        if c[0][0] not in BOOKKEEPING
    ]


def _names(client: MagicMock) -> list[str]:
    return [name for name, _ in _events(client)]


def _value(client: MagicMock, name: str) -> Any:
    [value] = [v for n, v in _events(client) if n == name]
    return value


def _assert_one_failure(client: MagicMock) -> None:
    names = _names(client)
    assert names.count("$ld:ai:generation:error") == 1
    assert names.count("$ld:ai:duration:total") == 1
    assert "$ld:ai:generation:success" not in names


def _assert_spent(client: MagicMock, total: int, inp: int, out: int) -> None:
    names = _names(client)
    for name in TOKENS:
        assert names.count(name) == 1, name
    assert _value(client, "$ld:ai:tokens:total") == total
    assert _value(client, "$ld:ai:tokens:input") == inp
    assert _value(client, "$ld:ai:tokens:output") == out


def _assert_no_tokens(client: MagicMock) -> None:
    assert not set(TOKENS) & set(_names(client))


def _span() -> ReadableSpan:
    [span] = _exporter.get_finished_spans()
    return span


def _assert_span_cancelled(*, abandoned: bool) -> None:
    span = _span()
    attributes = span.attributes or {}
    assert span.status.status_code is StatusCode.ERROR
    assert attributes.get("error.type") == "cancelled"
    assert attributes.get("launchdarkly.run.cancelled") is True
    if abandoned:
        assert attributes.get("launchdarkly.stream.abandoned") is True
    else:
        assert "launchdarkly.stream.abandoned" not in attributes


def _assert_span_ok() -> None:
    span = _span()
    assert span.status.status_code is StatusCode.OK
    assert "error.type" not in (span.attributes or {})


def _handler(fn: Any = None, stream_fn: Any = None) -> ProviderHandler:
    async def unused(*args: Any) -> dict[str, Any]:
        raise AssertionError("not called")

    return ProviderHandler(
        fn=fn or unused,
        provides_for=("TestProvider", "agent"),
        stream_fn=stream_fn,
    )


# ─── invoke() ────────────────────────────────────────────────────────────────


class TestInvokeCancelled:
    async def test_a_cancelled_call_is_a_failure_and_still_raises(
        self, client: MagicMock
    ) -> None:
        started = asyncio.Event()

        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        task = asyncio.create_task(
            config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_one_failure(client)
        _assert_no_tokens(client)

    async def test_a_timeout_is_a_cancelled_failure(self, client: MagicMock) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            await asyncio.sleep(10)
            raise AssertionError("unreachable")

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT), 0.01
            )
        _assert_one_failure(client)

    async def test_a_cancelled_run_reports_the_turns_it_completed(
        self, client: MagicMock
    ) -> None:
        # An agent-mode run whose first turn finished: the handler's cleanup reports it.
        started = asyncio.Event()

        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                _report_spent_usage(variables, {"input_tokens": 7, "output_tokens": 3})
            raise AssertionError("unreachable")

        task = asyncio.create_task(
            config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_one_failure(client)
        _assert_spent(client, total=10, inp=7, out=3)


class TestInvokeFailed:
    async def test_a_second_turn_failure_reports_the_first_turns_tokens(
        self, client: MagicMock
    ) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            _report_spent_usage(variables, SpanUsage(input=12, output=4))
            raise RuntimeError("second turn failed")

        with pytest.raises(RuntimeError, match="second turn failed"):
            await config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        _assert_one_failure(client)
        _assert_spent(client, total=16, inp=12, out=4)

    async def test_the_cache_rule_matches_a_successful_call(
        self, client: MagicMock
    ) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            _report_spent_usage(
                variables,
                {
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "cache_read_input_tokens": 100,
                    "cache_creation_input_tokens": 20,
                },
            )
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        _assert_spent(client, total=125, inp=123, out=2)

    async def test_a_failure_before_any_usage_sends_no_token_events(
        self, client: MagicMock
    ) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            raise RuntimeError("first turn failed")

        with pytest.raises(RuntimeError):
            await config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        _assert_one_failure(client)
        _assert_no_tokens(client)

    async def test_tokens_follow_the_error_and_duration(
        self, client: MagicMock
    ) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            _report_spent_usage(variables, SpanUsage(input=1, output=1))
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        assert _names(client) == [
            "$ld:ai:duration:total",
            "$ld:ai:generation:error",
            *TOKENS,
        ]

    async def test_every_failure_event_carries_the_run_track_data(
        self, client: MagicMock
    ) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            _report_spent_usage(variables, SpanUsage(input=1, output=1))
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        data = [
            c[0][2] for c in client.track.call_args_list if c[0][0] not in BOOKKEEPING
        ]
        assert len({d["runId"] for d in data}) == 1
        assert {d["configKey"] for d in data} == {"flag"}

    async def test_a_caller_cannot_supply_the_spent_sink(
        self, client: MagicMock
    ) -> None:
        seen: list[Any] = []
        planted = {"usage": {"input": 99, "output": 99, "total": 198}}

        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            seen.append(variables[_SPENT_USAGE_KEY])
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await config(key="flag", handler=_handler(fn)).invoke(
                "q", CONTEXT, {_SPENT_USAGE_KEY: planted}
            )
        assert seen[0] is not planted
        _assert_no_tokens(client)

    async def test_a_success_ignores_the_spent_sink(self, client: MagicMock) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            _report_spent_usage(variables, SpanUsage(input=50, output=50))
            return {"output": "ok", "usage": {"input_tokens": 2, "output_tokens": 1}}

        await config(key="flag", handler=_handler(fn)).invoke("q", CONTEXT)
        assert _value(client, "$ld:ai:tokens:total") == 3
        assert "$ld:ai:generation:error" not in _names(client)


# ─── stream() ────────────────────────────────────────────────────────────────


def _streaming(
    *,
    hang_after_first: bool = False,
    report_on_exit: dict[str, Any] | None = None,
    error_after: BaseException | None = None,
    done_usage: dict[str, Any] | None = None,
    started: asyncio.Event | None = None,
) -> ProviderHandler:
    async def stream_fn(
        cfg, user_input, tools, variables, history=None
    ) -> AsyncGenerator[dict[str, Any], None]:
        try:
            yield {"type": "chunk", "text": "Hel"}
            if started is not None:
                started.set()
            if hang_after_first:
                await asyncio.Event().wait()
            yield {"type": "chunk", "text": "lo"}
            if done_usage is not None:
                yield {"type": "done", "output": "Hello", "usage": done_usage}
            if error_after is not None:
                raise error_after
            if done_usage is None:
                yield {
                    "type": "done",
                    "output": "Hello",
                    "usage": {"input_tokens": 2, "output_tokens": 1},
                }
        finally:
            if report_on_exit is not None:
                _report_spent_usage(variables, report_on_exit)

    return _handler(stream_fn=stream_fn)


class TestStreamCancelled:
    async def test_closing_the_stream_is_a_failure(self, client: MagicMock) -> None:
        stream = config(key="flag", handler=_streaming()).stream("q", CONTEXT)
        first = await stream.__anext__()
        assert first == {"type": "chunk", "text": "Hel"}
        await stream.aclose()
        _assert_one_failure(client)
        _assert_no_tokens(client)

    async def test_breaking_out_of_the_loop_is_a_failure(
        self, client: MagicMock
    ) -> None:
        async with aclosing(
            config(key="flag", handler=_streaming()).stream("q", CONTEXT)
        ) as stream:
            async for _ in stream:
                break
        _assert_one_failure(client)

    async def test_a_closed_stream_reports_what_the_handler_spent(
        self, client: MagicMock
    ) -> None:
        handler = _streaming(report_on_exit={"input_tokens": 5, "output_tokens": 4})
        stream = config(key="flag", handler=handler).stream("q", CONTEXT)
        await stream.__anext__()
        await stream.aclose()
        _assert_one_failure(client)
        _assert_spent(client, total=9, inp=5, out=4)

    async def test_a_cancelled_stream_is_a_failure_and_still_raises(
        self, client: MagicMock
    ) -> None:
        started = asyncio.Event()
        handler = _streaming(
            hang_after_first=True,
            started=started,
            report_on_exit={"input_tokens": 1, "output_tokens": 2},
        )

        async def consume() -> None:
            async for _ in config(key="flag", handler=handler).stream("q", CONTEXT):
                pass

        task = asyncio.create_task(consume())
        await started.wait()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_one_failure(client)
        _assert_spent(client, total=3, inp=1, out=2)

    async def test_closing_after_done_is_not_a_failure(self, client: MagicMock) -> None:
        stream = config(key="flag", handler=_streaming()).stream("q", CONTEXT)
        events = [await stream.__anext__() for _ in range(3)]
        assert events[-1]["type"] == "done"
        await stream.aclose()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names


class TestStreamFailed:
    async def test_a_stream_that_reported_usage_then_errored_sends_its_tokens(
        self, client: MagicMock
    ) -> None:
        handler = _streaming(
            done_usage={"input_tokens": 8, "output_tokens": 2},
            error_after=RuntimeError("late failure"),
        )
        with pytest.raises(RuntimeError, match="late failure"):
            async for _ in config(key="flag", handler=handler).stream("q", CONTEXT):
                pass
        _assert_one_failure(client)
        _assert_spent(client, total=10, inp=8, out=2)

    async def test_a_stream_failure_reports_what_the_handler_spent(
        self, client: MagicMock
    ) -> None:
        async def stream_fn(cfg, user_input, tools, variables, history=None) -> Any:
            yield {"type": "chunk", "text": "Hel"}
            _report_spent_usage(variables, {"input_tokens": 6, "output_tokens": 1})
            raise RuntimeError("second turn failed")

        handler = _handler(stream_fn=stream_fn)
        with pytest.raises(RuntimeError):
            async for _ in config(key="flag", handler=handler).stream("q", CONTEXT):
                pass
        _assert_one_failure(client)
        _assert_spent(client, total=7, inp=6, out=1)

    async def test_a_stream_failure_before_usage_sends_no_tokens(
        self, client: MagicMock
    ) -> None:
        async def stream_fn(cfg, user_input, tools, variables, history=None) -> Any:
            raise RuntimeError("no turn completed")
            yield  # pragma: no cover

        with pytest.raises(RuntimeError):
            async for _ in config(
                key="flag", handler=_handler(stream_fn=stream_fn)
            ).stream("q", CONTEXT):
                pass
        _assert_one_failure(client)
        _assert_no_tokens(client)

    async def test_the_blocking_fallback_reports_a_closed_stream(
        self, client: MagicMock
    ) -> None:
        # No stream_fn: the core calls the handler and yields its whole text as one chunk.
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            return {"output": "all", "usage": {"input_tokens": 4, "output_tokens": 4}}

        stream = config(key="flag", handler=_handler(fn)).stream("q", CONTEXT)
        await stream.__anext__()
        await stream.aclose()
        _assert_one_failure(client)
        _assert_spent(client, total=8, inp=4, out=4)


def _span_blocking(
    *, hang: bool = False, started: asyncio.Event | None = None
) -> ProviderHandler:
    """A blocking handler with a root span, ended the way the provider packages end
    theirs: OK on success, and through ``end_unfinished_spans`` for a cancellation."""

    async def fn(cfg, user_input, tools, variables, history=None) -> dict:
        span = _tracer.start_span("invoke_agent")
        try:
            if started is not None:
                started.set()
            if hang:
                await asyncio.Event().wait()
            span.set_status(StatusCode.OK)
            span.end()
            return {"output": "all", "usage": {"input_tokens": 4, "output_tokens": 4}}
        finally:
            _report_spent_usage(variables, {"input_tokens": 4, "output_tokens": 4})
            end_unfinished_spans(span)

    return _handler(fn)


def _span_streaming(
    *, hang_after_first: bool = False, started: asyncio.Event | None = None
) -> ProviderHandler:
    """A streaming handler with a root span, ended the way the provider packages end
    theirs: OK before ``done``, and from ``finally`` through ``end_span_once`` when
    the stream is cancelled or abandoned."""

    async def stream_fn(
        cfg, user_input, tools, variables, history=None
    ) -> AsyncGenerator[dict[str, Any], None]:
        span = _tracer.start_span("invoke_agent")
        ended: set[int] = set()
        cancelled = False
        try:
            yield {"type": "chunk", "text": "Hel"}
            if started is not None:
                started.set()
            if hang_after_first:
                await asyncio.Event().wait()
            yield {"type": "chunk", "text": "lo"}
            span.set_status(StatusCode.OK)
            end_span_once(span, ended)
            yield {
                "type": "done",
                "output": "Hello",
                "usage": {"input_tokens": 2, "output_tokens": 1},
            }
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            end_span_once(span, ended, abandoned=True, cancelled=cancelled)

    return _handler(stream_fn=stream_fn)


class TestSpans:
    async def test_a_cancelled_invoke_ends_its_span_cancelled(
        self, client: MagicMock
    ) -> None:
        started = asyncio.Event()
        handler = _span_blocking(hang=True, started=started)
        task = asyncio.create_task(
            config(key="flag", handler=handler).invoke("q", CONTEXT)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_one_failure(client)
        _assert_span_cancelled(abandoned=False)

    async def test_a_closed_stream_ends_its_span_abandoned(
        self, client: MagicMock
    ) -> None:
        stream = config(key="flag", handler=_span_streaming()).stream("q", CONTEXT)
        await stream.__anext__()
        await stream.aclose()
        _assert_one_failure(client)
        _assert_span_cancelled(abandoned=True)

    async def test_a_cancelled_stream_ends_its_span_cancelled(
        self, client: MagicMock
    ) -> None:
        started = asyncio.Event()
        handler = _span_streaming(hang_after_first=True, started=started)

        async def consume() -> None:
            async for _ in config(key="flag", handler=handler).stream("q", CONTEXT):
                pass

        task = asyncio.create_task(consume())
        await started.wait()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_one_failure(client)
        _assert_span_cancelled(abandoned=False)

    async def test_a_consumer_that_raises_in_the_loop_abandons_the_stream(
        self, client: MagicMock
    ) -> None:
        with pytest.raises(ValueError, match="consumer failed"):
            async with aclosing(
                config(key="flag", handler=_span_streaming()).stream("q", CONTEXT)
            ) as stream:
                async for _ in stream:
                    raise ValueError("consumer failed")
        _assert_one_failure(client)
        _assert_span_cancelled(abandoned=True)

    async def test_the_blocking_fallback_keeps_the_handler_span_ok(
        self, client: MagicMock
    ) -> None:
        # No stream_fn: the handler has finished before the first chunk is yielded, so
        # closing the stream fails the call but leaves the handler's span as it ended.
        stream = config(key="flag", handler=_span_blocking()).stream("q", CONTEXT)
        await stream.__anext__()
        await stream.aclose()
        _assert_one_failure(client)
        _assert_spent(client, total=8, inp=4, out=4)
        _assert_span_ok()

    async def test_a_closed_agui_stream_ends_its_span_abandoned(
        self, client: MagicMock
    ) -> None:
        stream = agui.stream(
            config(key="flag", handler=_span_streaming()), "q", CONTEXT
        )
        await stream.__anext__()  # RUN_STARTED
        await stream.__anext__()
        await stream.aclose()
        _assert_one_failure(client)
        _assert_span_cancelled(abandoned=True)


class TestCancelledAfterTheHandlerFinished:
    """The handler's generation completed, so ``$ld:ai:generation:success`` stands:
    a cancel while the judges run, or a close before AG-UI's closing events, is not
    a second outcome for the same generation."""

    @staticmethod
    def _hanging_judges(judging: asyncio.Event) -> Any:
        async def run_judges(*args: Any, **kwargs: Any) -> dict:
            judging.set()
            await asyncio.Event().wait()
            return {}

        return run_judges

    def _assert_success_kept(self, client: MagicMock) -> None:
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert names.count("$ld:ai:duration:total") == 1
        assert "$ld:ai:generation:error" not in names
        _assert_span_ok()

    async def test_a_stream_cancelled_while_its_judges_run_keeps_the_success(
        self, client: MagicMock
    ) -> None:
        judging = asyncio.Event()
        received: list[dict[str, Any]] = []

        async def consume() -> None:
            async for event in config(key="flag", handler=_span_streaming()).stream(
                "q", CONTEXT
            ):
                received.append(event)

        with patch(
            "launchdarkly_ai_server.judges.run_judges", self._hanging_judges(judging)
        ):
            task = asyncio.create_task(consume())
            await asyncio.wait_for(judging.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert all(event["type"] != "done" for event in received)
        self._assert_success_kept(client)

    async def test_an_agui_stream_cancelled_while_its_judges_run_keeps_the_success(
        self, client: MagicMock
    ) -> None:
        judging = asyncio.Event()
        received: list[dict[str, Any]] = []

        async def consume() -> None:
            async for event in agui.stream(
                config(key="flag", handler=_span_streaming()), "q", CONTEXT
            ):
                received.append(event)

        with patch(
            "launchdarkly_ai_server.judges.run_judges", self._hanging_judges(judging)
        ):
            task = asyncio.create_task(consume())
            await asyncio.wait_for(judging.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert all(event["type"] != "RUN_FINISHED" for event in received)
        self._assert_success_kept(client)

    async def test_an_agui_stream_closed_before_run_finished_keeps_the_success(
        self, client: MagicMock
    ) -> None:
        # TEXT_MESSAGE_END comes from AG-UI's closing events, after the handler's done.
        closed_at = None
        async with aclosing(
            agui.stream(config(key="flag", handler=_span_streaming()), "q", CONTEXT)
        ) as stream:
            async for event in stream:
                if event["type"] == "TEXT_MESSAGE_END":
                    closed_at = event["type"]
                    break
        assert closed_at == "TEXT_MESSAGE_END"
        self._assert_success_kept(client)


class TestDirectHandlerCalls:
    """A handler called outside ``config()`` has no tracking around it: cancelling it
    sends no events, even when it reports what it spent."""

    async def test_a_cancelled_direct_call_never_tracks(
        self, client: MagicMock
    ) -> None:
        started = asyncio.Event()
        handler = _span_blocking(hang=True, started=started)
        task = asyncio.create_task(handler(VARIATION, "q", {}, {}, None))  # type: ignore[arg-type]
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        client.track.assert_not_called()
        _assert_span_cancelled(abandoned=False)

    async def test_a_closed_direct_stream_never_tracks(self, client: MagicMock) -> None:
        stream = await _span_streaming().stream(VARIATION, "q", {}, {}, None)  # type: ignore[arg-type]
        await stream.__anext__()
        await stream.aclose()
        client.track.assert_not_called()
        _assert_span_cancelled(abandoned=True)


# ─── AG-UI ───────────────────────────────────────────────────────────────────


class TestAgUiStream:
    async def test_closing_an_agui_stream_is_a_failure_with_spent_tokens(
        self, client: MagicMock
    ) -> None:
        handler = _streaming(report_on_exit={"input_tokens": 2, "output_tokens": 2})
        stream = agui.stream(config(key="flag", handler=handler), "q", CONTEXT)
        started = await stream.__anext__()
        assert started["type"] == "RUN_STARTED"
        await stream.__anext__()
        await stream.aclose()
        _assert_one_failure(client)
        _assert_spent(client, total=4, inp=2, out=2)

    async def test_a_cancelled_agui_stream_still_raises(
        self, client: MagicMock
    ) -> None:
        started = asyncio.Event()
        handler = _streaming(hang_after_first=True, started=started)

        async def consume() -> None:
            async for _ in agui.stream(
                config(key="flag", handler=handler), "q", CONTEXT
            ):
                pass

        task = asyncio.create_task(consume())
        await started.wait()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_one_failure(client)

    async def test_a_failed_agui_stream_sends_the_tokens_it_reported(
        self, client: MagicMock
    ) -> None:
        handler = _streaming(
            done_usage={"input_tokens": 1, "output_tokens": 1},
            error_after=RuntimeError("late"),
        )
        with pytest.raises(RuntimeError):
            async for _ in agui.stream(
                config(key="flag", handler=handler), "q", CONTEXT
            ):
                pass
        _assert_one_failure(client)
        _assert_spent(client, total=2, inp=1, out=1)


# ─── callers this does not cover ─────────────────────────────────────────────


class TestOptedOutCallers:
    """Judges keep their earlier tracking: only an ``Exception`` is a failure, and
    no token events are sent for one."""

    async def _run(self, client: MagicMock, fn: Any) -> None:
        await _execute_and_track(
            config_key="judge",
            config=VARIATION,  # type: ignore[arg-type]
            meta=VARIATION["_ldMeta"],  # type: ignore[arg-type]
            user_context=CONTEXT,
            handler=_handler(fn),
            cancel_and_spent=False,
        )

    async def test_a_cancellation_sends_nothing(self, client: MagicMock) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await self._run(client, fn)
        assert _names(client) == []

    async def test_a_failure_sends_no_spent_tokens(self, client: MagicMock) -> None:
        async def fn(cfg, user_input, tools, variables, history=None) -> dict:
            assert _SPENT_USAGE_KEY not in variables
            _report_spent_usage(variables, SpanUsage(input=5, output=5))
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await self._run(client, fn)
        _assert_one_failure(client)
        _assert_no_tokens(client)
