"""How ``graph()`` tracks a node, and a graph run, that fails or is cancelled.

Each node follows ``config()``'s rules under its own run id: a cancelled node, a node
stream the caller abandoned, and a node that failed after reporting usage send
``$ld:ai:generation:error`` and ``$ld:ai:duration:total`` once, plus the tokens the node
had spent. The graph run sends ``$ld:ai:graph:duration:total`` and
``$ld:ai:graph:invocation_failure`` once, and the ``launchdarkly.graph`` span ends ERROR
with ``error.type``: the exception class, or ``cancelled`` with
``launchdarkly.run.cancelled``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_server import ProviderHandler, _report_spent_usage, graph
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage

CONTEXT = {"kind": "user", "key": "u1"}
BOOKKEEPING = {"$ld:ai:sdk:usage", "$ld:ai:sdk:info"}
TOKENS = ("$ld:ai:tokens:total", "$ld:ai:tokens:input", "$ld:ai:tokens:output")

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
_tracer = _provider.get_tracer("test")


def _node_variation(instructions: str) -> dict[str, Any]:
    return {
        "model": {"name": "gpt-4"},
        "provider": {"name": "TestProvider"},
        "instructions": instructions,
        "_ldMeta": {
            "enabled": True,
            "variationKey": "v1",
            "version": 1,
            "mode": "messages",
        },
    }


@pytest.fixture(autouse=True)
def client() -> Iterator[MagicMock]:
    lifecycle_module._reset_for_testing()
    reset_sdk_usage()
    c = MagicMock()
    c.variation_detail = None  # config() reads variation() and runs no shadows
    c.track = MagicMock()
    c.flush = AsyncMock()
    c.close = AsyncMock()

    async def variation(key: str, ctx: dict, default: Any) -> Any:
        if key == "graph-key":
            return {"root": "root-node", "edges": {"root-node": [{"key": "leaf-node"}]}}
        return _node_variation(f"I am {key}")

    c.variation = AsyncMock(side_effect=variation)
    lifecycle_module._set_client_for_testing(c)
    _exporter.clear()
    with patch.object(trace, "get_tracer", return_value=_tracer):
        yield c
    _exporter.clear()
    lifecycle_module._reset_for_testing()


def _events(client: MagicMock) -> list[tuple[str, dict[str, Any], Any]]:
    return [
        (c[0][0], c[0][2], c[0][3])
        for c in client.track.call_args_list
        if c[0][0] not in BOOKKEEPING
    ]


def _node_events(client: MagicMock, node: str) -> list[tuple[str, Any]]:
    return [
        (name, value)
        for name, data, value in _events(client)
        if data.get("configKey") == node and not name.startswith("$ld:ai:graph:")
    ]


def _graph_names(client: MagicMock) -> list[str]:
    return [n for n, _, _ in _events(client) if n.startswith("$ld:ai:graph:")]


def _graph_span() -> ReadableSpan:
    [span] = [
        s for s in _exporter.get_finished_spans() if s.name == "launchdarkly.graph"
    ]
    return span


def _assert_graph_failed(client: MagicMock) -> None:
    names = _graph_names(client)
    assert names.count("$ld:ai:graph:invocation_failure") == 1
    assert names.count("$ld:ai:graph:duration:total") == 1
    assert "$ld:ai:graph:invocation_success" not in names


def _assert_node_failed(
    client: MagicMock, node: str, spent: tuple[int, int] | None
) -> None:
    names = [n for n, _ in _node_events(client, node)]
    assert names.count("$ld:ai:generation:error") == 1
    assert names.count("$ld:ai:duration:total") == 1
    assert "$ld:ai:generation:success" not in names
    if spent is None:
        assert not set(TOKENS) & set(names)
        return
    values = dict(_node_events(client, node))
    assert values["$ld:ai:tokens:input"] == spent[0]
    assert values["$ld:ai:tokens:output"] == spent[1]
    assert values["$ld:ai:tokens:total"] == spent[0] + spent[1]
    for name in TOKENS:
        assert names.count(name) == 1


def _handler(
    *,
    leaf_error: BaseException | None = None,
    leaf_hangs: asyncio.Event | None = None,
    leaf_spent: dict[str, Any] | None = None,
) -> ProviderHandler:
    """The root succeeds. The leaf fails, hangs, or streams two chunks."""

    async def fn(config, user_input, tool_handlers, variables, history=None) -> dict:
        if "leaf-node" not in str(config.get("instructions")):
            return {"output": "root", "usage": {"input_tokens": 1, "output_tokens": 1}}
        try:
            if leaf_hangs is not None:
                leaf_hangs.set()
                await asyncio.Event().wait()
            if leaf_error is not None:
                raise leaf_error
        finally:
            if leaf_spent is not None:
                _report_spent_usage(variables, leaf_spent)
        return {"output": "leaf", "usage": {"input_tokens": 2, "output_tokens": 2}}

    async def stream_fn(
        config, user_input, tool_handlers, variables, history=None
    ) -> AsyncGenerator[dict[str, Any], None]:
        if "leaf-node" not in str(config.get("instructions")):
            yield {"type": "chunk", "text": "root"}
            yield {
                "type": "done",
                "output": "root",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
            return
        try:
            yield {"type": "chunk", "text": "le"}
            if leaf_hangs is not None:
                leaf_hangs.set()
                await asyncio.Event().wait()
            if leaf_error is not None:
                raise leaf_error
            yield {"type": "chunk", "text": "af"}
            yield {
                "type": "done",
                "output": "leaf",
                "usage": {"input_tokens": 2, "output_tokens": 2},
            }
        finally:
            if leaf_spent is not None:
                _report_spent_usage(variables, leaf_spent)

    return ProviderHandler(
        fn=fn, provides_for=("TestProvider", "messages"), stream_fn=stream_fn
    )


SPENT = {"input_tokens": 6, "output_tokens": 4}


class TestGraphInvoke:
    async def test_a_node_that_fails_after_usage_reports_its_tokens(
        self, client: MagicMock
    ) -> None:
        class RateLimitError(Exception):
            status_code = 429

        handler = _handler(leaf_error=RateLimitError("slow"), leaf_spent=SPENT)
        with pytest.raises(RateLimitError):
            await graph("graph-key", handlers=[handler]).invoke("hi", CONTEXT)
        _assert_node_failed(client, "leaf-node", (6, 4))
        _assert_graph_failed(client)
        span = _graph_span()
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["error.type"] == "RateLimitError"
        assert span.attributes["http.response.status_code"] == 429
        assert "launchdarkly.run.cancelled" not in span.attributes

    async def test_only_the_failing_node_reports_a_failure(
        self, client: MagicMock
    ) -> None:
        handler = _handler(leaf_error=RuntimeError("boom"))
        with pytest.raises(RuntimeError):
            await graph("graph-key", handlers=[handler]).invoke("hi", CONTEXT)
        root = [n for n, _ in _node_events(client, "root-node")]
        assert "$ld:ai:generation:success" in root
        assert "$ld:ai:generation:error" not in root
        _assert_node_failed(client, "leaf-node", None)

    async def test_node_events_carry_the_node_run_id(self, client: MagicMock) -> None:
        handler = _handler(leaf_error=RuntimeError("boom"), leaf_spent=SPENT)
        with pytest.raises(RuntimeError):
            await graph("graph-key", handlers=[handler]).invoke("hi", CONTEXT)
        graph_run = {
            d["runId"] for n, d, _ in _events(client) if n.startswith("$ld:ai:graph:")
        }
        leaf_runs = {
            d["runId"]
            for n, d, _ in _events(client)
            if d.get("configKey") == "leaf-node" and not n.startswith("$ld:ai:graph:")
        }
        assert len(leaf_runs) == 1
        assert not leaf_runs & graph_run

    async def test_a_cancelled_node_fails_the_node_and_the_graph(
        self, client: MagicMock
    ) -> None:
        hanging = asyncio.Event()
        handler = _handler(leaf_hangs=hanging, leaf_spent=SPENT)
        task = asyncio.create_task(
            graph("graph-key", handlers=[handler]).invoke("hi", CONTEXT)
        )
        await asyncio.wait_for(hanging.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_node_failed(client, "leaf-node", (6, 4))
        _assert_graph_failed(client)
        assert "$ld:ai:graph:handoff_failure" in _graph_names(client)
        span = _graph_span()
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["error.type"] == "cancelled"
        assert span.attributes["launchdarkly.run.cancelled"] is True


class TestGraphStream:
    async def test_an_abandoned_node_stream_fails_the_node_and_the_graph(
        self, client: MagicMock
    ) -> None:
        handler = _handler(leaf_spent=SPENT)
        stream = graph("graph-key", handlers=[handler]).stream("hi", CONTEXT)
        async for event in stream:
            if event.get("type") == "chunk" and event.get("nodeKey") == "leaf-node":
                break
        await stream.aclose()
        _assert_node_failed(client, "leaf-node", (6, 4))
        _assert_graph_failed(client)
        span = _graph_span()
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["error.type"] == "cancelled"
        assert span.attributes["launchdarkly.run.cancelled"] is True
        assert span.attributes["launchdarkly.stream.abandoned"] is True

    async def test_a_cancelled_node_stream_still_raises(
        self, client: MagicMock
    ) -> None:
        hanging = asyncio.Event()
        handler = _handler(leaf_hangs=hanging)

        async def consume() -> None:
            async for _ in graph("graph-key", handlers=[handler]).stream("hi", CONTEXT):
                pass

        task = asyncio.create_task(consume())
        await asyncio.wait_for(hanging.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_node_failed(client, "leaf-node", None)
        _assert_graph_failed(client)
        assert "launchdarkly.stream.abandoned" not in _graph_span().attributes

    async def test_a_node_stream_that_fails_after_usage_reports_its_tokens(
        self, client: MagicMock
    ) -> None:
        handler = _handler(leaf_error=ValueError("bad"), leaf_spent=SPENT)
        with pytest.raises(ValueError):
            async for _ in graph("graph-key", handlers=[handler]).stream("hi", CONTEXT):
                pass
        _assert_node_failed(client, "leaf-node", (6, 4))
        _assert_graph_failed(client)
        assert _graph_span().attributes["error.type"] == "ValueError"

    async def test_closing_after_done_is_not_a_failure(self, client: MagicMock) -> None:
        handler = _handler()
        async with aclosing(
            graph("graph-key", handlers=[handler]).stream("hi", CONTEXT)
        ) as stream:
            async for event in stream:
                if event.get("type") == "done":
                    break
        names = _graph_names(client)
        assert names.count("$ld:ai:graph:invocation_success") == 1
        assert "$ld:ai:graph:invocation_failure" not in names
        assert _graph_span().status.status_code is StatusCode.OK


class TestGraphStreamOutcomesAreFinal:
    async def test_a_stop_while_node_done_is_delivered_keeps_the_handoff(
        self, client: MagicMock
    ) -> None:
        handler = _handler()
        stream = graph("graph-key", handlers=[handler]).stream("hi", CONTEXT)
        async for event in stream:
            if event.get("type") == "node_done" and event.get("nodeKey") == "leaf-node":
                break
        await stream.aclose()
        names = _graph_names(client)
        assert names.count("$ld:ai:graph:handoff_success") == 1
        assert "$ld:ai:graph:handoff_failure" not in names

    async def test_a_cancel_during_the_graph_judge_keeps_the_success(
        self, client: MagicMock
    ) -> None:
        judging = asyncio.Event()

        async def hanging_judges(*args: Any, **kwargs: Any) -> dict:
            judges = (kwargs.get("config") or {}).get("judgeConfiguration") or {}
            if not any(j.get("key") == "judge-key" for j in judges.get("judges", [])):
                return {}  # a node's own judges
            judging.set()
            await asyncio.Event().wait()
            return {}

        async def consume() -> None:
            async for _ in graph(
                "graph-key", handlers=[_handler()], graph_judge="judge-key"
            ).stream("hi", CONTEXT):
                pass

        with patch("launchdarkly_ai_server.judges.run_judges", hanging_judges):
            task = asyncio.create_task(consume())
            await asyncio.wait_for(judging.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        names = _graph_names(client)
        assert names.count("$ld:ai:graph:invocation_success") == 1
        assert "$ld:ai:graph:invocation_failure" not in names
        span = _graph_span()
        assert span.status.status_code is StatusCode.OK
        assert "error.type" not in span.attributes
