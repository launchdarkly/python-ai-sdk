"""
Tests for the native graph adapter (to_openai_agents) and OpenAI-specific specs.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import launchdarkly_ai_openai_agents.native_graph as _openai_ng
from launchdarkly_ai_openai_agents.native_graph import (
    _build_node_tools,
    to_openai_agents,
)
from launchdarkly_ai_server import (
    GraphDefinition,
    GraphEdge,
    GraphNode,
    InMemorySkillStore,
    NativeTool,
    set_skill_store,
)
from tests.forwarding_spec import (
    OPENAI_AGENTS,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import NEVER_FORWARDED_BAG, find_leaks

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_graph_edge(e: dict[str, Any]) -> GraphEdge:
    sk = e.get("source_key", "")
    tk = e.get("target_key", "")
    return GraphEdge(
        key=e.get("key", f"{sk}-{tk}"),
        source_key=sk,
        target_key=tk,
        handoff=e.get("handoff"),
    )


def _to_graph_node(n: dict[str, Any]) -> GraphNode:
    node_edges = [_to_graph_edge(e) for e in (n.get("edges") or [])]
    return GraphNode(
        key=n["key"],
        config=n.get("config", {}),
        meta=n.get("meta", {}),
        edges=node_edges,
        is_terminal=n.get("is_terminal", True),
    )


def _make_graph_def(
    enabled: bool = True,
    nodes: dict[str, Any] | None = None,
    edges: list[dict[str, Any]] | None = None,
    root_key: str = "root",
) -> GraphDefinition:
    raw_nodes = nodes or {
        root_key: {
            "key": root_key,
            "config": {"model": {"name": "gpt-4o"}, "instructions": "help"},
            "meta": {"variationKey": "v1", "version": 1},
            "edges": [],
            "is_terminal": True,
        }
    }
    _edge_objects = [_to_graph_edge(e) for e in (edges or [])]
    _node_objs: dict[str, GraphNode] = {
        k: _to_graph_node(n) for k, n in raw_nodes.items()
    }

    def edges_from(k: str) -> list[GraphEdge]:
        return [e for e in _edge_objects if e.source_key == k]

    async def _noop_run_node(*a: Any, **kw: Any) -> Any:
        raise NotImplementedError

    async def _noop_traverse(fn: Any, ctx: Any = None) -> None:
        return None

    return GraphDefinition(
        key="test-graph",
        enabled=enabled,
        root=_node_objs.get(root_key),
        get_node=lambda k: _node_objs.get(k),
        get_child_nodes=lambda k: [
            _node_objs[e.target_key]
            for e in edges_from(k)
            if e.target_key in _node_objs
        ],
        get_parent_nodes=lambda k: [
            _node_objs[e.source_key]
            for e in _edge_objects
            if e.target_key == k and e.source_key in _node_objs
        ],
        terminal_nodes=lambda: [
            n for n in _node_objs.values() if len(edges_from(n.key)) == 0
        ],
        is_terminal=lambda k: len(edges_from(k)) == 0,
        edges_from=edges_from,
        run_node=_noop_run_node,
        route=_noop_run_node,
        traverse=_noop_traverse,
        reverse_traverse=_noop_traverse,
    )


async def _make_def_promise(def_obj: GraphDefinition) -> GraphDefinition:
    return def_obj


def _make_run_result(output: str = "done") -> Any:
    usage = MagicMock()
    usage.input_tokens = 10
    usage.output_tokens = 5
    usage.total_tokens = 15
    raw_resp = MagicMock()
    raw_resp.usage = usage
    result = MagicMock()
    result.final_output = output
    result.raw_responses = [raw_resp]
    return result


def _make_agents_mock(run_result: Any) -> Any:
    mock = MagicMock()

    created_agents: list[Any] = []

    def _make_agent(**kw: Any) -> MagicMock:
        a = MagicMock()
        a.name = kw.get("name", "agent")
        a._kw = kw
        created_agents.append(a)
        return a

    mock.Agent = MagicMock(side_effect=_make_agent)
    mock.Runner.run = AsyncMock(return_value=run_result)
    mock.handoff = MagicMock(side_effect=lambda agent: agent)

    # RunHooks base class
    class _FakeRunHooks:
        async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
            pass

        async def on_handoff(
            self, context: Any, from_agent: Any, to_agent: Any
        ) -> None:
            pass

        async def on_agent_start(self, context: Any, agent: Any) -> None:
            pass

    mock.RunHooks = _FakeRunHooks
    mock._created_agents = created_agents
    return mock


# ---------------------------------------------------------------------------
# Generic topology
# ---------------------------------------------------------------------------


def _recording_trace() -> tuple[Any, Any, list[Any]]:
    """A real tracer behind the module's ``trace`` lookup, with every span's ``end`` spied.

    Returns the stand-in ``trace`` module, the exporter holding finished spans, and the
    ``end`` spies, so a test can check both what was exported and how often each span ended.
    """
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    end_spies: list[Any] = []

    def _start_span(name: str, *args: Any, **kwargs: Any) -> Any:
        span = tracer.start_span(name, *args, **kwargs)
        span.end = MagicMock(wraps=span.end)  # type: ignore[method-assign]
        end_spies.append(span.end)
        return span

    fake_trace = MagicMock()
    fake_trace.get_tracer.return_value.start_span.side_effect = _start_span
    return fake_trace, exporter, end_spies


def _assert_one_failed_graph_span(
    exporter: Any, end_spies: list[Any], message: str, track_calls: list[Any]
) -> None:
    from opentelemetry.trace import StatusCode

    assert [spy.call_count for spy in end_spies] == [1]
    spans = [s for s in exporter.get_finished_spans() if s.name == "launchdarkly.graph"]
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == message
    assert [e.name for e in span.events].count("exception") == 1
    assert (span.attributes or {}).get("launchdarkly.graph.key") == "test-graph"

    failures = [d for e, d in track_calls if e == "$ld:ai:graph:invocation_failure"]
    assert len(failures) == 1
    assert failures[0]["configKey"] == "test-graph"
    assert failures[0]["graphKey"] == "test-graph"


def _assert_two_runs_two_run_ids(
    exporter: Any, track_calls_per_run: list[list[tuple[str, Any]]]
) -> None:
    """Each run's graph span carries the ``runId`` of that run's graph-level events,
    and the two runs carry different ids."""
    spans = [s for s in exporter.get_finished_spans() if s.name == "launchdarkly.graph"]
    assert len(spans) == 2
    span_run_ids = [(s.attributes or {}).get("launchdarkly.run.id") for s in spans]
    for span_run_id, run_calls in zip(span_run_ids, track_calls_per_run, strict=True):
        assert span_run_id
        graph_events = [d for e, d in run_calls if e.startswith("$ld:ai:graph:")]
        assert graph_events
        for data in graph_events:
            assert data["runId"] == span_run_id
    assert span_run_ids[0] != span_run_ids[1]


def _assert_each_node_has_its_own_run_id(
    track_calls: list[tuple[str, Any]],
    graph_run_id: Any,
    graph_key: str,
    node_keys: set[str],
) -> set[str]:
    """Each node's events carry that node's own ``runId`` and the graph key, and every
    graph-level event carries the graph's ``runId``. Returns the node run ids."""
    assert graph_run_id
    graph_events = [d for e, d in track_calls if e.startswith("$ld:ai:graph:")]
    assert graph_events
    assert {d["runId"] for d in graph_events} == {graph_run_id}

    run_ids_by_node: dict[str, set[str]] = {}
    for event, data in track_calls:
        if event.startswith("$ld:ai:graph:"):
            continue
        assert data["graphKey"] == graph_key
        run_ids_by_node.setdefault(data["configKey"], set()).add(data["runId"])
    assert set(run_ids_by_node) == node_keys
    for run_ids in run_ids_by_node.values():
        assert len(run_ids) == 1
    node_run_ids = set().union(*run_ids_by_node.values())
    assert len(node_run_ids) == len(node_keys)
    assert graph_run_id not in node_run_ids
    return node_run_ids


def _assert_two_runs_use_their_own_run_ids(
    runs: list[tuple[list[tuple[str, Any]], Any]],
    graph_key: str,
    node_keys: set[str],
) -> None:
    """Two invocations of the same runner: each run tracks every node under its own
    ``runId``, and across both runs the node and graph run ids are all distinct."""
    assert len(runs) == 2
    node_run_ids: set[str] = set()
    graph_run_ids: set[str] = set()
    for track_calls, graph_run_id in runs:
        node_run_ids |= _assert_each_node_has_its_own_run_id(
            track_calls, graph_run_id, graph_key, node_keys
        )
        graph_run_ids.add(graph_run_id)
    assert len(node_run_ids) == 2 * len(node_keys)
    assert len(graph_run_ids) == 2
    assert not node_run_ids & graph_run_ids


class TestToOpenAIAgentsTopology:
    @pytest.mark.asyncio
    async def test_each_graph_node_translated(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            result = await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        assert result["response"] == "out"

    @pytest.mark.asyncio
    async def test_root_node_is_entry_point(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            await to_openai_agents(_make_def_promise(graph_def)).invoke("input-text")

        # Runner.run should be called with the root agent and input text
        agents_mock.Runner.run.assert_called_once()
        call_args = agents_mock.Runner.run.call_args
        assert "input-text" in call_args[0] or "input-text" == call_args[0][1]

    @pytest.mark.asyncio
    async def test_multimodal_history_is_structured_root_input(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()
        history = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "abc123",
                        },
                    }
                ],
            }
        ]

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            await to_openai_agents(_make_def_promise(graph_def)).invoke(
                "describe", None, history
            )

        root_input = agents_mock.Runner.run.call_args.args[1]
        assert isinstance(root_input, list)
        serialized = str(root_input)
        assert "input_image" in serialized
        assert "data:image/png;base64,abc123" in serialized

    @pytest.mark.asyncio
    async def test_terminal_nodes_no_handoff_tools(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        # Terminal root with no edges → handoff never called
        agents_mock.handoff.assert_not_called()

    @pytest.mark.asyncio
    async def test_handoff_tool_injected_for_edges(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _make_agents_mock(run_result)

        child = {
            "key": "child",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "child"},
            "meta": {},
            "edges": [],
            "is_terminal": True,
        }
        root = {
            "key": "root",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "root"},
            "meta": {},
            "edges": [{"source_key": "root", "target_key": "child"}],
            "is_terminal": False,
        }
        graph_def = _make_graph_def(
            nodes={"root": root, "child": child},
            edges=[{"source_key": "root", "target_key": "child"}],
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        # handoff() should be called for the child agent
        agents_mock.handoff.assert_called()

    @pytest.mark.asyncio
    async def test_cyclic_edge_is_dropped_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        agents_mock = _make_agents_mock(_make_run_result("out"))

        # root -> a -> b -> a: post-order builds b while a is still unbuilt.
        def _node(key: str, target: str) -> dict[str, Any]:
            return {
                "key": key,
                "config": {"model": {"name": "gpt-4o"}, "instructions": key},
                "meta": {},
                "edges": [{"source_key": key, "target_key": target}],
                "is_terminal": False,
            }

        edges = [("root", "a"), ("a", "b"), ("b", "a")]
        graph_def = _make_graph_def(
            nodes={
                "root": _node("root", "a"),
                "a": _node("a", "b"),
                "b": _node("b", "a"),
            },
            edges=[{"source_key": s, "target_key": t} for s, t in edges],
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        assert [a.name for a in agents_mock._created_agents] == ["b", "a", "root"]
        assert "handoffs" not in agents_mock._created_agents[0]._kw
        assert 'Dropping cyclic edge "b" -> "a"' in caplog.text

    @pytest.mark.asyncio
    async def test_runner_starts_at_root_and_returns_output(self) -> None:
        run_result = _make_run_result("final-output")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            result = await to_openai_agents(_make_def_promise(graph_def)).invoke(
                "input"
            )

        assert result["response"] == "final-output"


# ---------------------------------------------------------------------------
# OpenAI-specific specs
# ---------------------------------------------------------------------------


class TestToOpenAIAgentsOpenAISpecific:
    @pytest.mark.asyncio
    async def test_disabled_graph_throws(self) -> None:
        run_result = _make_run_result()
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def(enabled=False)

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with pytest.raises(ValueError, match="disabled"):
                await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

    @pytest.mark.asyncio
    async def test_null_root_throws(self) -> None:
        run_result = _make_run_result()
        agents_mock = _make_agents_mock(run_result)
        # nodes has key "other-node" but root_key is "root" → root=None
        graph_def = _make_graph_def(
            nodes={
                "other-node": {
                    "key": "other-node",
                    "config": {"model": {"name": "gpt-4o"}, "instructions": "hi"},
                    "meta": {},
                    "edges": [],
                    "is_terminal": True,
                }
            },
            root_key="root",
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with pytest.raises(ValueError):
                await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

    @pytest.mark.asyncio
    async def test_two_node_graph_creates_two_agents(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _make_agents_mock(run_result)

        child = {
            "key": "child",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "child"},
            "meta": {},
            "edges": [],
            "is_terminal": True,
        }
        root = {
            "key": "root",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "root"},
            "meta": {},
            "edges": [{"source_key": "root", "target_key": "child"}],
            "is_terminal": False,
        }
        graph_def = _make_graph_def(
            nodes={"root": root, "child": child},
            edges=[{"source_key": "root", "target_key": "child"}],
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        assert agents_mock.Agent.call_count == 2

    @pytest.mark.asyncio
    async def test_returns_response_and_usage(self) -> None:
        run_result = _make_run_result("answer")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            result = await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        assert result["response"] == "answer"
        assert "usage" in result

    @pytest.mark.asyncio
    async def test_success_path_emits_invocation_success_and_tokens(self) -> None:
        track_calls: list[str] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append(evt)
        )

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "test"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                await to_openai_agents(
                    _make_def_promise(graph_def),
                    opts={"context": ctx},
                ).invoke("hi")

        assert "$ld:ai:graph:invocation_success" in track_calls
        assert "$ld:ai:graph:path" not in track_calls

    @pytest.mark.asyncio
    async def test_error_path_emits_invocation_failure_and_rethrows(self) -> None:
        track_calls: list[str] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append(evt)
        )

        agents_mock = MagicMock()
        agents_mock.Agent = MagicMock(return_value=MagicMock(name="root"))
        agents_mock.Runner.run = AsyncMock(side_effect=RuntimeError("provider error"))
        agents_mock.handoff = MagicMock()

        class _FakeRunHooks:
            async def on_agent_end(self, *a: Any) -> None:
                pass

            async def on_handoff(self, *a: Any) -> None:
                pass

            async def on_agent_start(self, *a: Any) -> None:
                pass

        agents_mock.RunHooks = _FakeRunHooks
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "test"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                with pytest.raises(RuntimeError, match="provider error"):
                    await to_openai_agents(
                        _make_def_promise(graph_def),
                        opts={"context": ctx},
                    ).invoke("hi")

        assert "$ld:ai:graph:invocation_failure" in track_calls

    @pytest.mark.asyncio
    async def test_no_tracking_when_context_omitted(self) -> None:
        mock_ld_client = MagicMock()
        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        mock_ld_client.track.assert_not_called()

    @pytest.mark.asyncio
    async def test_span_end_called_on_success(self) -> None:
        import launchdarkly_ai_openai_agents.native_graph as ng_mod

        mock_span = MagicMock()
        mock_trace = MagicMock()
        mock_trace.get_tracer.return_value.start_span.return_value = mock_span

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(ng_mod, "trace", mock_trace):
                with patch.object(ng_mod, "_HAS_OTEL", True):
                    await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        mock_span.end.assert_called()

    @pytest.mark.asyncio
    async def test_span_end_called_on_error(self) -> None:
        import launchdarkly_ai_openai_agents.native_graph as ng_mod

        mock_span = MagicMock()
        mock_trace = MagicMock()
        mock_trace.get_tracer.return_value.start_span.return_value = mock_span

        agents_mock = MagicMock()
        agents_mock.Agent = MagicMock(return_value=MagicMock(name="root"))
        agents_mock.Runner.run = AsyncMock(side_effect=RuntimeError("fail"))
        agents_mock.handoff = MagicMock()

        class _FakeRunHooks:
            async def on_agent_end(self, *a: Any) -> None:
                pass

            async def on_handoff(self, *a: Any) -> None:
                pass

            async def on_agent_start(self, *a: Any) -> None:
                pass

        agents_mock.RunHooks = _FakeRunHooks
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(ng_mod, "trace", mock_trace):
                with patch.object(ng_mod, "_HAS_OTEL", True):
                    with pytest.raises(RuntimeError):
                        await to_openai_agents(_make_def_promise(graph_def)).invoke(
                            "hi"
                        )

        mock_span.end.assert_called()

    @pytest.mark.asyncio
    async def test_total_tokens_tracked_on_success(self) -> None:
        """Success path emits $ld:ai:graph:total_tokens."""
        track_calls: list[str] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append(evt)
        )

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "test"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                await to_openai_agents(
                    _make_def_promise(graph_def),
                    opts={"context": ctx},
                ).invoke("hi")

        assert "$ld:ai:graph:total_tokens" in track_calls

    @pytest.mark.asyncio
    async def test_otel_span_has_graph_key_attribute(self) -> None:
        """OTel span must have launchdarkly.graph.key attribute set to the graph key."""
        mock_span = MagicMock()
        mock_trace = MagicMock()
        mock_trace.get_tracer.return_value.start_span.return_value = mock_span

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "trace", mock_trace):
                with patch.object(_openai_ng, "_HAS_OTEL", True):
                    await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        set_attr_calls = {
            c[0][0]: c[0][1] for c in mock_span.set_attribute.call_args_list
        }
        assert "launchdarkly.graph.key" in set_attr_calls
        assert set_attr_calls["launchdarkly.graph.key"] == "test-graph"

    @pytest.mark.asyncio
    async def test_graph_span_carries_config_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The graph span must identify the config so Monitoring can link the trace."""
        monkeypatch.setenv("LD_ENVIRONMENT_ID", "env-123")
        mock_span = MagicMock()
        mock_trace = MagicMock()
        mock_trace.get_tracer.return_value.start_span.return_value = mock_span

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "u1"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=MagicMock()):
                with patch.object(_openai_ng, "trace", mock_trace):
                    with patch.object(_openai_ng, "_HAS_OTEL", True):
                        await to_openai_agents(
                            _make_def_promise(graph_def),
                            opts={"context": ctx},
                        ).invoke("hi")

        attrs = {c[0][0]: c[0][1] for c in mock_span.set_attribute.call_args_list}
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "test-graph"
        assert attrs["launchdarkly.graph.key"] == "test-graph"
        assert attrs["launchdarkly.run.id"]
        assert "launchdarkly.variation.key" in attrs
        assert attrs["context.contextKeys.user"] == "u1"

        events = {c[0][0]: c[0][1] for c in mock_span.add_event.call_args_list}
        assert events["feature_flag"] == {
            "feature_flag.key": "test-graph",
            "feature_flag.provider.name": "LaunchDarkly",
            "feature_flag.set.id": "env-123",
            "feature_flag.context.id": "u1",
            "feature_flag.contextKeys": '{"user":"u1"}',
        }

    @pytest.mark.asyncio
    async def test_tracking_events_carry_the_environment_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LD_ENVIRONMENT_ID", "env-123")
        payloads: list[Any] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: payloads.append(data)
        )

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "u1"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                await to_openai_agents(
                    _make_def_promise(graph_def),
                    opts={"context": ctx},
                ).invoke("hi")

        assert payloads
        for data in payloads:
            assert data["environmentId"] == "env-123"

    @pytest.mark.asyncio
    async def test_graph_events_are_keyed_to_the_graph(self) -> None:
        """Graph-level events carry the graph key, like the graph span and graph()."""
        calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: calls.append((evt, data))
        )

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "u1"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                await to_openai_agents(
                    _make_def_promise(graph_def),
                    opts={"context": ctx},
                ).invoke("hi")

        graph_events = [
            (e, d)
            for e, d in calls
            if e
            in (
                "$ld:ai:graph:invocation_success",
                "$ld:ai:graph:duration:total",
                "$ld:ai:graph:total_tokens",
            )
        ]
        assert len(graph_events) == 3
        for _, data in graph_events:
            assert data["configKey"] == "test-graph"
            assert data["graphKey"] == "test-graph"

    @pytest.mark.asyncio
    async def test_each_runner_call_gets_its_own_run_id(self) -> None:
        """Two calls on one runner: each span shares its run's id, and the ids differ."""
        fake_trace, exporter, _ = _recording_trace()
        track_calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append((evt, data))
        )

        agents_mock = _make_agents_mock(_make_run_result("done"))
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "trace", fake_trace):
                with patch.object(_openai_ng, "_HAS_OTEL", True):
                    with patch.object(
                        _openai_ng, "get_client", return_value=mock_ld_client
                    ):
                        # A task, unlike a bare coroutine, can be awaited on each call.
                        runner = to_openai_agents(
                            asyncio.ensure_future(_make_def_promise(graph_def)),
                            opts={"context": {"kind": "user", "key": "u1"}},
                        )
                        await runner.invoke("first")
                        first_run_calls = len(track_calls)
                        await runner.invoke("second")

        _assert_two_runs_two_run_ids(
            exporter,
            [track_calls[:first_run_calls], track_calls[first_run_calls:]],
        )

    @pytest.mark.asyncio
    async def test_each_node_is_tracked_under_its_own_run_id(self) -> None:
        """Root and handoff target each get their own run id; graph events keep the graph's.
        Invoking the same runner twice uses four node run ids and two graph run ids."""
        fake_trace, exporter, _ = _recording_trace()
        track_calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append((evt, data))
        )
        leaf = {
            "key": "leaf",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "leaf"},
            "meta": {},
            "edges": [],
            "is_terminal": True,
        }
        root = {
            "key": "root",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "root"},
            "meta": {},
            "edges": [{"source_key": "root", "target_key": "leaf"}],
            "is_terminal": False,
        }
        graph_def = _make_graph_def(
            nodes={"root": root, "leaf": leaf},
            edges=[{"source_key": "root", "target_key": "leaf"}],
        )
        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)

        async def _run_and_fire_hooks(agent: Any, text: str, hooks: Any = None) -> Any:
            root_agent = MagicMock()
            root_agent.name = "root"
            leaf_agent = MagicMock()
            leaf_agent.name = "leaf"
            await hooks.on_agent_start(None, root_agent)
            await hooks.on_handoff(None, root_agent, leaf_agent)
            await hooks.on_agent_start(None, leaf_agent)
            await hooks.on_agent_end(None, leaf_agent, "done")
            return run_result

        agents_mock.Runner.run = _run_and_fire_hooks

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "trace", fake_trace):
                with patch.object(_openai_ng, "_HAS_OTEL", True):
                    with patch.object(
                        _openai_ng, "get_client", return_value=mock_ld_client
                    ):
                        runner = to_openai_agents(
                            asyncio.ensure_future(_make_def_promise(graph_def)),
                            opts={"context": {"kind": "user", "key": "u1"}},
                        )
                        await runner.invoke("hi")
                        first_run_calls = len(track_calls)
                        await runner.invoke("hi again")

        spans = [
            s for s in exporter.get_finished_spans() if s.name == "launchdarkly.graph"
        ]
        assert "$ld:ai:graph:handoff_success" in [e for e, _ in track_calls]
        _assert_two_runs_use_their_own_run_ids(
            [
                (
                    calls,
                    (span.attributes or {}).get("launchdarkly.run.id"),
                )
                for calls, span in zip(
                    [track_calls[:first_run_calls], track_calls[first_run_calls:]],
                    spans,
                    strict=True,
                )
            ],
            "test-graph",
            {"root", "leaf"},
        )

    @staticmethod
    async def _run_root_leaf_graph(
        fire_hooks: Callable[[Any, Any, Any], Awaitable[None]],
    ) -> tuple[list[tuple[str, Any]], Any]:
        """Runs a root -> leaf graph whose run fires ``fire_hooks(hooks, root, leaf)``.
        Returns the tracked events and the graph span's run id."""
        fake_trace, exporter, _ = _recording_trace()
        track_calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append((evt, data))
        )
        graph_def = _make_graph_def(
            nodes={
                "root": {
                    "key": "root",
                    "config": {"model": {"name": "gpt-4o"}, "instructions": "root"},
                    "meta": {},
                    "edges": [{"source_key": "root", "target_key": "leaf"}],
                    "is_terminal": False,
                },
                "leaf": {
                    "key": "leaf",
                    "config": {"model": {"name": "gpt-4o"}, "instructions": "leaf"},
                    "meta": {},
                    "edges": [],
                    "is_terminal": True,
                },
            },
            edges=[{"source_key": "root", "target_key": "leaf"}],
        )
        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)

        async def _run(agent: Any, text: str, hooks: Any = None) -> Any:
            root_agent = MagicMock()
            root_agent.name = "root"
            leaf_agent = MagicMock()
            leaf_agent.name = "leaf"
            await fire_hooks(hooks, root_agent, leaf_agent)
            return run_result

        agents_mock.Runner.run = _run

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "trace", fake_trace):
                with patch.object(_openai_ng, "_HAS_OTEL", True):
                    with patch.object(
                        _openai_ng, "get_client", return_value=mock_ld_client
                    ):
                        await to_openai_agents(
                            _make_def_promise(graph_def),
                            opts={"context": {"kind": "user", "key": "u1"}},
                        ).invoke("hi")

        (span,) = [
            s for s in exporter.get_finished_spans() if s.name == "launchdarkly.graph"
        ]
        return track_calls, (span.attributes or {}).get("launchdarkly.run.id")

    @pytest.mark.asyncio
    async def test_handoff_target_without_a_start_hook_gets_its_own_run_id(
        self,
    ) -> None:
        """The handoff ends the root's entry and mints the target's run id, so each
        is tracked under its own run even when the Agents SDK fires no start hook."""

        async def fire(hooks: Any, root: Any, leaf: Any) -> None:
            await hooks.on_handoff(None, root, leaf)
            await hooks.on_agent_end(None, leaf, "done")

        track_calls, graph_run_id = await self._run_root_leaf_graph(fire)

        generations = [d for e, d in track_calls if e == "$ld:ai:generation:success"]
        assert [d["configKey"] for d in generations] == ["root", "leaf"]
        run_ids = {d["runId"] for d in generations}
        assert len(run_ids) == 2
        assert graph_run_id not in run_ids

    @staticmethod
    def _assert_three_entries_three_run_ids(
        track_calls: list[tuple[str, Any]], graph_run_id: Any
    ) -> None:
        generations = [d for e, d in track_calls if e == "$ld:ai:generation:success"]
        assert [d["configKey"] for d in generations] == ["root", "leaf", "root"]
        run_ids = {d["runId"] for d in generations}
        assert len(run_ids) == 3
        assert graph_run_id not in run_ids

    @pytest.mark.asyncio
    async def test_a_node_entered_twice_gets_a_run_id_per_entry(self) -> None:
        """root -> leaf -> root: each entry ends and the next one mints a new id, so
        the three entries carry three run ids."""

        async def fire(hooks: Any, root: Any, leaf: Any) -> None:
            await hooks.on_agent_start(None, root)
            await hooks.on_handoff(None, root, leaf)
            await hooks.on_agent_start(None, leaf)
            await hooks.on_handoff(None, leaf, root)
            await hooks.on_agent_start(None, root)
            await hooks.on_agent_end(None, root, "done")

        self._assert_three_entries_three_run_ids(*await self._run_root_leaf_graph(fire))

    @pytest.mark.asyncio
    async def test_a_reentry_without_a_second_start_hook_gets_a_new_run_id(
        self,
    ) -> None:
        """The handoff back to root mints the re-entry's id, so it is fresh even when
        no second start hook fires for root."""

        async def fire(hooks: Any, root: Any, leaf: Any) -> None:
            await hooks.on_agent_start(None, root)
            await hooks.on_handoff(None, root, leaf)
            await hooks.on_agent_start(None, leaf)
            await hooks.on_handoff(None, leaf, root)
            await hooks.on_agent_end(None, root, "done")

        self._assert_three_entries_three_run_ids(*await self._run_root_leaf_graph(fire))

    @pytest.mark.asyncio
    async def test_invocation_failure_is_keyed_to_the_graph(self) -> None:
        calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: calls.append((evt, data))
        )

        agents_mock = _make_agents_mock(_make_run_result("done"))
        agents_mock.Runner.run = AsyncMock(side_effect=RuntimeError("provider error"))
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "u1"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                with pytest.raises(RuntimeError):
                    await to_openai_agents(
                        _make_def_promise(graph_def),
                        opts={"context": ctx},
                    ).invoke("hi")

        failures = [d for e, d in calls if e == "$ld:ai:graph:invocation_failure"]
        assert len(failures) == 1
        assert failures[0]["configKey"] == "test-graph"

    @pytest.mark.asyncio
    async def test_agent_setup_error_fails_the_graph_span(self) -> None:
        """A setup error before the run ends one ERROR span and tracks the failure."""
        fake_trace, exporter, end_spies = _recording_trace()
        track_calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append((evt, data))
        )

        agents_mock = _make_agents_mock(_make_run_result("done"))
        agents_mock.Agent = MagicMock(side_effect=ValueError("bad agent"))
        graph_def = _make_graph_def()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "trace", fake_trace):
                with patch.object(_openai_ng, "_HAS_OTEL", True):
                    with patch.object(
                        _openai_ng, "get_client", return_value=mock_ld_client
                    ):
                        with pytest.raises(ValueError, match="bad agent"):
                            await to_openai_agents(
                                _make_def_promise(graph_def),
                                opts={"context": {"kind": "user", "key": "u1"}},
                            ).invoke("hi")

        agents_mock.Runner.run.assert_not_called()
        _assert_one_failed_graph_span(exporter, end_spies, "bad agent", track_calls)

    @pytest.mark.asyncio
    async def test_agent_end_hook_emits_generation_success(self) -> None:
        """agent_end hook must emit $ld:ai:generation:success for the agent's node."""
        track_calls: list[str] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append(evt)
        )

        captured_hooks: list[Any] = []
        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)

        # Fire on_agent_end inside Runner.run so the get_client patch is still active
        async def _run_and_fire_hook(agent: Any, text: str, hooks: Any = None) -> Any:
            if hooks:
                captured_hooks.append(hooks)
                root_agent_mock = MagicMock()
                root_agent_mock.name = "root"
                await hooks.on_agent_end(None, root_agent_mock, "output")
            return run_result

        agents_mock.Runner.run = _run_and_fire_hook
        graph_def = _make_graph_def()
        ctx = {"kind": "user", "key": "test"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                await to_openai_agents(
                    _make_def_promise(graph_def),
                    opts={"context": ctx},
                ).invoke("hi")

        assert captured_hooks, "hooks were not passed to Runner.run"
        assert "$ld:ai:generation:success" in track_calls

    @pytest.mark.asyncio
    async def test_path_entries_are_unique(self) -> None:
        """Each node key must appear at most once in path.
        When on_handoff adds the child key, on_agent_start must not add it again.
        """
        # Two-node graph: root -> child
        child = {
            "key": "child",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "child"},
            "meta": {},
            "edges": [],
            "is_terminal": True,
        }
        root = {
            "key": "root",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "root"},
            "meta": {},
            "edges": [{"source_key": "root", "target_key": "child"}],
            "is_terminal": False,
        }
        edges = [{"source_key": "root", "target_key": "child"}]
        graph_def = _make_graph_def(nodes={"root": root, "child": child}, edges=edges)

        _captured_path: list[str] = []
        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)

        # Fire both on_handoff (for child) and on_agent_start (for child)
        # to simulate what the OpenAI Agents SDK would do on a real handoff.
        async def _run_and_fire_hooks(agent: Any, text: str, hooks: Any = None) -> Any:
            if hooks:
                from_agent_mock = MagicMock()
                from_agent_mock.name = "root"
                to_agent_mock = MagicMock()
                to_agent_mock.name = "child"
                # on_handoff adds child to path
                await hooks.on_handoff(None, from_agent_mock, to_agent_mock)
                # on_agent_start should NOT add child again
                await hooks.on_agent_start(None, to_agent_mock)
            return run_result

        agents_mock.Runner.run = _run_and_fire_hooks

        # Capture OTel path attribute to inspect the path list
        mock_span = MagicMock()
        mock_trace = MagicMock()
        mock_trace.get_tracer.return_value.start_span.return_value = mock_span
        track_calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append((evt, data))
        )
        ld_context = {"kind": "user", "key": "test"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "trace", mock_trace):
                with patch.object(_openai_ng, "_HAS_OTEL", True):
                    with patch.object(
                        _openai_ng, "get_client", return_value=mock_ld_client
                    ):
                        await to_openai_agents(
                            _make_def_promise(graph_def),
                            opts={"context": ld_context},
                        ).invoke("hi")

        # Extract the path from the span set_attribute call for "launchdarkly.graph.path"
        path_val: str | None = None
        for call in mock_span.set_attribute.call_args_list:
            if call[0][0] == "launchdarkly.graph.path":
                path_val = call[0][1]
                break

        assert path_val is not None, "launchdarkly.graph.path attribute was not set"
        path_parts = [p for p in path_val.split("->") if p]
        child_occurrences = path_parts.count("child")
        assert child_occurrences <= 1, (
            f"'child' appeared {child_occurrences} times in path '{path_val}'. "
            "Each node key must appear at most once (on_agent_start must not re-add keys already in path)."
        )
        node_events = [
            data
            for evt, data in track_calls
            if evt == "$ld:ai:graph:node" and data.get("nodeKey") == "child"
        ]
        assert len(node_events) == 1
        assert node_events[0]["index"] == 0
        assert all(evt != "$ld:ai:graph:path" for evt, _ in track_calls)

    @pytest.mark.asyncio
    async def test_agent_handoff_hook_emits_handoff_success(self) -> None:
        """on_handoff hook must emit $ld:ai:graph:handoff_success."""
        track_calls: list[str] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append(evt)
        )

        captured_hooks: list[Any] = []

        # Two-node graph: root -> child
        child = {
            "key": "child",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "child"},
            "meta": {},
            "edges": [],
            "is_terminal": True,
        }
        root = {
            "key": "root",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "root"},
            "meta": {},
            "edges": [{"source_key": "root", "target_key": "child"}],
            "is_terminal": False,
        }
        edges = [{"source_key": "root", "target_key": "child"}]
        graph_def = _make_graph_def(nodes={"root": root, "child": child}, edges=edges)

        run_result = _make_run_result("done")
        agents_mock = _make_agents_mock(run_result)

        # Fire on_handoff inside Runner.run so the get_client patch is still active
        async def _run_and_fire_hook(agent: Any, text: str, hooks: Any = None) -> Any:
            if hooks:
                captured_hooks.append(hooks)
                from_agent_mock = MagicMock()
                from_agent_mock.name = "root"
                to_agent_mock = MagicMock()
                to_agent_mock.name = "child"
                await hooks.on_handoff(None, from_agent_mock, to_agent_mock)
            return run_result

        agents_mock.Runner.run = _run_and_fire_hook
        ctx = {"kind": "user", "key": "test"}

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(_openai_ng, "get_client", return_value=mock_ld_client):
                await to_openai_agents(
                    _make_def_promise(graph_def),
                    opts={"context": ctx},
                ).invoke("hi")

        assert captured_hooks, "hooks were not passed to Runner.run"
        assert "$ld:ai:graph:handoff_success" in track_calls


class TestNativeGraphModelParameters:
    @pytest.mark.asyncio
    async def test_no_never_forwarded_key_reaches_any_agent_or_the_run(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _make_agents_mock(run_result)
        agents_mock.ModelSettings = MagicMock(side_effect=lambda **kw: dict(kw))
        nodes = {
            "root": {
                "key": "root",
                "config": {
                    "model": {
                        "name": "gpt-4o",
                        "parameters": {
                            **NEVER_FORWARDED_BAG,
                            "temperature": 0.1,
                            "max_turns": 6,
                        },
                    },
                    "instructions": "help",
                },
                "meta": {"variationKey": "v1", "version": 1},
                "edges": [],
                "is_terminal": True,
            }
        }
        graph_def = _make_graph_def(nodes=nodes)

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            await to_openai_agents(_make_def_promise(graph_def)).invoke("hi")

        (root_agent,) = agents_mock._created_agents
        assert root_agent._kw["model_settings"] == {"temperature": 0.1}
        run_kwargs = agents_mock.Runner.run.call_args.kwargs
        assert run_kwargs["max_turns"] == 6
        assert not find_leaks({k: v for k, v in run_kwargs.items() if k != "hooks"})


class TestBuildNodeToolsSyncHandlers:
    """``_build_node_tools`` must accept sync handlers (native path skips wrap_tool_handlers).

    Built with the real ``agents`` package: a mocked module accepted ``agents.tool(...)``, which is
    a submodule in openai-agents, so the crash on every node with a tool went unseen (AIC-3716).
    """

    @staticmethod
    def _node(tool_name: str) -> GraphNode:
        return _to_graph_node(
            {
                "key": "root",
                "config": {
                    "tools": {tool_name: {"description": "d", "parameters": {}}},
                },
                "meta": {},
                "edges": [],
                "is_terminal": True,
            }
        )

    async def test_sync_handler_returns_string(self) -> None:
        from agents import FunctionTool

        [t] = _build_node_tools(self._node("weather"), {"weather": lambda a: "sunny"})

        assert isinstance(t, FunctionTool)
        assert t.name == "weather"
        assert await t.on_invoke_tool(MagicMock(), '{"city": "Paris"}') == "sunny"

    async def test_async_handler_is_awaited(self) -> None:
        async def async_handler(args: Any) -> str:
            return f"async:{args.get('q')}"

        [t] = _build_node_tools(self._node("lookup"), {"lookup": async_handler})

        assert await t.on_invoke_tool(MagicMock(), '{"q": "hi"}') == "async:hi"

    async def test_sync_handler_returning_awaitable_is_awaited(self) -> None:
        async def _inner() -> str:
            return "done"

        def sync_wrapper(_args: Any) -> Any:
            return _inner()

        [t] = _build_node_tools(self._node("my-tool"), {"my-tool": sync_wrapper})

        assert await t.on_invoke_tool(MagicMock(), "") == "done"


class TestNativeGraphRunsANodeWithAToolOnTheRealSdk:
    """The real ``agents`` package runs the graph; only the model is fake (AIC-3716)."""

    async def test_tool_call_reaches_the_handler_and_the_run_completes(self) -> None:
        from agents import FunctionTool, ModelResponse, Usage
        from agents.models.interface import Model
        from agents.models.multi_provider import MultiProvider
        from agents.tracing import get_trace_provider
        from openai.types.responses import (
            ResponseFunctionToolCall,
            ResponseOutputMessage,
            ResponseOutputText,
        )

        # Not strict-mode shaped (`limit` optional, no additionalProperties), so a rewrite shows.
        schema = {
            "type": "object",
            "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["q"],
        }
        seen_tools: list[list[Any]] = []

        class _FakeModel(Model):
            """Turn 1 calls the tool; turn 2 answers with the tool's result."""

            async def get_response(self, *args: Any, **kwargs: Any) -> Any:
                seen_tools.append(list(kwargs["tools"]))
                items = kwargs["input"]
                outputs = [
                    i["output"]
                    for i in (items if isinstance(items, list) else [])
                    if isinstance(i, dict) and i.get("type") == "function_call_output"
                ]
                if outputs:
                    output: list[Any] = [
                        ResponseOutputMessage(
                            id="m1",
                            type="message",
                            role="assistant",
                            status="completed",
                            content=[
                                ResponseOutputText(
                                    type="output_text",
                                    text=f"answer: {outputs[-1]}",
                                    annotations=[],
                                )
                            ],
                        )
                    ]
                else:
                    output = [
                        ResponseFunctionToolCall(
                            id="fc1",
                            call_id="call1",
                            type="function_call",
                            name="lookup",
                            arguments='{"q": "hi"}',
                        )
                    ]
                return ModelResponse(output=output, usage=Usage(), response_id=None)

            def stream_response(self, *args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError

        calls: list[Any] = []

        def lookup(args: Any) -> str:
            calls.append(args)
            return f"found {args['q']}"

        nodes = {
            "root": {
                "key": "root",
                "config": {
                    "model": {"name": "gpt-4o"},
                    "instructions": "help",
                    "tools": {
                        "lookup": {"description": "Look up", "parameters": schema}
                    },
                },
                "meta": {"variationKey": "v1", "version": 1},
                "edges": [],
                "is_terminal": True,
            }
        }
        # Never export this run's trace to OpenAI, whatever OPENAI_API_KEY is set. The
        # exporter sends in the background, so only stopping the trace itself is enough.
        # `set_tracing_disabled` has no undo; patching its flag restores the exact prior state.
        with (
            patch.object(get_trace_provider(), "_manual_disabled", True),
            patch.object(MultiProvider, "get_model", return_value=_FakeModel()),
        ):
            result = await to_openai_agents(
                _make_def_promise(_make_graph_def(nodes=nodes)),
                {"tool_handlers": {"lookup": lookup}},
            ).invoke("q")

        assert calls == [{"q": "hi"}]
        assert result["response"] == "answer: found hi"
        [tool] = seen_tools[0]
        assert isinstance(tool, FunctionTool)
        assert (tool.name, tool.description) == ("lookup", "Look up")
        assert tool.params_json_schema == schema


class TestNativeGraphRunIdsOnTheRealSdk:
    """The real ``agents`` package fires the hooks; only the model is fake. An agent
    that hands off gets ``on_handoff`` and no ``on_agent_end``, so the handoff must
    end its entry and track its generation."""

    @staticmethod
    async def _run(root_calls_tool: bool) -> tuple[list[tuple[str, Any]], Any]:
        from agents import ModelResponse, Usage
        from agents.models.interface import Model
        from agents.models.multi_provider import MultiProvider
        from agents.tracing import get_trace_provider
        from openai.types.responses import (
            ResponseFunctionToolCall,
            ResponseOutputMessage,
            ResponseOutputText,
        )

        def _call(name: str, call_id: str) -> Any:
            return ResponseFunctionToolCall(
                id=f"fc-{call_id}",
                call_id=call_id,
                type="function_call",
                name=name,
                arguments="{}",
            )

        class _FakeModel(Model):
            """root: optionally calls ``lookup``, then hands off to leaf. leaf answers."""

            async def get_response(self, *args: Any, **kwargs: Any) -> Any:
                system = args[0] if args else kwargs.get("system_instructions")
                items = kwargs["input"] if "input" in kwargs else args[1]
                items = items if isinstance(items, list) else []
                handoffs = kwargs["handoffs"] if "handoffs" in kwargs else args[5]
                looked_up = any(
                    isinstance(i, dict) and i.get("type") == "function_call_output"
                    for i in items
                )
                output: list[Any]
                if system == "root" and root_calls_tool and not looked_up:
                    output = [_call("lookup", "c1")]
                elif system == "root":
                    output = [_call(handoffs[0].tool_name, "c2")]
                else:
                    output = [
                        ResponseOutputMessage(
                            id="m1",
                            type="message",
                            role="assistant",
                            status="completed",
                            content=[
                                ResponseOutputText(
                                    type="output_text", text="done", annotations=[]
                                )
                            ],
                        )
                    ]
                return ModelResponse(output=output, usage=Usage(), response_id=None)

            def stream_response(self, *args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError

        root_config: dict[str, Any] = {
            "model": {"name": "gpt-4o"},
            "instructions": "root",
        }
        if root_calls_tool:
            root_config["tools"] = {
                "lookup": {
                    "description": "Look up",
                    "parameters": {"type": "object", "properties": {}},
                }
            }
        graph_def = _make_graph_def(
            nodes={
                "root": {
                    "key": "root",
                    "config": root_config,
                    "meta": {},
                    "edges": [{"source_key": "root", "target_key": "leaf"}],
                    "is_terminal": False,
                },
                "leaf": {
                    "key": "leaf",
                    "config": {"model": {"name": "gpt-4o"}, "instructions": "leaf"},
                    "meta": {},
                    "edges": [],
                    "is_terminal": True,
                },
            },
            edges=[{"source_key": "root", "target_key": "leaf"}],
        )
        fake_trace, exporter, _ = _recording_trace()
        track_calls: list[tuple[str, Any]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append((evt, data))
        )
        # Never export this run's trace to OpenAI (see the test above).
        with (
            patch.object(get_trace_provider(), "_manual_disabled", True),
            patch.object(MultiProvider, "get_model", return_value=_FakeModel()),
            patch.object(_openai_ng, "trace", fake_trace),
            patch.object(_openai_ng, "_HAS_OTEL", True),
            patch.object(_openai_ng, "get_client", return_value=mock_ld_client),
        ):
            result = await to_openai_agents(
                _make_def_promise(graph_def),
                {
                    "context": {"kind": "user", "key": "u1"},
                    "tool_handlers": {"lookup": lambda _args: "clue"},
                },
            ).invoke("hi")

        assert result["response"] == "done"
        (span,) = [
            s for s in exporter.get_finished_spans() if s.name == "launchdarkly.graph"
        ]
        return track_calls, (span.attributes or {}).get("launchdarkly.run.id")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("root_calls_tool", [False, True])
    async def test_a_node_that_hands_off_is_tracked_under_its_own_run_id(
        self, root_calls_tool: bool
    ) -> None:
        track_calls, graph_run_id = await self._run(root_calls_tool)

        generations = [d for e, d in track_calls if e == "$ld:ai:generation:success"]
        assert [d["configKey"] for d in generations] == ["root", "leaf"]
        assert "$ld:ai:graph:handoff_success" in [e for e, _ in track_calls]
        _assert_each_node_has_its_own_run_id(
            track_calls, graph_run_id, "test-graph", {"root", "leaf"}
        )


class TestNativeGraphForwardsExactlyTheCrossSdkList:
    """The native graph builds each agent's ``ModelSettings`` with the handler's own forwarding
    and reads the root's ``max_turns`` for the run, so a probe of one node finds exactly the
    cross-SDK OpenAI Agents list."""

    @pytest.mark.asyncio
    async def test_root_agent_and_run(self) -> None:
        import dataclasses

        from agents import ModelSettings

        async def call(parameters: dict[str, Any]) -> object:
            agents_mock = _make_agents_mock(_make_run_result("out"))
            # Validated by the real ModelSettings, so a value the SDK rejects fails the probe.
            agents_mock.ModelSettings = MagicMock(
                side_effect=lambda **kw: (ModelSettings(**kw), dict(kw))[1]
            )
            nodes = {
                "root": {
                    "key": "root",
                    "config": {
                        "model": {"name": "gpt-4o", "parameters": parameters},
                        "instructions": "help",
                    },
                    "meta": {"variationKey": "v1", "version": 1},
                    "edges": [],
                    "is_terminal": True,
                }
            }
            with patch(
                "importlib.import_module",
                side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
            ):
                await to_openai_agents(
                    _make_def_promise(_make_graph_def(nodes=nodes))
                ).invoke("hi")
            (root_agent,) = agents_mock._created_agents
            run_kwargs = agents_mock.Runner.run.call_args.kwargs
            return (
                root_agent._kw.get("model_settings"),
                {k: v for k, v in run_kwargs.items() if k not in {"hooks", "context"}},
            )

        candidates = candidate_keys(
            (f.name for f in dataclasses.fields(ModelSettings)), OPENAI_AGENTS
        )
        assert (
            await probe_forwarded_keys(
                candidates, call, overrides={"tool_choice": "required"}
            )
            == OPENAI_AGENTS
        )


class TestNodeToolsFailClosed:
    """A node offers only its attached tools that have a function handler."""

    async def test_offers_only_attached_tools_with_a_function_handler(self) -> None:
        node = _to_graph_node(
            {
                "key": "root",
                "config": {
                    "tools": {
                        "safe": {"description": "d", "parameters": {}},
                        "missing": {"description": "d", "parameters": {}},
                        "web": {"description": "d", "parameters": {}},
                    },
                },
                "meta": {},
                "edges": [],
                "is_terminal": True,
            }
        )
        tools = _build_node_tools(
            node,
            {
                "safe": lambda a: "ok",
                "privileged": lambda a: "ran",
                "web": NativeTool("web_search"),
            },
        )
        assert [t.name for t in tools] == ["safe"]


_WEATHER_SKILL_BODY = "---\nname: W\n---\nWeather.\n"


@pytest.fixture
def weather_skill_store() -> Iterator[None]:
    """A store holding skill ``weather`` v1, which pins the ``get-weather`` tool."""
    set_skill_store(
        InMemorySkillStore(
            {
                "weather:1": {
                    "key": "weather",
                    "version": 1,
                    "content": _WEATHER_SKILL_BODY,
                    "contentHash": hashlib.sha256(
                        _WEATHER_SKILL_BODY.encode()
                    ).hexdigest(),
                    "tools": [
                        {
                            "type": "function",
                            "name": "get-weather",
                            "description": "d",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                }
            }
        )
    )
    try:
        yield
    finally:
        # set_skill_store(None) is a no-op by design; clear the store itself.
        from launchdarkly_ai_server.skills_core import clear_state

        clear_state()


@pytest.mark.asyncio
async def test_native_graph_adapters_offer_a_nodes_skill_tools(
    weather_skill_store: None,
) -> None:
    """TESTING.md §3.21a: the root attaches the weather skill and gets ``get-weather`` beside its
    own tool and its handoff; the child does not attach it and does not get it."""
    from agents import FunctionTool

    agents_mock = _make_agents_mock(_make_run_result("out"))
    agents_mock.FunctionTool = FunctionTool
    child = {
        "key": "child",
        "config": {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "instructions": "child",
            "tools": {"leaf-tool": {"description": "d", "parameters": {}}},
        },
        "meta": {},
        "edges": [],
        "is_terminal": True,
    }
    root = {
        "key": "root",
        "config": {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "instructions": "root",
            "tools": {"lookup": {"description": "d", "parameters": {}}},
            "skills": [{"key": "weather", "version": 1}],
        },
        "meta": {},
        "edges": [{"source_key": "root", "target_key": "child"}],
        "is_terminal": False,
    }
    graph_def = _make_graph_def(
        nodes={"root": root, "child": child},
        edges=[{"source_key": "root", "target_key": "child"}],
    )

    with patch(
        "importlib.import_module",
        side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
    ):
        await to_openai_agents(
            _make_def_promise(graph_def),
            opts={
                "tool_handlers": {
                    "get-weather": lambda a: "sunny",
                    "lookup": lambda a: "found",
                    "leaf-tool": lambda a: "leafed",
                }
            },
        ).invoke("hi")

    by_name = {a.name: a._kw for a in agents_mock._created_agents}
    assert sorted(by_name) == ["child", "root"]
    root_kw, child_kw = by_name["root"], by_name["child"]
    # The root keeps its own tool, gains the skill's, and keeps its handoff to the child.
    assert [t.name for t in root_kw["tools"]] == ["lookup", "get-weather"]
    assert [h.name for h in root_kw["handoffs"]] == ["child"]
    # The child does not attach the skill, so it is offered only its own tool.
    assert [t.name for t in child_kw["tools"]] == ["leaf-tool"]


@pytest.mark.asyncio
@pytest.mark.parametrize("premerged", [False, True], ids=["unmerged", "merged"])
async def test_native_graph_adapters_merge_skill_tools_once(
    weather_skill_store: None,
    premerged: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TESTING.md §3.21a, *Skill tools are merged once*: the adapter always calls the merge. An
    unmerged config (a Python public graph node) is merged, reading the skill once. A config
    core already merged is used as is: no second read, and no variation/skill conflict warning
    for the skill tool already in its tools."""
    from agents import FunctionTool

    from launchdarkly_ai_server import _config_with_skill_tools
    from launchdarkly_ai_server.skills_core import get_store

    config: dict[str, Any] = {
        "model": {"name": "gpt-4o"},
        "provider": {"name": "OpenAI"},
        "instructions": "root",
        "tools": {"lookup": {"description": "d", "parameters": {}}},
        "skills": [{"key": "weather", "version": 1}],
    }
    if premerged:
        config = _config_with_skill_tools("root", config)  # type: ignore[arg-type, assignment]
    store = get_store()
    assert store is not None
    reads: list[str] = []
    real_get = store.get_object

    def counting_get(kind: str, key: str, version: Any = None) -> Any:
        reads.append(key)
        return real_get(kind, key, version)

    store.get_object = counting_get  # type: ignore[method-assign]
    agents_mock = _make_agents_mock(_make_run_result("out"))
    agents_mock.FunctionTool = FunctionTool
    root = {
        "key": "root",
        "config": config,
        "meta": {},
        "edges": [],
        "is_terminal": True,
    }
    graph_def = _make_graph_def(nodes={"root": root}, edges=[])

    with (
        caplog.at_level("WARNING"),
        patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ),
    ):
        await to_openai_agents(
            _make_def_promise(graph_def),
            opts={
                "tool_handlers": {
                    "get-weather": lambda a: "sunny",
                    "lookup": lambda a: "found",
                }
            },
        ).invoke("hi")

    (root_kw,) = [a._kw for a in agents_mock._created_agents]
    assert [t.name for t in root_kw["tools"]] == ["lookup", "get-weather"]
    assert reads == ([] if premerged else ["weather"])
    assert not [r for r in caplog.records if "both define tool" in r.getMessage()]


class TestNativeGraphFailedAndCancelledNodes:
    """A failed or cancelled native graph run ends each node entry still open with
    ``$ld:ai:generation:error`` under that entry's run id, plus the tokens it had
    spent, and fails the graph span and graph events, the same as ``config()``."""

    _ROOT_LEAF: ClassVar[dict[str, Any]] = {
        "root": {
            "key": "root",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "root"},
            "meta": {},
            "edges": [{"source_key": "root", "target_key": "leaf"}],
            "is_terminal": False,
        },
        "leaf": {
            "key": "leaf",
            "config": {"model": {"name": "gpt-4o"}, "instructions": "leaf"},
            "meta": {},
            "edges": [],
            "is_terminal": True,
        },
    }

    @staticmethod
    def _llm_response(input_tokens: int, output_tokens: int) -> Any:
        response = MagicMock()
        response.usage.input_tokens = input_tokens
        response.usage.output_tokens = output_tokens
        return response

    async def _run(self, fire_hooks: Callable[[Any, Any, Any], Awaitable[Any]]) -> None:
        """Runs root -> leaf with a run that calls ``fire_hooks(hooks, root, leaf)``,
        which raises, and re-raises it. Leaves the (event, data, value) triples and the
        graph span on ``self._last``."""
        fake_trace, exporter, end_spies = _recording_trace()
        calls: list[tuple[str, Any, Any]] = []
        client = MagicMock()
        client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: calls.append((evt, data, val))
        )
        agents_mock = _make_agents_mock(_make_run_result("done"))

        async def _run(agent: Any, text: str, hooks: Any = None, **kw: Any) -> Any:
            root_agent = MagicMock()
            root_agent.name = "root"
            leaf_agent = MagicMock()
            leaf_agent.name = "leaf"
            return await fire_hooks(hooks, root_agent, leaf_agent)

        agents_mock.Runner.run = _run
        graph_def = _make_graph_def(
            nodes=self._ROOT_LEAF,
            edges=[{"source_key": "root", "target_key": "leaf"}],
        )
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
            ),
            patch.object(_openai_ng, "trace", fake_trace),
            patch.object(_openai_ng, "_HAS_OTEL", True),
            patch.object(_openai_ng, "get_client", return_value=client),
        ):
            raised: BaseException | None = None
            try:
                await to_openai_agents(
                    _make_def_promise(graph_def),
                    opts={"context": {"kind": "user", "key": "u1"}},
                ).invoke("hi")
            except BaseException as exc:
                raised = exc
        assert [spy.call_count for spy in end_spies] == [1]
        (span,) = [
            s for s in exporter.get_finished_spans() if s.name == "launchdarkly.graph"
        ]
        self._last = (calls, span)
        assert raised is not None
        raise raised

    @staticmethod
    def _by_node(calls: list[tuple[str, Any, Any]], key: str) -> list[tuple[str, Any]]:
        return [
            (e, v)
            for e, d, v in calls
            if not e.startswith("$ld:ai:graph:") and d["configKey"] == key
        ]

    async def test_a_later_node_failure_fails_only_that_node(self) -> None:
        from opentelemetry.trace import StatusCode

        class RateLimitError(Exception):
            status_code = 429

        async def fire(hooks: Any, root: Any, leaf: Any) -> Any:
            await hooks.on_agent_start(None, root)
            await hooks.on_llm_end(None, root, self._llm_response(4, 1))
            await hooks.on_handoff(None, root, leaf)
            await hooks.on_agent_start(None, leaf)
            await hooks.on_llm_end(None, leaf, self._llm_response(7, 3))
            raise RateLimitError("slow down")

        with pytest.raises(RateLimitError):
            await self._run(fire)
        calls, span = self._last
        assert self._by_node(calls, "root") == [("$ld:ai:generation:success", 1)]
        assert self._by_node(calls, "leaf") == [
            ("$ld:ai:generation:error", 1),
            ("$ld:ai:tokens:total", 10),
            ("$ld:ai:tokens:input", 7),
            ("$ld:ai:tokens:output", 3),
        ]
        leaf_ids = {
            d["runId"]
            for e, d, _ in calls
            if d.get("configKey") == "leaf" and not e.startswith("$ld:ai:graph:")
        }
        assert len(leaf_ids) == 1
        graph_events = [e for e, _, _ in calls if e.startswith("$ld:ai:graph:")]
        assert graph_events[-2:] == [
            "$ld:ai:graph:duration:total",
            "$ld:ai:graph:invocation_failure",
        ]
        assert graph_events.count("$ld:ai:graph:invocation_failure") == 1
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["error.type"] == "RateLimitError"
        assert span.attributes["http.response.status_code"] == 429

    async def test_a_failure_before_any_usage_sends_no_tokens(self) -> None:
        async def fire(hooks: Any, root: Any, leaf: Any) -> Any:
            await hooks.on_agent_start(None, root)
            raise RuntimeError("first call failed")

        with pytest.raises(RuntimeError):
            await self._run(fire)
        calls, span = self._last
        assert self._by_node(calls, "root") == [("$ld:ai:generation:error", 1)]
        assert span.attributes["error.type"] == "RuntimeError"
        assert [e.name for e in span.events].count("exception") == 1

    async def test_a_cancelled_run_is_a_failure_and_still_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        async def fire(hooks: Any, root: Any, leaf: Any) -> Any:
            await hooks.on_agent_start(None, root)
            await hooks.on_llm_end(None, root, self._llm_response(2, 2))
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await self._run(fire)
        calls, span = self._last
        assert self._by_node(calls, "root") == [
            ("$ld:ai:generation:error", 1),
            ("$ld:ai:tokens:total", 4),
            ("$ld:ai:tokens:input", 2),
            ("$ld:ai:tokens:output", 2),
        ]
        graph_events = [e for e, _, _ in calls if e.startswith("$ld:ai:graph:")]
        assert graph_events.count("$ld:ai:graph:invocation_failure") == 1
        assert graph_events.count("$ld:ai:graph:duration:total") == 1
        assert "$ld:ai:graph:invocation_success" not in graph_events
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["error.type"] == "cancelled"
        assert span.attributes["launchdarkly.run.cancelled"] is True
        assert [e.name for e in span.events].count("exception") == 0

    async def test_a_setup_failure_ends_no_node(self) -> None:
        # The run never started, so no node entry was open.
        calls: list[tuple[str, Any]] = []
        client = MagicMock()
        client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: calls.append((evt, data))
        )
        agents_mock = _make_agents_mock(_make_run_result("done"))
        agents_mock.Agent = MagicMock(side_effect=ValueError("bad agent"))
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
            ),
            patch.object(_openai_ng, "get_client", return_value=client),
            pytest.raises(ValueError),
        ):
            await to_openai_agents(
                _make_def_promise(_make_graph_def()),
                opts={"context": {"kind": "user", "key": "u1"}},
            ).invoke("hi")
        assert "$ld:ai:generation:error" not in [e for e, _ in calls]
        assert [e for e, _ in calls].count("$ld:ai:graph:invocation_failure") == 1
