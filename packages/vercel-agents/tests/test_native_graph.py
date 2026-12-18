"""Test-first contract for ``to_vercel_agents``.

The ``ai`` runtime is fully mocked. The suite describes topology, handoff,
history, usage, telemetry, and cleanup without gateway credentials or I/O.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import launchdarkly_ai_vercel_agents.native_graph as native_graph_mod
from launchdarkly_ai_server import (
    GraphDefinition,
    GraphEdge,
    GraphNode,
    InMemorySkillStore,
    set_skill_store,
)
from launchdarkly_ai_vercel_agents.native_graph import to_vercel_agents


def _edge(source: str, target: str) -> GraphEdge:
    return GraphEdge(
        key=f"{source}-{target}",
        source_key=source,
        target_key=target,
        handoff={"description": f"Transfer to {target}"},
    )


def _node(
    key: str,
    *,
    edges: list[GraphEdge] | None = None,
    tools: dict[str, Any] | None = None,
) -> GraphNode:
    node_edges = edges or []
    return GraphNode(
        key=key,
        config={
            "model": {"name": f"gateway/{key}", "parameters": {"temperature": 0.1}},
            "provider": {"name": "Gateway"},
            "instructions": f"instructions for {key}",
            "tools": tools or {},
        },
        meta={"variationKey": f"variation-{key}", "version": 1},
        edges=node_edges,
        is_terminal=not node_edges,
    )


def _graph(
    *,
    enabled: bool = True,
    include_node_tool: bool = False,
) -> GraphDefinition:
    root_edge = _edge("root", "leaf")
    root = _node(
        "root",
        edges=[root_edge],
        tools=(
            {"lookup": {"description": "Look up", "parameters": {"type": "object"}}}
            if include_node_tool
            else None
        ),
    )
    leaf = _node("leaf")
    nodes = {"root": root, "leaf": leaf}

    async def _traverse(fn: Any, ctx: Any = None) -> None:
        for node in (root, leaf):
            value = fn(node)
            if hasattr(value, "__await__"):
                await value

    async def _unused(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("native graph must not call GraphDefinition.run_node")

    return GraphDefinition(
        key="vercel-graph",
        enabled=enabled,
        root=root,
        get_node=lambda key: nodes.get(key),
        get_child_nodes=lambda key: [leaf] if key == "root" else [],
        get_parent_nodes=lambda key: [root] if key == "leaf" else [],
        terminal_nodes=lambda: [leaf],
        is_terminal=lambda key: key == "leaf",
        edges_from=lambda key: [root_edge] if key == "root" else [],
        run_node=_unused,
        route=_unused,
        traverse=_traverse,
        reverse_traverse=_traverse,
    )


async def _definition(value: GraphDefinition) -> GraphDefinition:
    return value


class RunStream:
    def __init__(
        self,
        text: str,
        *,
        input_tokens: int,
        output_tokens: int,
        on_enter: Any = None,
    ) -> None:
        # ``AgentStream`` exposes ``output``, not ``text``.
        self.output = text
        self.messages: list[Any] = [
            SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=input_tokens, output_tokens=output_tokens
                )
            )
        ]
        self.exited = 0
        self.on_enter = on_enter

    async def __aenter__(self) -> RunStream:
        if self.on_enter is not None:
            value = self.on_enter()
            if hasattr(value, "__await__"):
                await value
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.exited += 1

    def __aiter__(self) -> RunStream:
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration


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


@pytest.fixture
def ai_runtime() -> MagicMock:
    runtime = MagicMock()
    runtime.get_model = MagicMock(side_effect=lambda name: f"model:{name}")
    runtime.system_message = MagicMock(
        side_effect=lambda content: {"role": "system", "content": content}
    )
    runtime.user_message = MagicMock(
        side_effect=lambda *content: {
            "role": "user",
            "content": content[0] if len(content) == 1 else list(content),
        }
    )
    runtime.assistant_message = MagicMock(
        side_effect=lambda *content: {
            "role": "assistant",
            "content": content[0] if len(content) == 1 else list(content),
        }
    )
    runtime.file_part = MagicMock(
        side_effect=lambda value, media_type=None: {
            "type": "file",
            "value": value,
            "media_type": media_type,
        }
    )
    runtime.tool = MagicMock(
        side_effect=lambda fn=None, **kwargs: (
            SimpleNamespace(execute=fn, **kwargs) if fn is not None else kwargs
        )
    )
    runtime.Tool = MagicMock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    runtime.AgentTool = MagicMock(
        side_effect=lambda tool, fn: SimpleNamespace(tool=tool, fn=fn, name=tool.name)
    )
    runtime.InferenceRequestParams = MagicMock(return_value=object())
    runtime._follow_handoff = False
    created: list[Any] = []

    def _agent(**kwargs: Any) -> MagicMock:
        agent = MagicMock()
        agent.kwargs = kwargs
        index = len(created)

        async def _select_handoff() -> None:
            if index != 0 or not runtime._follow_handoff:
                return
            handoff = next(
                tool
                for tool in kwargs.get("tools", [])
                if tool.name == "transfer_to_leaf"
            )
            await handoff.execute()

        agent.run = MagicMock(
            return_value=RunStream(
                "root answer" if index == 0 else "leaf answer",
                input_tokens=10 if index == 0 else 4,
                output_tokens=3 if index == 0 else 2,
                on_enter=_select_handoff,
            )
        )
        created.append(agent)
        return agent

    runtime.Agent = MagicMock(side_effect=_agent)
    runtime._created = created
    with patch.object(native_graph_mod, "ai", runtime):
        yield runtime


class TestTopology:
    @pytest.mark.asyncio
    async def test_constructs_one_native_agent_per_node(
        self, ai_runtime: MagicMock
    ) -> None:
        runner = to_vercel_agents(_definition(_graph()))
        await runner.invoke("hello")
        assert ai_runtime.Agent.call_count == 2
        assert ai_runtime.get_model.call_args_list[0].args == ("gateway/root",)
        assert ai_runtime.get_model.call_args_list[1].args == ("gateway/leaf",)

    @pytest.mark.asyncio
    async def test_each_agent_gets_its_own_instructions_and_settings(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime._follow_handoff = True
        await to_vercel_agents(_definition(_graph())).invoke("hello")
        root_messages = ai_runtime._created[0].run.call_args.kwargs["messages"]
        leaf_messages = ai_runtime._created[1].run.call_args.kwargs["messages"]
        assert "instructions for root" in str(root_messages)
        assert "instructions for leaf" in str(leaf_messages)
        assert all(
            call.kwargs["params"] is ai_runtime.InferenceRequestParams.return_value
            for agent in ai_runtime._created
            for call in agent.run.call_args_list
        )
        assert ai_runtime.TemperatureSamplerParams.call_count == 2
        assert all(
            call.kwargs == {"temperature": 0.1}
            for call in ai_runtime.TemperatureSamplerParams.call_args_list
        )

    @pytest.mark.asyncio
    async def test_non_terminal_node_has_transfer_tool_per_edge(
        self, ai_runtime: MagicMock
    ) -> None:
        await to_vercel_agents(_definition(_graph())).invoke("hello")
        root_tools = ai_runtime.Agent.call_args_list[0].kwargs["tools"]
        assert [
            tool.name for tool in root_tools if tool.name.startswith("transfer_to_")
        ] == ["transfer_to_leaf"]
        transfer = next(tool for tool in root_tools if tool.name == "transfer_to_leaf")
        assert await transfer.execute(reason="the leaf owns this") == "leaf"

    @pytest.mark.asyncio
    async def test_terminal_node_has_no_handoff_tools(
        self, ai_runtime: MagicMock
    ) -> None:
        await to_vercel_agents(_definition(_graph())).invoke("hello")
        leaf_tools = ai_runtime.Agent.call_args_list[1].kwargs.get("tools", [])
        assert not [tool for tool in leaf_tools if tool.name.startswith("transfer_to_")]

    @pytest.mark.asyncio
    async def test_node_tools_are_included_with_global_handlers(
        self, ai_runtime: MagicMock
    ) -> None:
        lookup = MagicMock(return_value="found")
        await to_vercel_agents(
            _definition(_graph(include_node_tool=True)),
            {"tool_handlers": {"lookup": lookup}},
        ).invoke("hello")
        root_tools = ai_runtime.Agent.call_args_list[0].kwargs["tools"]
        node_tool = next(tool for tool in root_tools if tool.name == "lookup")
        assert await node_tool.execute(key="x") == "found"
        lookup.assert_called_once_with({"key": "x"})

    @pytest.mark.asyncio
    async def test_disabled_graph_raises(self, ai_runtime: MagicMock) -> None:
        with pytest.raises(ValueError, match="disabled"):
            await to_vercel_agents(_definition(_graph(enabled=False))).invoke("hello")


class TestInvocation:
    @pytest.mark.asyncio
    async def test_stops_at_root_when_no_handoff_tool_is_called(
        self, ai_runtime: MagicMock
    ) -> None:
        result = await to_vercel_agents(_definition(_graph())).invoke("hello")
        assert result["response"] == "root answer"
        ai_runtime._created[0].run.assert_called_once()
        ai_runtime._created[1].run.assert_not_called()

    @pytest.mark.asyncio
    async def test_starts_at_root_and_applies_history_only_there(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime._follow_handoff = True
        history = [
            {"role": "user", "content": "past"},
            {"role": "assistant", "content": "reply"},
        ]
        await to_vercel_agents(_definition(_graph())).invoke("latest", {}, history)
        root_messages = ai_runtime._created[0].run.call_args.kwargs["messages"]
        leaf_messages = ai_runtime._created[1].run.call_args.kwargs.get("messages", [])
        assert "past" in str(root_messages)
        assert "latest" in str(root_messages)
        assert "past" not in str(leaf_messages)

    @pytest.mark.asyncio
    async def test_multimodal_history_is_mapped_for_root(
        self, ai_runtime: MagicMock
    ) -> None:
        history = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "YWJj",
                        },
                    }
                ],
            }
        ]
        await to_vercel_agents(_definition(_graph())).invoke("describe", {}, history)
        ai_runtime.file_part.assert_called_once()
        root_messages = ai_runtime._created[0].run.call_args.kwargs["messages"]
        assert "b'abc'" in str(root_messages)

    @pytest.mark.asyncio
    async def test_returns_final_leaf_text_and_accumulated_usage(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime._follow_handoff = True
        result = await to_vercel_agents(_definition(_graph())).invoke("hello")
        assert result["response"] == "leaf answer"
        assert result["usage"] == {"input": 14, "output": 5, "total": 19}

    @pytest.mark.asyncio
    async def test_handoff_path_has_no_duplicate_entries(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime._follow_handoff = True
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        with patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer):
            await to_vercel_agents(_definition(_graph())).invoke("hello")
        path_values = [
            call.args[1]
            for call in span.set_attribute.call_args_list
            if call.args[0] == "launchdarkly.graph.path"
        ]
        assert path_values
        path = path_values[-1].split("->")
        assert path == ["root", "leaf"]
        assert len(path) == len(set(path))
        attributes = {
            call.args[0]: call.args[1] for call in span.set_attribute.call_args_list
        }
        assert attributes["gen_ai.usage.input_tokens"] == 14
        assert attributes["gen_ai.usage.output_tokens"] == 5
        assert attributes["gen_ai.usage.total_tokens"] == 19


class TestTelemetryAndCleanup:
    @pytest.mark.asyncio
    async def test_context_emits_graph_success_handoff_duration_and_tokens(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime._follow_handoff = True
        client = MagicMock()
        context = {"kind": "user", "key": "u"}
        with patch.object(native_graph_mod, "get_client", return_value=client):
            await to_vercel_agents(_definition(_graph()), {"context": context}).invoke(
                "hello"
            )
        event_names = [call.args[0] for call in client.track.call_args_list]
        assert "$ld:ai:graph:invocation_success" in event_names
        assert "$ld:ai:graph:handoff_success" in event_names
        assert "$ld:ai:graph:duration:total" in event_names
        assert "$ld:ai:graph:total_tokens" in event_names
        assert "$ld:ai:graph:path" not in event_names
        node_events = [
            call
            for call in client.track.call_args_list
            if call.args[0] == "$ld:ai:graph:node"
        ]
        assert [
            (call.args[2]["nodeKey"], call.args[2]["index"], call.args[3])
            for call in node_events
        ] == [("root", 0, 1), ("leaf", 1, 1)]
        assert node_events[0].args[2]["runId"] == node_events[1].args[2]["runId"]
        assert node_events[0].args[2]["graphKey"] == "vercel-graph"
        graph_level = [
            call.args[2]["configKey"]
            for call in client.track.call_args_list
            if call.args[0]
            in (
                "$ld:ai:graph:invocation_success",
                "$ld:ai:graph:duration:total",
                "$ld:ai:graph:total_tokens",
            )
        ]
        assert graph_level == ["vercel-graph"] * 3

    @pytest.mark.asyncio
    async def test_each_node_is_tracked_under_its_own_run_id(
        self, ai_runtime: MagicMock
    ) -> None:
        """Root and leaf each get their own run id; graph events keep the graph's.
        Invoking the same runner twice uses four node run ids and two graph run ids."""
        ai_runtime._follow_handoff = True
        client = MagicMock()
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        calls_per_run: list[int] = []
        with (
            patch.object(native_graph_mod, "get_client", return_value=client),
            patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer),
        ):
            # A task, unlike a bare coroutine, can be awaited on each call.
            runner = to_vercel_agents(
                asyncio.ensure_future(_definition(_graph())),
                {"context": {"kind": "user", "key": "u"}},
            )
            for _ in range(2):
                # The fixture's first agent of each run is the one that hands off.
                ai_runtime._created.clear()
                await runner.invoke("hello")
                calls_per_run.append(client.track.call_count)

        graph_run_ids = [
            c.args[1]
            for c in span.set_attribute.call_args_list
            if c.args[0] == "launchdarkly.run.id"
        ]
        track_calls = [(c.args[0], c.args[2]) for c in client.track.call_args_list]
        bounds = [0, *calls_per_run]
        runs = [track_calls[a:b] for a, b in itertools.pairwise(bounds)]
        for run_calls in runs:
            assert "$ld:ai:graph:handoff_success" in [e for e, _ in run_calls]
        _assert_two_runs_use_their_own_run_ids(
            list(zip(runs, graph_run_ids, strict=True)),
            "vercel-graph",
            {"root", "leaf"},
        )

    @pytest.mark.asyncio
    async def test_no_context_emits_no_launchdarkly_tracking(
        self, ai_runtime: MagicMock
    ) -> None:
        client = MagicMock()
        with patch.object(native_graph_mod, "get_client", return_value=client):
            await to_vercel_agents(_definition(_graph())).invoke("hello")
        client.track.assert_not_called()

    @pytest.mark.asyncio
    async def test_graph_span_ends_on_success(self, ai_runtime: MagicMock) -> None:
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        with patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer):
            await to_vercel_agents(_definition(_graph())).invoke("hello")
        tracer.start_span.assert_called_once_with("launchdarkly.graph")
        span.set_attribute.assert_any_call("launchdarkly.config.key", "vercel-graph")
        attrs = [call.args[0] for call in span.set_attribute.call_args_list]
        assert "launchdarkly.run.id" in attrs
        span.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_setup_error_is_recorded_and_tracked(
        self, ai_runtime: MagicMock
    ) -> None:
        client = MagicMock()
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        ai_runtime.Agent.side_effect = RuntimeError("agent build failed")
        with (
            patch.object(native_graph_mod, "get_client", return_value=client),
            patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer),
            pytest.raises(RuntimeError, match="agent build failed"),
        ):
            await to_vercel_agents(
                _definition(_graph()), {"context": {"kind": "user", "key": "u"}}
            ).invoke("hello")
        tracked = [call.args[0] for call in client.track.call_args_list]
        # No node had started, so only the graph fails.
        assert tracked == [
            "$ld:ai:graph:duration:total",
            "$ld:ai:graph:invocation_failure",
        ]
        span.record_exception.assert_called_once()
        span.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_graph_span_ends_and_failure_is_tracked_on_error(
        self, ai_runtime: MagicMock
    ) -> None:
        class BrokenContext:
            async def __aenter__(self) -> Any:
                raise RuntimeError("provider failed")

            async def __aexit__(self, *args: Any) -> None:
                return None

        client = MagicMock()
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        ai_runtime.Agent.side_effect = None
        broken_agent = MagicMock()
        broken_agent.run.return_value = BrokenContext()
        ai_runtime.Agent.return_value = broken_agent
        with (
            patch.object(native_graph_mod, "get_client", return_value=client),
            patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer),
            pytest.raises(RuntimeError, match="provider failed"),
        ):
            await to_vercel_agents(
                _definition(_graph()), {"context": {"kind": "user", "key": "u"}}
            ).invoke("hello")
        tracked = [call.args[0] for call in client.track.call_args_list]
        assert "$ld:ai:graph:invocation_failure" in tracked
        node_events = [
            call
            for call in client.track.call_args_list
            if call.args[0] == "$ld:ai:graph:node"
        ]
        assert len(node_events) == 1
        assert node_events[0].args[2]["nodeKey"] == "root"
        assert node_events[0].args[2]["index"] == 0
        assert node_events[0].args[3] == 1
        span.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_graph_span_ends_on_cancellation(self, ai_runtime: MagicMock) -> None:
        class CancelledContext:
            async def __aenter__(self) -> Any:
                raise asyncio.CancelledError

            async def __aexit__(self, *args: Any) -> None:
                return None

        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        ai_runtime.Agent.side_effect = None
        cancelled_agent = MagicMock()
        cancelled_agent.run.return_value = CancelledContext()
        ai_runtime.Agent.return_value = cancelled_agent
        with (
            patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer),
            pytest.raises(asyncio.CancelledError),
        ):
            await to_vercel_agents(_definition(_graph())).invoke("hello")
        span.end.assert_called_once()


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
    ai_runtime: MagicMock, weather_skill_store: None
) -> None:
    """TESTING.md §3.21a: the root attaches the weather skill and gets ``get-weather`` beside its
    own tool and its handoff tool; the leaf does not attach it and does not get it."""
    definition = _graph(include_node_tool=True)
    assert definition.root is not None
    leaf = definition.get_node("leaf")
    assert leaf is not None
    definition.root.config["skills"] = [{"key": "weather", "version": 1}]
    leaf.config["tools"] = {
        "leaf-tool": {"description": "d", "parameters": {"type": "object"}}
    }
    await to_vercel_agents(
        _definition(definition),
        {
            "tool_handlers": {
                "get-weather": MagicMock(return_value="sunny"),
                "lookup": MagicMock(return_value="found"),
                "leaf-tool": MagicMock(return_value="leafed"),
            }
        },
    ).invoke("hello")

    assert ai_runtime.Agent.call_count == 2
    root_tools = ai_runtime.Agent.call_args_list[0].kwargs["tools"]
    leaf_tools = ai_runtime.Agent.call_args_list[1].kwargs["tools"]
    # The root keeps its own tool, gains the skill's, and keeps its handoff to the leaf.
    assert [tool.name for tool in root_tools] == [
        "lookup",
        "get-weather",
        "transfer_to_leaf",
    ]
    # The leaf does not attach the skill, so it is offered only its own tool.
    assert [tool.name for tool in leaf_tools] == ["leaf-tool"]


class FailingStream(RunStream):
    """A node run that completed one message, then raised *error*."""

    def __init__(
        self, error: BaseException, *, input_tokens: int, output_tokens: int
    ) -> None:
        super().__init__("", input_tokens=input_tokens, output_tokens=output_tokens)
        self.error = error

    async def __anext__(self) -> Any:
        raise self.error


class TestFailedAndCancelledNodes:
    """A failed or cancelled native graph run ends the node entry still open with
    ``$ld:ai:generation:error`` under that entry's run id, plus the tokens it had
    spent, and fails the graph span and graph events, the same as ``config()``."""

    @staticmethod
    def _fail_leaf(ai_runtime: MagicMock, stream: Any) -> None:
        """Root hands off to the leaf, and the leaf's run is *stream*."""
        ai_runtime._follow_handoff = True
        build = ai_runtime.Agent.side_effect

        def _agent(**kwargs: Any) -> Any:
            agent = build(**kwargs)
            if len(ai_runtime._created) == 2:
                agent.run.return_value = stream
            return agent

        ai_runtime.Agent.side_effect = _agent

    @staticmethod
    async def _invoke(*, expect: type[BaseException]) -> tuple[MagicMock, MagicMock]:
        client = MagicMock()
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        with (
            patch.object(native_graph_mod, "get_client", return_value=client),
            patch.object(native_graph_mod, "to_ld_context", lambda _c, ctx: ctx),
            patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer),
            pytest.raises(expect),
        ):
            await to_vercel_agents(
                _definition(_graph()), {"context": {"kind": "user", "key": "u"}}
            ).invoke("hello")
        span.end.assert_called_once()
        return client, span

    @staticmethod
    def _node(client: MagicMock, key: str) -> list[tuple[str, Any]]:
        return [
            (c.args[0], c.args[3])
            for c in client.track.call_args_list
            if not c.args[0].startswith("$ld:ai:graph:")
            and c.args[2]["configKey"] == key
        ]

    @staticmethod
    def _graph_events(client: MagicMock) -> list[str]:
        return [
            c.args[0]
            for c in client.track.call_args_list
            if c.args[0].startswith("$ld:ai:graph:")
        ]

    @staticmethod
    def _attrs(span: MagicMock) -> dict[str, Any]:
        return {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list}

    @pytest.mark.asyncio
    async def test_a_later_node_failure_fails_only_that_node(
        self, ai_runtime: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        class RateLimitError(Exception):
            status_code = 429

        self._fail_leaf(
            ai_runtime,
            FailingStream(RateLimitError("slow down"), input_tokens=7, output_tokens=3),
        )
        client, span = await self._invoke(expect=RateLimitError)
        assert self._node(client, "root") == [("$ld:ai:generation:success", 1)]
        assert self._node(client, "leaf") == [
            ("$ld:ai:generation:error", 1),
            ("$ld:ai:tokens:total", 10),
            ("$ld:ai:tokens:input", 7),
            ("$ld:ai:tokens:output", 3),
        ]
        leaf_ids = {
            c.args[2]["runId"]
            for c in client.track.call_args_list
            if c.args[2]["configKey"] == "leaf"
            and not c.args[0].startswith("$ld:ai:graph:")
        }
        assert len(leaf_ids) == 1
        assert self._graph_events(client)[-2:] == [
            "$ld:ai:graph:duration:total",
            "$ld:ai:graph:invocation_failure",
        ]
        attrs = self._attrs(span)
        assert attrs["error.type"] == "RateLimitError"
        assert attrs["http.response.status_code"] == 429
        assert span.set_status.call_args.args[0] is StatusCode.ERROR
        span.record_exception.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_failure_before_any_usage_sends_no_tokens(
        self, ai_runtime: MagicMock
    ) -> None:
        self._fail_leaf(
            ai_runtime,
            FailingStream(RuntimeError("no turn"), input_tokens=0, output_tokens=0),
        )
        client, span = await self._invoke(expect=RuntimeError)
        assert self._node(client, "leaf") == [("$ld:ai:generation:error", 1)]
        assert self._attrs(span)["error.type"] == "RuntimeError"

    @pytest.mark.asyncio
    async def test_a_cancelled_run_is_a_failure_and_still_raises(
        self, ai_runtime: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        self._fail_leaf(
            ai_runtime,
            FailingStream(asyncio.CancelledError(), input_tokens=2, output_tokens=2),
        )
        client, span = await self._invoke(expect=asyncio.CancelledError)
        assert self._node(client, "leaf") == [
            ("$ld:ai:generation:error", 1),
            ("$ld:ai:tokens:total", 4),
            ("$ld:ai:tokens:input", 2),
            ("$ld:ai:tokens:output", 2),
        ]
        graph = self._graph_events(client)
        assert graph.count("$ld:ai:graph:invocation_failure") == 1
        assert graph.count("$ld:ai:graph:duration:total") == 1
        assert "$ld:ai:graph:invocation_success" not in graph
        attrs = self._attrs(span)
        assert attrs["error.type"] == "cancelled"
        assert attrs["launchdarkly.run.cancelled"] is True
        assert span.set_status.call_args.args[0] is StatusCode.ERROR
        span.record_exception.assert_not_called()
