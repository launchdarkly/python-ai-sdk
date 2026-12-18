"""Graph contracts for the LiteLLM Agents SDK adapter."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import launchdarkly_ai_litellm_agents.graph as graph_mod
import launchdarkly_ai_litellm_agents.handler as handler_mod
import launchdarkly_ai_litellm_agents.native_graph as native_graph_mod
from launchdarkly_ai_litellm_agents import litellm_graph, to_litellm_agents
from launchdarkly_ai_server import (
    GraphDefinition,
    GraphEdge,
    GraphNode,
    InMemorySkillStore,
    set_skill_store,
)
from tests.forwarding_spec import (
    LITELLM_AGENTS,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import NEVER_FORWARDED_BAG, find_leaks


class _FakeRunHooks:
    async def on_agent_end(self, *args: Any) -> None:
        return None

    async def on_handoff(self, *args: Any) -> None:
        return None

    async def on_agent_start(self, *args: Any) -> None:
        return None


def _definition(
    *, enabled: bool = True, root_parameters: dict[str, Any] | None = None
) -> GraphDefinition:
    edge = GraphEdge(
        key="root-child",
        source_key="root",
        target_key="child",
        handoff={"description": "delegate"},
    )
    child = GraphNode(
        key="child",
        config={
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini/gemini-2.5-pro"},
            "instructions": "child",
        },
        meta={},
        edges=[],
        is_terminal=True,
    )
    root = GraphNode(
        key="root",
        config={
            "provider": {"name": "Anthropic"},
            "model": {
                "name": "anthropic/claude-sonnet-4",
                **(
                    {"parameters": root_parameters}
                    if root_parameters is not None
                    else {}
                ),
            },
            "instructions": "root",
        },
        meta={},
        edges=[edge],
        is_terminal=False,
    )
    nodes = {"root": root, "child": child}

    async def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def traverse(*args: Any, **kwargs: Any) -> None:
        return None

    return GraphDefinition(
        key="litellm-graph",
        enabled=enabled,
        root=root if enabled else None,
        get_node=lambda key: nodes.get(key),
        get_child_nodes=lambda key: [child] if key == "root" else [],
        get_parent_nodes=lambda key: [root] if key == "child" else [],
        terminal_nodes=lambda: [child],
        is_terminal=lambda key: key == "child",
        edges_from=lambda key: [edge] if key == "root" else [],
        run_node=unavailable,
        route=unavailable,
        traverse=traverse,
        reverse_traverse=traverse,
    )


async def _definition_awaitable(*, enabled: bool = True) -> GraphDefinition:
    return _definition(enabled=enabled)


async def _definition_awaitable_from(
    definition: GraphDefinition,
) -> GraphDefinition:
    return definition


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


class TestGraphConvenience:
    def test_binds_wildcard_litellm_agent_handler(self) -> None:
        graph = MagicMock(return_value=object())
        with patch.object(graph_mod, "_graph", graph):
            result = litellm_graph(
                "graph-key",
                context={"kind": "user", "key": "u"},
                model_factory=MagicMock(),
            )
        assert result is graph.return_value
        assert graph.call_args.args == ("graph-key",)
        assert graph.call_args.kwargs["context"] == {"kind": "user", "key": "u"}
        handlers = graph.call_args.kwargs["handlers"]
        assert len(handlers) == 1
        assert handlers[0].provides_for == ("*", "agent")
        assert "model_factory" not in graph.call_args.kwargs

    def test_forwards_proxy_connection_options_to_the_handler(self) -> None:
        create = MagicMock(return_value=MagicMock(provides_for=("*", "agent")))
        with (
            patch.object(graph_mod, "_graph", MagicMock()) as graph,
            patch.object(graph_mod, "_create_litellm_agents_handler", create),
        ):
            litellm_graph("graph-key", base_url="http://proxy:4000", api_key="sk-proxy")
        assert create.call_args.kwargs["base_url"] == "http://proxy:4000"
        assert create.call_args.kwargs["api_key"] == "sk-proxy"
        assert "base_url" not in graph.call_args.kwargs
        assert "api_key" not in graph.call_args.kwargs


class TestNativeGraphAdapter:
    async def test_creates_every_node_with_its_authoritative_litellm_model(
        self,
    ) -> None:
        models: dict[str, object] = {}

        def model_factory(name: str, parameters: dict[str, Any]) -> object:
            models[name] = object()
            return models[name]

        created: list[dict[str, Any]] = []
        agent = MagicMock(
            side_effect=lambda **kwargs: (
                created.append(kwargs),
                SimpleNamespace(name=kwargs["name"], **kwargs),
            )[1]
        )
        runner = SimpleNamespace(
            run=AsyncMock(
                return_value=SimpleNamespace(
                    final_output="done",
                    context_wrapper=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=9, output_tokens=3)
                    ),
                )
            )
        )
        agents = SimpleNamespace(
            Agent=agent,
            Runner=runner,
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with patch(
            "importlib.import_module",
            side_effect=lambda name: agents if name == "agents" else real_import(name),
        ):
            result = await to_litellm_agents(
                _definition_awaitable(), opts={"model_factory": model_factory}
            ).invoke("hello")
        assert set(models) == {
            "anthropic/claude-sonnet-4",
            "gemini/gemini-2.5-pro",
        }
        assert {entry["model"] for entry in created} == set(models.values())
        assert agents.handoff.call_count == 1
        assert runner.run.call_args.args[0].name == "root"
        assert result == {
            "response": "done",
            "usage": {"input": 9, "output": 3, "total": 12},
        }

    async def test_forwards_multimodal_history_to_the_root_run(self) -> None:
        runner = SimpleNamespace(
            run=AsyncMock(
                return_value=SimpleNamespace(
                    final_output="done",
                    context_wrapper=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                    ),
                )
            )
        )
        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=runner,
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        history = [
            {"role": "system", "content": "ignore this"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "image-data",
                        },
                    }
                ],
            },
        ]
        real_import = __import__
        with patch(
            "importlib.import_module",
            side_effect=lambda name: agents if name == "agents" else real_import(name),
        ):
            await to_litellm_agents(
                _definition_awaitable(),
                opts={"model_factory": lambda *_: object()},
            ).invoke("", {}, history)

        assert runner.run.call_args.args[1] == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,image-data",
                    }
                ],
            }
        ]

    async def test_binds_registered_tools_to_their_graph_nodes(self) -> None:
        definition = _definition()
        assert definition.root is not None
        definition.root.config["tools"] = {
            "search": {
                "description": "Search",
                "parameters": {"type": "object", "properties": {}},
            }
        }
        created: list[dict[str, Any]] = []
        function_tool = MagicMock(
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs)
        )
        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: (
                    created.append(kwargs),
                    SimpleNamespace(name=kwargs["name"], **kwargs),
                )[1]
            ),
            Runner=SimpleNamespace(
                run=AsyncMock(
                    return_value=SimpleNamespace(
                        final_output="done",
                        context_wrapper=SimpleNamespace(
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                        ),
                    )
                )
            ),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=function_tool,
            RunHooks=_FakeRunHooks,
        )
        search = AsyncMock(return_value="found")
        real_import = __import__
        with patch(
            "importlib.import_module",
            side_effect=lambda name: agents if name == "agents" else real_import(name),
        ):
            await to_litellm_agents(
                _definition_awaitable_from(definition),
                opts={
                    "model_factory": lambda *_: object(),
                    "tool_handlers": {"search": search},
                },
            ).invoke("query")

        root = next(entry for entry in created if entry["name"] == "root")
        assert len(root["tools"]) == 1
        assert root["tools"][0].name == "search"
        assert (
            await root["tools"][0].on_invoke_tool(None, '{"query":"docs"}') == "found"
        )
        search.assert_awaited_once_with({"query": "docs"})

    async def test_default_factory_uses_litellm_model_for_each_node(self) -> None:
        created_models: list[Any] = []
        litellm_model = MagicMock(
            side_effect=lambda **kwargs: (
                created_models.append(kwargs),
                object(),
            )[1]
        )
        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(
                run=AsyncMock(
                    return_value=SimpleNamespace(
                        final_output="done",
                        context_wrapper=SimpleNamespace(
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                        ),
                    )
                )
            ),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.object(handler_mod, "LitellmModel", litellm_model),
        ):
            await to_litellm_agents(_definition_awaitable()).invoke("hello")
        assert {call["model"] for call in created_models} == {
            "anthropic/claude-sonnet-4",
            "gemini/gemini-2.5-pro",
        }

    async def test_default_factory_applies_the_bedrock_region_to_a_node(
        self,
    ) -> None:
        definition = _definition()
        child = definition.get_node("child")
        assert child is not None
        child.config["provider"] = {"name": "Bedrock"}
        child.config["model"] = {
            "name": "bedrock/anthropic.claude-opus-5-5",
            "region": "us",
        }
        created_models: list[Any] = []
        litellm_model = MagicMock(
            side_effect=lambda **kwargs: (
                created_models.append(kwargs),
                object(),
            )[1]
        )
        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(
                run=AsyncMock(
                    return_value=SimpleNamespace(
                        final_output="done",
                        context_wrapper=SimpleNamespace(
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                        ),
                    )
                )
            ),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.object(handler_mod, "LitellmModel", litellm_model),
        ):
            await to_litellm_agents(_definition_awaitable_from(definition)).invoke(
                "hello"
            )
        assert {call["model"] for call in created_models} == {
            "anthropic/claude-sonnet-4",
            "bedrock/us.anthropic.claude-opus-5-5",
        }

    async def test_adapter_has_no_default_openai_fallback(self) -> None:
        fallback = MagicMock(side_effect=AssertionError("OpenAI fallback"))
        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(
                run=AsyncMock(
                    return_value=SimpleNamespace(
                        final_output="done",
                        context_wrapper=SimpleNamespace(
                            usage=SimpleNamespace(input_tokens=0, output_tokens=0)
                        ),
                    )
                )
            ),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.dict(
                "sys.modules",
                {
                    "openai": SimpleNamespace(AsyncOpenAI=fallback),
                    "agents.models.openai_provider": SimpleNamespace(
                        OpenAIProvider=fallback
                    ),
                },
            ),
        ):
            await to_litellm_agents(
                _definition_awaitable(),
                opts={"model_factory": lambda *_: object()},
            ).invoke("hello")
        fallback.assert_not_called()

    async def test_success_path_emits_invocation_success_and_tokens(self) -> None:
        track_calls: list[tuple[str, dict[str, Any]]] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append((evt, data))
        )

        async def run(
            agent: Any, _prompt: Any, hooks: Any = None, **_kwargs: Any
        ) -> Any:
            await hooks.on_agent_start(None, agent)
            return SimpleNamespace(
                final_output="done",
                context_wrapper=SimpleNamespace(
                    usage=SimpleNamespace(
                        input_tokens=4, output_tokens=2, total_tokens=6
                    )
                ),
            )

        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(run=run),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.object(native_graph_mod, "get_client", return_value=mock_ld_client),
        ):
            await to_litellm_agents(
                _definition_awaitable(),
                opts={
                    "model_factory": lambda *_: object(),
                    "context": {"kind": "user", "key": "test"},
                },
            ).invoke("hello")
        events = [name for name, _data in track_calls]
        assert "$ld:ai:graph:invocation_success" in events
        assert "$ld:ai:graph:total_tokens" in events
        assert "$ld:ai:graph:path" not in events
        nodes = [data for name, data in track_calls if name == "$ld:ai:graph:node"]
        assert [data["nodeKey"] for data in nodes] == ["root"]
        assert nodes[0]["index"] == 0

    async def test_error_path_emits_invocation_failure_and_rethrows(self) -> None:
        track_calls: list[str] = []
        mock_ld_client = MagicMock()
        mock_ld_client.track = MagicMock(
            side_effect=lambda evt, ctx, data, val: track_calls.append(evt)
        )
        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(
                run=AsyncMock(side_effect=RuntimeError("provider error"))
            ),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.object(native_graph_mod, "get_client", return_value=mock_ld_client),
        ):
            with pytest.raises(RuntimeError, match="provider error"):
                await to_litellm_agents(
                    _definition_awaitable(),
                    opts={
                        "model_factory": lambda *_: object(),
                        "context": {"kind": "user", "key": "test"},
                    },
                ).invoke("hello")
        assert "$ld:ai:graph:invocation_failure" in track_calls

    async def test_cancellation_closes_graph_span(self) -> None:
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(run=AsyncMock(side_effect=asyncio.CancelledError())),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.object(native_graph_mod, "_HAS_OTEL", True),
            patch.object(native_graph_mod.trace, "get_tracer", return_value=tracer),
        ):
            with pytest.raises(asyncio.CancelledError):
                await to_litellm_agents(
                    _definition_awaitable(),
                    opts={"model_factory": lambda *_: object()},
                ).invoke("hello")
        from opentelemetry.trace import StatusCode as SpanStatusCode

        span.end.assert_called_once_with()
        span.set_attribute.assert_any_call("launchdarkly.run.cancelled", True)
        span.set_attribute.assert_any_call("error.type", "cancelled")
        assert span.set_status.call_args.args[0] is SpanStatusCode.ERROR
        span.record_exception.assert_not_called()
        span.set_attribute.assert_any_call("launchdarkly.config.key", "litellm-graph")
        attrs = [c.args[0] for c in span.set_attribute.call_args_list]
        assert "launchdarkly.run.id" in attrs

    async def test_disabled_graph_fails_before_runner_or_model_creation(self) -> None:
        model_factory = MagicMock()
        with pytest.raises(ValueError, match="disabled"):
            await to_litellm_agents(
                _definition_awaitable(enabled=False),
                opts={"model_factory": model_factory},
            ).invoke("hello")
        model_factory.assert_not_called()


class TestNativeGraphTelemetry:
    def _agents(self, run: Any) -> Any:
        return SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(run=run),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )

    async def _invoke(self, agents: Any, *, invocations: int = 1, **opts: Any) -> Any:
        """Invokes one runner ``invocations`` times. The returned client's
        ``calls_per_run`` holds the track call count after each invocation."""
        real_import = __import__
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.object(native_graph_mod, "get_client") as get_client,
            patch.object(native_graph_mod, "to_ld_context", lambda _c, ctx: ctx),
        ):
            get_client.return_value.calls_per_run = []
            # A task, unlike a bare coroutine, can be awaited on each call.
            runner = to_litellm_agents(
                asyncio.ensure_future(_definition_awaitable()),
                opts={
                    "model_factory": lambda *_: object(),
                    "context": {"key": "u"},
                    **opts,
                },
            )
            try:
                for _ in range(invocations):
                    await runner.invoke("hello")
                    get_client.return_value.calls_per_run.append(
                        get_client.return_value.track.call_count
                    )
            except Exception as exc:
                get_client.return_value.raised = exc
            return get_client.return_value

    @staticmethod
    def _events(client: Any) -> list[tuple[str, str]]:
        return [
            (c.args[0], c.args[2]["configKey"]) for c in client.track.call_args_list
        ]

    async def test_handoff_target_enters_the_path_and_totals_use_the_graph_key(
        self,
    ) -> None:
        async def run(agent: Any, _input: Any, *, hooks: Any, run_config: Any) -> Any:
            child = SimpleNamespace(name="child")
            await hooks.on_agent_start(None, agent)
            await hooks.on_handoff(None, agent, child)
            await hooks.on_agent_start(None, child)
            await hooks.on_agent_end(None, child, "done")
            return SimpleNamespace(
                final_output="done",
                context_wrapper=SimpleNamespace(
                    usage=SimpleNamespace(
                        input_tokens=2, output_tokens=1, total_tokens=3
                    )
                ),
            )

        client = await self._invoke(self._agents(run))
        assert self._events(client) == [
            ("$ld:ai:graph:node", "root"),
            ("$ld:ai:generation:success", "root"),
            ("$ld:ai:graph:node", "child"),
            ("$ld:ai:graph:handoff_success", "root"),
            ("$ld:ai:generation:success", "child"),
            ("$ld:ai:graph:duration:total", "litellm-graph"),
            ("$ld:ai:graph:total_tokens", "litellm-graph"),
            ("$ld:ai:graph:invocation_success", "litellm-graph"),
        ]
        nodes = [
            c for c in client.track.call_args_list if c.args[0] == "$ld:ai:graph:node"
        ]
        assert [c.args[2]["index"] for c in nodes] == [0, 1]

    @staticmethod
    def _result() -> Any:
        return SimpleNamespace(
            final_output="done",
            context_wrapper=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=2, output_tokens=1, total_tokens=3)
            ),
        )

    async def _run_with_hooks(
        self, fire_hooks: Any, *, invocations: int = 1
    ) -> tuple[list[list[tuple[str, Any]]], list[Any]]:
        """Runs the root -> child graph with a run that fires ``fire_hooks(hooks,
        root, child)``. Returns each invocation's tracked events and graph run id."""

        async def run(agent: Any, _input: Any, *, hooks: Any, run_config: Any) -> Any:
            await fire_hooks(hooks, agent, SimpleNamespace(name="child"))
            return self._result()

        span = MagicMock()
        fake_trace = MagicMock()
        fake_trace.get_tracer.return_value.start_span.return_value = span
        with (
            patch.object(native_graph_mod, "trace", fake_trace),
            patch.object(native_graph_mod, "_HAS_OTEL", True),
        ):
            client = await self._invoke(self._agents(run), invocations=invocations)

        assert not isinstance(getattr(client, "raised", None), Exception)
        graph_run_ids = [
            c.args[1]
            for c in span.set_attribute.call_args_list
            if c.args[0] == "launchdarkly.run.id"
        ]
        track_calls = [(c.args[0], c.args[2]) for c in client.track.call_args_list]
        bounds = [0, *client.calls_per_run]
        return [track_calls[a:b] for a, b in itertools.pairwise(bounds)], graph_run_ids

    async def test_each_node_is_tracked_under_its_own_run_id(self) -> None:
        """Root and child each get their own run id; graph events keep the graph's.
        Invoking the same runner twice uses four node run ids and two graph run ids."""

        async def fire(hooks: Any, root: Any, child: Any) -> None:
            await hooks.on_agent_start(None, root)
            await hooks.on_handoff(None, root, child)
            await hooks.on_agent_start(None, child)
            await hooks.on_agent_end(None, child, "done")

        runs, graph_run_ids = await self._run_with_hooks(fire, invocations=2)

        assert "$ld:ai:graph:handoff_success" in [e for e, _ in runs[0]]
        _assert_two_runs_use_their_own_run_ids(
            list(zip(runs, graph_run_ids, strict=True)),
            "litellm-graph",
            {"root", "child"},
        )

    async def test_handoff_target_without_a_start_hook_gets_its_own_run_id(
        self,
    ) -> None:
        """The handoff ends the root's entry and mints the target's run id, so each
        is tracked under its own run even when the Agents SDK fires no start hook."""

        async def fire(hooks: Any, root: Any, child: Any) -> None:
            await hooks.on_handoff(None, root, child)
            await hooks.on_agent_end(None, child, "done")

        (track_calls,), (graph_run_id,) = await self._run_with_hooks(fire)

        generations = [d for e, d in track_calls if e == "$ld:ai:generation:success"]
        assert [d["configKey"] for d in generations] == ["root", "child"]
        run_ids = {d["runId"] for d in generations}
        assert len(run_ids) == 2
        assert graph_run_id not in run_ids

    @staticmethod
    def _assert_three_entries_three_run_ids(
        track_calls: list[tuple[str, Any]], graph_run_id: Any
    ) -> None:
        generations = [d for e, d in track_calls if e == "$ld:ai:generation:success"]
        assert [d["configKey"] for d in generations] == ["root", "child", "root"]
        run_ids = {d["runId"] for d in generations}
        assert len(run_ids) == 3
        assert graph_run_id not in run_ids

    async def test_a_node_entered_twice_gets_a_run_id_per_entry(self) -> None:
        """root -> child -> root: each entry ends and the next one mints a new id, so
        the three entries carry three run ids."""

        async def fire(hooks: Any, root: Any, child: Any) -> None:
            await hooks.on_agent_start(None, root)
            await hooks.on_handoff(None, root, child)
            await hooks.on_agent_start(None, child)
            await hooks.on_handoff(None, child, root)
            await hooks.on_agent_start(None, root)
            await hooks.on_agent_end(None, root, "done")

        (track_calls,), (graph_run_id,) = await self._run_with_hooks(fire)
        self._assert_three_entries_three_run_ids(track_calls, graph_run_id)

    async def test_a_reentry_without_a_second_start_hook_gets_a_new_run_id(
        self,
    ) -> None:
        """The handoff back to root mints the re-entry's id, so it is fresh even when
        no second start hook fires for root."""

        async def fire(hooks: Any, root: Any, child: Any) -> None:
            await hooks.on_agent_start(None, root)
            await hooks.on_handoff(None, root, child)
            await hooks.on_agent_start(None, child)
            await hooks.on_handoff(None, child, root)
            await hooks.on_agent_end(None, root, "done")

        (track_calls,), (graph_run_id,) = await self._run_with_hooks(fire)
        self._assert_three_entries_three_run_ids(track_calls, graph_run_id)

    async def test_setup_error_is_tracked_as_an_invocation_failure(self) -> None:
        run = AsyncMock()

        def broken_factory(*_: Any) -> Any:
            raise RuntimeError("no proxy")

        client = await self._invoke(self._agents(run), model_factory=broken_factory)
        assert str(client.raised) == "no proxy"
        # The run never started, so no node entry was open.
        assert self._events(client) == [
            ("$ld:ai:graph:duration:total", "litellm-graph"),
            ("$ld:ai:graph:invocation_failure", "litellm-graph"),
        ]
        run.assert_not_awaited()


class TestNativeGraphFailedAndCancelledNodes:
    """A failed or cancelled native graph run ends each node entry still open with
    ``$ld:ai:generation:error`` under that entry's run id, plus the tokens it had
    spent, and fails the graph span and graph events, the same as ``config()``."""

    @staticmethod
    def _llm(input_tokens: int, output_tokens: int) -> Any:
        return SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=input_tokens, output_tokens=output_tokens
            )
        )

    async def _run(self, fire_hooks: Any) -> tuple[Any, Any, BaseException]:
        """Runs root -> child with a run that calls ``fire_hooks(hooks, root, child)``,
        which raises. Returns the LD client double, the graph span and the error."""

        async def run(agent: Any, _input: Any, *, hooks: Any, run_config: Any) -> Any:
            return await fire_hooks(hooks, agent, SimpleNamespace(name="child"))

        agents = SimpleNamespace(
            Agent=MagicMock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    name=kwargs["name"], **kwargs
                )
            ),
            Runner=SimpleNamespace(run=run),
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        span = MagicMock()
        fake_trace = MagicMock()
        fake_trace.get_tracer.return_value.start_span.return_value = span
        client = MagicMock()
        real_import = __import__
        raised: BaseException | None = None
        with (
            patch(
                "importlib.import_module",
                side_effect=lambda name: (
                    agents if name == "agents" else real_import(name)
                ),
            ),
            patch.object(native_graph_mod, "trace", fake_trace),
            patch.object(native_graph_mod, "_HAS_OTEL", True),
            patch.object(native_graph_mod, "get_client", return_value=client),
            patch.object(native_graph_mod, "to_ld_context", lambda _c, ctx: ctx),
        ):
            try:
                await to_litellm_agents(
                    _definition_awaitable(),
                    opts={
                        "model_factory": lambda *_: object(),
                        "context": {"key": "u"},
                    },
                ).invoke("hello")
            except BaseException as exc:
                raised = exc
        assert raised is not None
        span.end.assert_called_once_with()
        return client, span, raised

    @staticmethod
    def _node(client: Any, key: str) -> list[tuple[str, Any]]:
        return [
            (c.args[0], c.args[3])
            for c in client.track.call_args_list
            if not c.args[0].startswith("$ld:ai:graph:")
            and c.args[2]["configKey"] == key
        ]

    @staticmethod
    def _graph(client: Any) -> list[str]:
        return [
            c.args[0]
            for c in client.track.call_args_list
            if c.args[0].startswith("$ld:ai:graph:")
        ]

    @staticmethod
    def _attrs(span: Any) -> dict[str, Any]:
        return {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list}

    async def test_a_later_node_failure_fails_only_that_node(self) -> None:
        from opentelemetry.trace import StatusCode as SpanStatusCode

        class RateLimitError(Exception):
            status_code = 429

        async def fire(hooks: Any, root: Any, child: Any) -> Any:
            await hooks.on_agent_start(None, root)
            await hooks.on_llm_end(None, root, self._llm(4, 1))
            await hooks.on_handoff(None, root, child)
            await hooks.on_agent_start(None, child)
            await hooks.on_llm_end(None, child, self._llm(7, 3))
            raise RateLimitError("slow down")

        client, span, raised = await self._run(fire)
        assert isinstance(raised, RateLimitError)
        assert self._node(client, "root") == [("$ld:ai:generation:success", 1)]
        assert self._node(client, "child") == [
            ("$ld:ai:generation:error", 1),
            ("$ld:ai:tokens:total", 10),
            ("$ld:ai:tokens:input", 7),
            ("$ld:ai:tokens:output", 3),
        ]
        child_ids = {
            c.args[2]["runId"]
            for c in client.track.call_args_list
            if c.args[2]["configKey"] == "child"
            and not c.args[0].startswith("$ld:ai:graph:")
        }
        assert len(child_ids) == 1
        assert self._graph(client)[-2:] == [
            "$ld:ai:graph:duration:total",
            "$ld:ai:graph:invocation_failure",
        ]
        assert self._graph(client).count("$ld:ai:graph:invocation_failure") == 1
        attrs = self._attrs(span)
        assert attrs["error.type"] == "RateLimitError"
        assert attrs["http.response.status_code"] == 429
        assert span.set_status.call_args.args[0] is SpanStatusCode.ERROR
        span.record_exception.assert_called_once_with(raised)

    async def test_a_failure_before_any_usage_sends_no_tokens(self) -> None:
        async def fire(hooks: Any, root: Any, child: Any) -> Any:
            await hooks.on_agent_start(None, root)
            raise RuntimeError("first call failed")

        client, span, _ = await self._run(fire)
        assert self._node(client, "root") == [("$ld:ai:generation:error", 1)]
        assert self._attrs(span)["error.type"] == "RuntimeError"

    async def test_a_cancelled_run_is_a_failure_and_still_raises(self) -> None:
        from opentelemetry.trace import StatusCode as SpanStatusCode

        async def fire(hooks: Any, root: Any, child: Any) -> Any:
            await hooks.on_agent_start(None, root)
            await hooks.on_llm_end(None, root, self._llm(2, 2))
            raise asyncio.CancelledError()

        client, span, raised = await self._run(fire)
        assert isinstance(raised, asyncio.CancelledError)
        assert self._node(client, "root") == [
            ("$ld:ai:generation:error", 1),
            ("$ld:ai:tokens:total", 4),
            ("$ld:ai:tokens:input", 2),
            ("$ld:ai:tokens:output", 2),
        ]
        graph = self._graph(client)
        assert graph.count("$ld:ai:graph:invocation_failure") == 1
        assert graph.count("$ld:ai:graph:duration:total") == 1
        assert "$ld:ai:graph:invocation_success" not in graph
        attrs = self._attrs(span)
        assert attrs["error.type"] == "cancelled"
        assert attrs["launchdarkly.run.cancelled"] is True
        assert span.set_status.call_args.args[0] is SpanStatusCode.ERROR
        span.record_exception.assert_not_called()


class TestNativeGraphForwarding:
    """The native graph builds each node's ``ModelSettings`` with the handler's own list, and
    reads the root's ``max_turns`` for the run, so a probe of the root node finds exactly the
    LiteLLM Agents list."""

    @staticmethod
    async def _run(parameters: dict[str, Any]) -> tuple[Any, Any, Any]:
        factory_parameters: dict[str, dict[str, Any]] = {}
        created: dict[str, dict[str, Any]] = {}

        def model_factory(name: str, params: dict[str, Any]) -> object:
            factory_parameters[name] = params
            return object()

        def agent(**kwargs: Any) -> Any:
            created[kwargs["name"]] = kwargs
            return SimpleNamespace(**kwargs)

        runner = SimpleNamespace(
            run=AsyncMock(
                return_value=SimpleNamespace(
                    final_output="done",
                    context_wrapper=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                    ),
                )
            )
        )
        agents = SimpleNamespace(
            Agent=agent,
            Runner=runner,
            handoff=MagicMock(side_effect=lambda target: target),
            FunctionTool=MagicMock(),
            RunHooks=_FakeRunHooks,
        )
        real_import = __import__
        with patch(
            "importlib.import_module",
            side_effect=lambda name: agents if name == "agents" else real_import(name),
        ):
            await to_litellm_agents(
                _definition_awaitable_from(_definition(root_parameters=parameters)),
                opts={"model_factory": model_factory},
            ).invoke("hello")
        run_kwargs = dict(runner.run.call_args.kwargs)
        run_kwargs.pop("hooks", None)
        run_kwargs.pop("run_config", None)
        return (
            factory_parameters["anthropic/claude-sonnet-4"],
            created["root"]["model_settings"],
            run_kwargs,
        )

    async def test_forwards_exactly_the_litellm_agents_list(self) -> None:
        import dataclasses

        from agents import ModelSettings

        candidates = candidate_keys(
            (f.name for f in dataclasses.fields(ModelSettings)), LITELLM_AGENTS
        )
        forwarded = await probe_forwarded_keys(
            candidates, self._run, overrides={"tool_choice": "required"}
        )
        assert forwarded == LITELLM_AGENTS

    async def test_root_max_turns_applies_to_the_run(self) -> None:
        _, _, run_kwargs = await self._run({"max_turns": 6})
        assert run_kwargs["max_turns"] == 6

    async def test_forwards_no_never_forwarded_key(self) -> None:
        factory_parameters, settings, run_kwargs = await self._run(
            {**NEVER_FORWARDED_BAG, "temperature": 0.1}
        )
        assert factory_parameters == {"temperature": 0.1}
        assert settings.temperature == 0.1
        assert not find_leaks((settings, run_kwargs))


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
    definition = _definition()
    assert definition.root is not None
    child_node = definition.get_node("child")
    assert child_node is not None
    schema = {"description": "d", "parameters": {"type": "object", "properties": {}}}
    definition.root.config["tools"] = {"lookup": schema}
    definition.root.config["skills"] = [{"key": "weather", "version": 1}]
    child_node.config["tools"] = {"leaf-tool": schema}
    created: list[dict[str, Any]] = []
    agents = SimpleNamespace(
        Agent=MagicMock(
            side_effect=lambda **kwargs: (
                created.append(kwargs),
                SimpleNamespace(**kwargs),
            )[1]
        ),
        Runner=SimpleNamespace(
            run=AsyncMock(
                return_value=SimpleNamespace(
                    final_output="done",
                    context_wrapper=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                    ),
                )
            )
        ),
        handoff=MagicMock(side_effect=lambda target: target),
        FunctionTool=MagicMock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs)),
        RunHooks=_FakeRunHooks,
    )
    real_import = __import__
    with patch(
        "importlib.import_module",
        side_effect=lambda name: agents if name == "agents" else real_import(name),
    ):
        await to_litellm_agents(
            _definition_awaitable_from(definition),
            opts={
                "model_factory": lambda *_: object(),
                "tool_handlers": {
                    "get-weather": AsyncMock(return_value="sunny"),
                    "lookup": AsyncMock(return_value="found"),
                    "leaf-tool": AsyncMock(return_value="leafed"),
                },
            },
        ).invoke("query")

    by_name = {entry["name"]: entry for entry in created}
    assert sorted(by_name) == ["child", "root"]
    root, child = by_name["root"], by_name["child"]
    # The root keeps its own tool, gains the skill's, and keeps its handoff to the child.
    assert [t.name for t in root["tools"]] == ["lookup", "get-weather"]
    assert [h.name for h in root["handoffs"]] == ["child"]
    # The child does not attach the skill, so it is offered only its own tool.
    assert [t.name for t in child["tools"]] == ["leaf-tool"]


class TestNativeGraphRunIdsOnTheRealSdk:
    """The real ``agents`` package fires the hooks; only the model is fake. An agent
    that hands off gets ``on_handoff`` and no ``on_agent_end``, so the handoff must
    end its entry and track its generation."""

    @staticmethod
    async def _run(root_calls_tool: bool) -> tuple[list[tuple[str, Any]], Any]:
        from agents import ModelResponse, Usage
        from agents.models.interface import Model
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
            """root: optionally calls ``lookup``, then hands off to child. child
            answers."""

            def __init__(self, node: str) -> None:
                self.node = node

            async def get_response(self, *args: Any, **kwargs: Any) -> Any:
                items = kwargs["input"] if "input" in kwargs else args[1]
                items = items if isinstance(items, list) else []
                handoffs = kwargs["handoffs"] if "handoffs" in kwargs else args[5]
                looked_up = any(
                    isinstance(i, dict) and i.get("type") == "function_call_output"
                    for i in items
                )
                output: list[Any]
                if self.node == "root" and root_calls_tool and not looked_up:
                    output = [_call("lookup", "c1")]
                elif self.node == "root":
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

        definition = _definition()
        assert definition.root is not None
        if root_calls_tool:
            definition.root.config["tools"] = {
                "lookup": {
                    "description": "Look up",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            }

        span = MagicMock()
        fake_trace = MagicMock()
        fake_trace.get_tracer.return_value.start_span.return_value = span
        with (
            patch.object(native_graph_mod, "get_client") as get_client,
            patch.object(native_graph_mod, "to_ld_context", lambda _c, ctx: ctx),
            patch.object(native_graph_mod, "trace", fake_trace),
            patch.object(native_graph_mod, "_HAS_OTEL", True),
        ):
            result = await to_litellm_agents(
                _definition_awaitable_from(definition),
                opts={
                    "model_factory": lambda name, _params: _FakeModel(
                        "root" if name.startswith("anthropic/") else "child"
                    ),
                    "tool_handlers": {"lookup": lambda _args: "clue"},
                    "context": {"key": "u"},
                },
            ).invoke("hello")

        assert result["response"] == "done"
        client = get_client.return_value
        graph_run_ids = [
            c.args[1]
            for c in span.set_attribute.call_args_list
            if c.args[0] == "launchdarkly.run.id"
        ]
        return [(c.args[0], c.args[2]) for c in client.track.call_args_list], (
            graph_run_ids[0]
        )

    @pytest.mark.parametrize("root_calls_tool", [False, True])
    async def test_a_node_that_hands_off_is_tracked_under_its_own_run_id(
        self, root_calls_tool: bool
    ) -> None:
        track_calls, graph_run_id = await self._run(root_calls_tool)

        generations = [d for e, d in track_calls if e == "$ld:ai:generation:success"]
        assert [d["configKey"] for d in generations] == ["root", "child"]
        assert "$ld:ai:graph:handoff_success" in [e for e, _ in track_calls]
        _assert_each_node_has_its_own_run_id(
            track_calls, graph_run_id, "litellm-graph", {"root", "child"}
        )
