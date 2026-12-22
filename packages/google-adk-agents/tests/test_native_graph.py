"""Native ADK workflow adapter tests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest

import launchdarkly_ai_google_adk_agents.handler as handler_mod
import launchdarkly_ai_google_adk_agents.native_graph as native_mod
from launchdarkly_ai_google_adk_agents.native_graph import to_adk_agents


async def _resolved(graph: Any) -> Any:
    return graph


def _adapter(graph: Any, **opts: Any) -> Any:
    """``to_adk_agents`` as callers use it: an awaitable definition and an options dict."""
    return to_adk_agents(_resolved(graph), opts)


class _FakeTool:
    created: ClassVar[list[_FakeTool]] = []

    def __init__(self, func: Any, **kwargs: Any) -> None:
        self.func = func
        self.name = kwargs.get("name", "")
        self.description = kwargs.get("description")
        _FakeTool.created.append(self)


class _FakeRunner:
    created: ClassVar[list[_FakeRunner]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.plugins = kwargs.get("plugins", [])
        self.session_service = SimpleNamespace(
            create_session=AsyncMock(return_value=SimpleNamespace(id="sess")),
            append_event=AsyncMock(),
        )
        _FakeRunner.created.append(self)

    async def run_async(self, **kwargs: Any) -> Any:
        yield SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="leaf-answer")]),
            partial=False,
            usage_metadata=SimpleNamespace(
                prompt_token_count=2,
                candidates_token_count=3,
                total_token_count=5,
            ),
            is_final_response=lambda: True,
        )


def _node(
    key: str, *, terminal: bool, edges: list[Any] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        key=key,
        config={
            "model": {"name": "gemini-2.5-flash"},
            "provider": {"name": "Google"},
            "instructions": f"instructions-{key}",
        },
        meta={"variationKey": "v", "version": 1},
        edges=edges or [],
        is_terminal=terminal,
    )


def _graph(enabled: bool = True, root: Any = None) -> SimpleNamespace:
    leaf = _node("leaf", terminal=True)
    root_node = root or _node(
        "root",
        terminal=False,
        edges=[SimpleNamespace(target_key="leaf", key="root-leaf", source_key="root")],
    )
    nodes = {"root": root_node, "leaf": leaf}

    def get_node(key: str) -> Any:
        return nodes[key]

    return SimpleNamespace(
        enabled=enabled,
        key="graph-flag",
        root=root_node if enabled else None,
        get_node=get_node,
    )


@pytest.fixture(autouse=True)
def _mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeTool.created = []
    _FakeRunner.created = []
    monkeypatch.setattr(
        native_mod,
        "LlmAgent",
        MagicMock(side_effect=lambda **kw: SimpleNamespace(**kw)),
    )
    monkeypatch.setattr(native_mod, "FunctionTool", _FakeTool)
    monkeypatch.setattr(native_mod, "InMemoryRunner", _FakeRunner)
    monkeypatch.setattr(
        handler_mod, "Gemini", MagicMock(side_effect=lambda **kw: SimpleNamespace(**kw))
    )


class TestToAdkAgents:
    async def test_disabled_graph_throws(self) -> None:
        with pytest.raises(Exception, match="graph-flag"):
            await _adapter(_graph(enabled=False)).invoke("hi")

    async def test_missing_root_throws(self) -> None:
        graph = _graph()
        graph.root = None
        with pytest.raises(Exception, match="root"):
            await _adapter(graph).invoke("hi")

    async def test_two_node_graph_builds_two_agents_and_a_transfer_tool(self) -> None:
        result = await _adapter(_graph()).invoke("hi")
        assert native_mod.LlmAgent.call_count == 2
        instructions = [
            call.kwargs["instruction"] for call in native_mod.LlmAgent.call_args_list
        ]
        assert instructions == ["instructions-root", "instructions-leaf"] or set(
            instructions
        ) == {
            "instructions-root",
            "instructions-leaf",
        }
        names = [tool.name for tool in _FakeTool.created]
        assert names.count("transfer_to_leaf") == 1
        assert not any(
            name.startswith("transfer_to_") and name != "transfer_to_leaf"
            for name in names
        )
        assert result["response"] == "leaf-answer"
        assert result["usage"]["total"] == 5

    async def test_invoke_takes_input_text_by_keyword(self) -> None:
        result = await _adapter(_graph()).invoke(input_text="hi")
        assert result["response"] == "leaf-answer"

    async def test_transfer_tool_selects_the_target(self) -> None:
        await _adapter(_graph()).invoke("hi")
        tool = next(
            item for item in _FakeTool.created if item.name == "transfer_to_leaf"
        )
        selected = tool.func()
        assert "leaf" in str(selected)

    async def test_no_context_does_not_track(self) -> None:
        tracker = MagicMock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            await _adapter(_graph()).invoke("hi")
        tracker.track.assert_not_called()

    async def test_history_is_seeded_on_the_root_session_only(self) -> None:
        await _adapter(_graph()).invoke(
            "hi", history=[{"role": "user", "content": "earlier"}]
        )
        assert _FakeRunner.created[0].session_service.append_event.await_count == 1

    async def test_node_local_tools_are_forwarded(self) -> None:
        graph = _graph()
        graph.root.config["tools"] = {
            "lookup": {
                "name": "lookup",
                "description": "find",
                "parameters": {"type": "object"},
            }
        }

        def lookup(args: dict[str, Any]) -> str:
            return str(args["q"])

        await _adapter(graph, tool_handlers={"lookup": lookup}).invoke("hi")
        names = [tool.name for tool in _FakeTool.created]
        assert "lookup" in names
        assert names.count("transfer_to_leaf") == 1

    async def test_node_tools_emit_tool_call_tracking(self) -> None:
        graph = _graph()
        graph.root.config["tools"] = {
            "lookup": {
                "name": "lookup",
                "description": "find",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            }
        }

        def lookup(args: dict[str, Any]) -> str:
            return str(args["q"])

        tracker = MagicMock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            # wrap_tool_handlers tracks through lifecycle.get_client, not the
            # module-level import native_graph holds.
            patch.setattr("launchdarkly_ai_server.lifecycle._client", tracker)
            await _adapter(
                graph,
                tool_handlers={"lookup": lookup},
                context={"kind": "user", "key": "user-1"},
            ).invoke("hi")
            tool = next(item for item in _FakeTool.created if item.name == "lookup")
            result = tool.func(q="x")
            if asyncio.iscoroutine(result):
                result = await result
            assert result == "x"
        events = [call.args[0] for call in tracker.track.call_args_list]
        assert "$ld:ai:tool_call" in events
        tool_call = next(
            call
            for call in tracker.track.call_args_list
            if call.args[0] == "$ld:ai:tool_call"
        )
        assert tool_call.args[2]["toolKey"] == "lookup"

    async def test_mapping_style_node_tool_with_context(self) -> None:
        """wrap_tool_handlers must keep the original signature so adapt_handler
        still packs ADK kwargs into a mapping for ``(args)`` handlers."""
        graph = _graph()
        graph.root.config["tools"] = {
            "lookup": {
                "name": "lookup",
                "description": "find",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            }
        }

        def lookup(args: dict[str, Any]) -> str:
            return str(args["q"])

        tracker = MagicMock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            patch.setattr("launchdarkly_ai_server.lifecycle._client", tracker)
            await _adapter(
                graph,
                tool_handlers={"lookup": lookup},
                context={"kind": "user", "key": "user-1"},
            ).invoke("hi")
            tool = next(item for item in _FakeTool.created if item.name == "lookup")
            # ADK invokes with schema keywords; mapping handlers expect one dict.
            result = tool.func(q="x")
            if asyncio.iscoroutine(result):
                result = await result
            assert result == "x"
        assert "$ld:ai:tool_call" in [
            call.args[0] for call in tracker.track.call_args_list
        ]

    async def test_zero_parameter_node_tool_is_called_with_no_arguments(self) -> None:
        """A tool that takes nothing must still be called with nothing once wrapped.
        Without the original signature on the wrapper, the adapter passes it an empty dict."""
        graph = _graph()
        graph.root.config["tools"] = {
            "now": {
                "name": "now",
                "description": "current time",
                "parameters": {"type": "object", "properties": {}},
            }
        }

        def now() -> str:
            return "12:00"

        tracker = MagicMock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            patch.setattr("launchdarkly_ai_server.lifecycle._client", tracker)
            await _adapter(
                graph,
                tool_handlers={"now": now},
                context={"kind": "user", "key": "user-1"},
            ).invoke("hi")
            tool = next(item for item in _FakeTool.created if item.name == "now")
            result = tool.func()
            if asyncio.iscoroutine(result):
                result = await result
            assert result == "12:00"

    async def test_capture_content_wires_telemetry_plugin(self) -> None:
        await _adapter(_graph(), capture_content=True).invoke("hi")
        assert _FakeRunner.created
        plugin = _FakeRunner.created[0].plugins[0]
        assert isinstance(plugin, handler_mod.LaunchDarklyTelemetryPlugin)
        assert plugin.capture_content is True

    async def test_capture_content_off_still_wires_plugin_without_content(self) -> None:
        await _adapter(_graph(), capture_content=False).invoke("hi")
        plugin = _FakeRunner.created[0].plugins[0]
        assert isinstance(plugin, handler_mod.LaunchDarklyTelemetryPlugin)
        assert plugin.capture_content is False

    async def test_transfer_during_the_run_visits_the_target(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        messages: list[Any] = []

        class _HandoffRunner(_FakeRunner):
            hops: ClassVar[int] = 0

            async def run_async(self, **kwargs: Any) -> Any:
                messages.append(kwargs["new_message"])
                if _HandoffRunner.hops == 0:
                    tool = next(
                        item
                        for item in _FakeTool.created
                        if item.name == "transfer_to_leaf"
                    )
                    tool.func()
                    _HandoffRunner.hops += 1
                    yield SimpleNamespace(
                        content=SimpleNamespace(parts=[SimpleNamespace(text="root")]),
                        partial=False,
                        usage_metadata=SimpleNamespace(
                            prompt_token_count=1,
                            candidates_token_count=1,
                            total_token_count=2,
                        ),
                        is_final_response=lambda: True,
                    )
                    return
                yield SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="leaf-answer")]
                    ),
                    partial=False,
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=2,
                        candidates_token_count=3,
                        total_token_count=5,
                    ),
                    is_final_response=lambda: True,
                )

        _HandoffRunner.hops = 0
        monkeypatch.setattr(native_mod, "InMemoryRunner", _HandoffRunner)
        result = await _adapter(_graph()).invoke("hi")
        assert _HandoffRunner.hops == 1
        assert len(_FakeRunner.created) == 2
        assert result["response"] == "leaf-answer"
        assert result["usage"]["total"] == 7
        assert messages[1] == handler_mod._user_message(
            "[Original request]\nhi\n\n[Previous agent response]\nroot"
        )

    async def test_context_emits_graph_span_and_events(self) -> None:
        tracker = MagicMock()
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            patch.setattr(
                native_mod, "trace", SimpleNamespace(get_tracer=lambda _name: tracer)
            )
            await _adapter(_graph(), context={"kind": "user", "key": "user-1"}).invoke(
                "hi"
            )
        assert tracer.start_span.call_args.args[0] == "launchdarkly.graph"
        span.set_attribute.assert_any_call("launchdarkly.config.key", "graph-flag")
        attrs = [call.args[0] for call in span.set_attribute.call_args_list]
        assert "launchdarkly.run.id" in attrs
        events = [call.args[0] for call in tracker.track.call_args_list]
        assert "$ld:ai:graph:invocation_success" in events
        assert "$ld:ai:graph:duration:total" in events
        assert "$ld:ai:graph:total_tokens" in events
        span.end.assert_called()

    async def test_tracks_graph_node_and_graph_level_totals(self) -> None:
        tracker = MagicMock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            await _adapter(_graph(), context={"kind": "user", "key": "user-1"}).invoke(
                "hi"
            )
        calls = [(call.args[0], call.args[2]) for call in tracker.track.call_args_list]
        names = [name for name, _ in calls]
        assert names == [
            "$ld:ai:graph:node",
            "$ld:ai:duration:total",
            "$ld:ai:generation:success",
            "$ld:ai:tokens:total",
            "$ld:ai:tokens:input",
            "$ld:ai:tokens:output",
            "$ld:ai:graph:duration:total",
            "$ld:ai:graph:total_tokens",
            "$ld:ai:graph:invocation_success",
        ]
        node = calls[0][1]
        assert (node["nodeKey"], node["index"], node["configKey"]) == (
            "root",
            0,
            "root",
        )
        # The per-node events (duration, generation:success, tokens) are under the node's config key
        assert calls[2][1]["configKey"] == "root"
        # The graph-level aggregated events have the graph flag key
        graph_agg = [
            (n, d)
            for n, d in calls
            if n
            in (
                "$ld:ai:graph:duration:total",
                "$ld:ai:graph:total_tokens",
                "$ld:ai:graph:invocation_success",
            )
        ]
        assert {data["configKey"] for _, data in graph_agg} == {"graph-flag"}

    async def test_runner_error_tracks_invocation_failure_and_ends_the_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Boom(_FakeRunner):
            async def run_async(self, **kwargs: Any) -> Any:
                if False:
                    yield None
                raise RuntimeError("runner broke")

        tracker = MagicMock()
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        monkeypatch.setattr(native_mod, "InMemoryRunner", _Boom)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            patch.setattr(
                native_mod, "trace", SimpleNamespace(get_tracer=lambda _name: tracer)
            )
            with pytest.raises(RuntimeError, match="runner broke"):
                await _adapter(
                    _graph(), context={"kind": "user", "key": "user-1"}
                ).invoke("hi")
        events = [call.args[0] for call in tracker.track.call_args_list]
        assert events == [
            "$ld:ai:graph:node",
            "$ld:ai:duration:total",
            "$ld:ai:generation:error",
            "$ld:ai:graph:duration:total",
            "$ld:ai:graph:invocation_failure",
        ]
        assert tracker.track.call_args_list[-1].args[2]["configKey"] == "graph-flag"
        span.end.assert_called()

    async def test_each_visited_node_reports_generation_success(self) -> None:
        class _HandoffRunner(_FakeRunner):
            hops: ClassVar[int] = 0

            async def run_async(self, **kwargs: Any) -> Any:
                if _HandoffRunner.hops == 0:
                    tool = next(
                        item
                        for item in _FakeTool.created
                        if item.name == "transfer_to_leaf"
                    )
                    tool.func()
                    _HandoffRunner.hops += 1
                async for event in super().run_async(**kwargs):
                    yield event

        _HandoffRunner.hops = 0
        tracker = MagicMock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "InMemoryRunner", _HandoffRunner)
            patch.setattr(native_mod, "get_client", lambda: tracker)
            await _adapter(_graph(), context={"kind": "user", "key": "user-1"}).invoke(
                "hi"
            )
        successes = [
            call.args[2]
            for call in tracker.track.call_args_list
            if call.args[0] == "$ld:ai:generation:success"
        ]
        assert len(successes) == 2
        assert len({data["runId"] for data in successes}) == 2
        assert {data["configKey"] for data in successes} == {"root", "leaf"}

    async def test_transfer_tool_description_carries_the_handoff_detail(self) -> None:
        graph = _graph()
        graph.root.edges[0].handoff = {"description": "Handle billing."}
        await _adapter(graph).invoke("hi")
        tool = next(
            item for item in _FakeTool.created if item.name == "transfer_to_leaf"
        )
        assert tool.description == "Transfer control to leaf. Handle billing."

    async def test_transfer_tool_description_falls_back_to_target_instructions(
        self,
    ) -> None:
        await _adapter(_graph()).invoke("hi")
        tool = next(
            item for item in _FakeTool.created if item.name == "transfer_to_leaf"
        )
        assert tool.description == "Transfer control to leaf. instructions-leaf"

    async def test_keys_that_sanitize_the_same_keep_distinct_names(self) -> None:
        dash = _node("a-b", terminal=True)
        under = _node("a_b", terminal=True)
        root = _node(
            "root",
            terminal=False,
            edges=[
                SimpleNamespace(target_key="a-b", key="e1", source_key="root"),
                SimpleNamespace(target_key="a_b", key="e2", source_key="root"),
            ],
        )
        nodes = {"root": root, "a-b": dash, "a_b": under}
        graph = SimpleNamespace(
            enabled=True,
            key="graph-flag",
            root=root,
            get_node=lambda key: nodes[key],
        )
        await _adapter(graph).invoke("hi")
        names = [tool.name for tool in _FakeTool.created]
        assert names.count("transfer_to_a_b") == 1
        assert len(set(names)) == len(names)
        agent_names = [
            call.kwargs["name"] for call in native_mod.LlmAgent.call_args_list
        ]
        assert len(set(agent_names)) == 3

    async def test_graph_span_carries_usage_attributes(self) -> None:
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                native_mod, "trace", SimpleNamespace(get_tracer=lambda _name: tracer)
            )
            await _adapter(_graph()).invoke("hi")
        span.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 2)
        span.set_attribute.assert_any_call("gen_ai.usage.output_tokens", 3)
        span.set_attribute.assert_any_call("gen_ai.usage.total_tokens", 5)

    async def test_cancelled_run_tracks_failure_and_marks_the_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Cancel(_FakeRunner):
            async def run_async(self, **kwargs: Any) -> Any:
                if False:
                    yield None
                raise asyncio.CancelledError()

        tracker = MagicMock()
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        monkeypatch.setattr(native_mod, "InMemoryRunner", _Cancel)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "get_client", lambda: tracker)
            patch.setattr(
                native_mod, "trace", SimpleNamespace(get_tracer=lambda _name: tracer)
            )
            with pytest.raises(asyncio.CancelledError):
                await _adapter(
                    _graph(), context={"kind": "user", "key": "user-1"}
                ).invoke("hi")
        events = [call.args[0] for call in tracker.track.call_args_list]
        assert events == [
            "$ld:ai:graph:node",
            "$ld:ai:duration:total",
            "$ld:ai:generation:error",
            "$ld:ai:graph:duration:total",
            "$ld:ai:graph:invocation_failure",
        ]
        attrs = {
            call.args[0]: call.args[1] for call in span.set_attribute.call_args_list
        }
        assert attrs.get("launchdarkly.run.cancelled") is True
        assert attrs.get("error.type") == "cancelled"
        span.end.assert_called()


class TestNodeInstructions:
    async def test_system_messages_become_the_instruction(self) -> None:
        graph = _graph()
        graph.root.config.pop("instructions")
        graph.root.config["messages"] = [
            {"role": "system", "content": "Route for {{team}}."}
        ]
        await _adapter(graph).invoke("hi", variables={"team": "ops"})
        instructions = {
            call.kwargs["name"]: call.kwargs["instruction"]
            for call in native_mod.LlmAgent.call_args_list
        }
        assert instructions["root"] == "Route for ops."

    async def test_config_turns_are_seeded_before_history(self) -> None:
        graph = _graph()
        graph.root.config.pop("instructions")
        graph.root.config["messages"] = [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "Example for {{team}}"},
        ]
        await _adapter(graph).invoke(
            "hi",
            variables={"team": "ops"},
            history=[{"role": "user", "content": "earlier"}],
        )
        appended = _FakeRunner.created[0].session_service.append_event.await_args_list
        texts = [call.args[1].content.parts[0].text for call in appended]
        assert texts == ["Example for ops", "earlier"]


class TestModelTransport:
    async def test_nodes_resolve_their_model_with_the_factory_options(self) -> None:
        await _adapter(
            _graph(), use_vertexai=True, project="p", location="us-central1"
        ).invoke("hi")
        kwargs = handler_mod.Gemini.call_args.kwargs
        assert kwargs["model"] == "gemini-2.5-flash"
        assert kwargs["client_kwargs"] == {
            "vertexai": True,
            "project": "p",
            "location": "us-central1",
        }

    def test_vertex_without_project_fails_up_front(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
        monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
        definition = _resolved(_graph())
        with pytest.raises(ValueError, match="Vertex"):
            to_adk_agents(definition, {"use_vertexai": True})
        definition.close()

    async def test_new_message_is_the_handler_user_message(self) -> None:
        sent: list[Any] = []

        class _Spy(_FakeRunner):
            async def run_async(self, **kwargs: Any) -> Any:
                sent.append(kwargs["new_message"])
                async for event in super().run_async(**kwargs):
                    yield event

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "InMemoryRunner", _Spy)
            await _adapter(_graph()).invoke("hi")
        assert sent[0] == handler_mod._user_message("hi")

    async def test_usage_sums_every_non_partial_event(self) -> None:
        class _TwoTurns(_FakeRunner):
            async def run_async(self, **kwargs: Any) -> Any:
                yield SimpleNamespace(
                    content=None,
                    partial=False,
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=4,
                        candidates_token_count=1,
                        total_token_count=5,
                    ),
                    is_final_response=lambda: False,
                )
                async for event in super().run_async(**kwargs):
                    yield event

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(native_mod, "InMemoryRunner", _TwoTurns)
            result = await _adapter(_graph()).invoke("hi")
        assert result["usage"] == {"input": 6, "output": 4, "total": 10}


class TestNativeGraphErrorEvent:
    """Removing the error-event check in _run_agent must fail a test."""

    async def test_error_event_raises_adk_error_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from launchdarkly_ai_google_adk_agents.handler import AdkErrorEvent

        error_event = SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="blocked")]),
            partial=False,
            usage_metadata=SimpleNamespace(
                prompt_token_count=5,
                candidates_token_count=0,
                total_token_count=5,
            ),
            error_code="SAFETY",
            error_message="Content was blocked by safety settings",
        )
        error_event.is_final_response = lambda: True

        class _ErrorRunner(_FakeRunner):
            async def run_async(self, **kwargs: Any) -> Any:
                yield error_event

        monkeypatch.setattr(native_mod, "InMemoryRunner", _ErrorRunner)
        with pytest.raises(AdkErrorEvent, match="SAFETY"):
            await _adapter(_graph()).invoke("hi")

    async def test_original_exception_preserved_over_error_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When ADK yields an error event and then re-raises, the original propagates."""
        error_event = SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="blocked")]),
            partial=False,
            usage_metadata=SimpleNamespace(
                prompt_token_count=5,
                candidates_token_count=0,
                total_token_count=5,
            ),
            error_code="SAFETY",
            error_message="Content was blocked",
        )
        error_event.is_final_response = lambda: True

        class _ErrorThenRaise(_FakeRunner):
            async def run_async(self, **kwargs: Any) -> Any:
                yield error_event
                raise RuntimeError("original model error")

        monkeypatch.setattr(native_mod, "InMemoryRunner", _ErrorThenRaise)
        with pytest.raises(RuntimeError, match="original model error"):
            await _adapter(_graph()).invoke("hi")


class TestHandoffOrder:
    def test_lowest_position_wins_whatever_finishes_first(self) -> None:
        handoff = native_mod._Handoff()
        handoff.observe(["transfer_to_b", "transfer_to_c"])
        handoff.claim("transfer_to_c", "c")
        handoff.claim("transfer_to_b", "b")
        assert handoff.target == "b"

    def test_repeated_call_keeps_its_earliest_position(self) -> None:
        handoff = native_mod._Handoff()
        handoff.observe(["transfer_to_c", "transfer_to_b", "transfer_to_c"])
        handoff.claim("transfer_to_b", "b")
        handoff.claim("transfer_to_c", "c")
        handoff.claim("transfer_to_c", "c")
        assert handoff.target == "c"

    def test_an_earlier_model_turn_beats_a_later_one(self) -> None:
        handoff = native_mod._Handoff()
        handoff.observe(["transfer_to_b"])
        handoff.claim("transfer_to_b", "b")
        handoff.observe(["transfer_to_c"])
        handoff.claim("transfer_to_c", "c")
        assert handoff.target == "b"

    def test_reset_starts_a_new_node_run(self) -> None:
        handoff = native_mod._Handoff()
        handoff.observe(["transfer_to_b"])
        handoff.claim("transfer_to_b", "b")
        handoff.reset()
        assert handoff.target is None
        handoff.observe(["transfer_to_c"])
        handoff.claim("transfer_to_c", "c")
        assert handoff.target == "c"

    def test_a_call_with_no_recorded_position_loses_to_a_recorded_one_only_by_arrival(
        self,
    ) -> None:
        handoff = native_mod._Handoff()
        handoff.claim("transfer_to_b", "b")
        handoff.claim("transfer_to_c", "c")
        assert handoff.target == "b"
