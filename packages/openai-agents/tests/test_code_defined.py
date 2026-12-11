"""Tests for ``resolve_openai_agent`` (code-defined agents).

The agent runs on the real ``agents.Runner`` with a scripted model provider, so the hooks
under test are the ones the Runner really calls.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from agents import (
    Agent,
    AgentHooks,
    FunctionTool,
    ModelProvider,
    ModelSettings,
    RunConfig,
    Runner,
    Usage,
    function_tool,
)
from agents.items import ModelResponse
from agents.models.interface import Model
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_openai_agents import code_defined as module
from launchdarkly_ai_openai_agents import (
    create_openai_agents_handler,
    resolve_openai_agent,
    to_openai_agents,
)
from launchdarkly_ai_openai_agents.handler import _build_agent_and_prompt
from launchdarkly_ai_server import ProviderHandler, shutdown
from launchdarkly_ai_server import code_defined as core
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage
from launchdarkly_ai_server.types import GraphDefinition, GraphEdge, GraphNode

CONTEXT = {"kind": "user", "key": "u1"}
KEY = "sync-testing-agent"
FALLTHROUGH = {"kind": "FALLTHROUGH"}
CODE_PROMPT = "You are the code's bot."
BOOKKEEPING = {"$ld:ai:sdk:usage", "$ld:ai:sdk:info"}


# ─── A scripted model ────────────────────────────────────────────────────────


def _message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="m1",
        content=[ResponseOutputText(text=text, type="output_text", annotations=[])],
        role="assistant",
        status="completed",
        type="message",
    )


def _call(name: str, arguments: str = "{}", call_id: str = "c1") -> Any:
    return ResponseFunctionToolCall(
        arguments=arguments,
        call_id=call_id,
        name=name,
        type="function_call",
        id=f"fc-{call_id}",
        status="completed",
    )


def _outputs(items: Any) -> int:
    return sum(
        1
        for item in (items if isinstance(items, list) else [])
        if isinstance(item, dict) and item.get("type") == "function_call_output"
    )


class ScriptedModel(Model):
    """Answers from what it was sent, so concurrent runs stay independent.

    A first turn whose input mentions "tool" calls ``add``, and a turn after a tool
    result answers. Every other first turn answers directly."""

    def __init__(self, name: str, provider: ScriptedProvider) -> None:
        self.name = name
        self.provider = provider

    async def get_response(
        self,
        system_instructions: Any,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        **kwargs: Any,
    ) -> ModelResponse:
        self.provider.calls.append(
            {
                "model": self.name,
                "system": system_instructions,
                "settings": model_settings,
                "tools": [getattr(t, "name", None) for t in tools],
            }
        )
        if self.provider.error is not None:
            # A fresh instance, so no traceback pins the run's frames (and the agent).
            raise type(self.provider.error)(*self.provider.error.args)
        await asyncio.sleep(0)
        output = self.provider.script(self.name, input)
        return ModelResponse(
            output=output,
            usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15),
            response_id=None,
        )

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError


class ScriptedProvider(ModelProvider):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    def get_model(self, model_name: str | None) -> Model:
        return ScriptedModel(model_name or "", self)

    def script(self, model: str, input: Any) -> list[Any]:
        text = json.dumps(input) if not isinstance(input, str) else input
        if model == "fake-a":
            if _outputs(input) == 0:
                return [_call("transfer_to_b", call_id="h1")]
            if _outputs(input) == 2:
                return [_message("back in a")]
        if model == "fake-b":
            return [_call("transfer_to_python_bot", call_id="h2")]
        if _outputs(input) == 0 and "tool" in text:
            return [_call("add", '{"a": 2, "b": 3}')]
        return [_message("the answer")]


def _run_config(provider: ScriptedProvider) -> RunConfig:
    return RunConfig(model_provider=provider, tracing_disabled=True)


@function_tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@function_tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


def _snapshot(agent: Agent[Any]) -> dict[str, Any]:
    """Every field of *agent* by identity, list fields by their items' identities, and
    each tool's attributes, so any mutation shows up."""
    import dataclasses

    snapshot: dict[str, Any] = {}
    for f in dataclasses.fields(agent):
        value = getattr(agent, f.name)
        snapshot[f.name] = id(value)
        if isinstance(value, list):
            snapshot[f.name + "[]"] = [id(v) for v in value]
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            snapshot[f.name + "()"] = dataclasses.asdict(value)
    snapshot["tools()"] = [{k: id(v) for k, v in vars(t).items()} for t in agent.tools]
    return snapshot


def _code_agent(**overrides: Any) -> Agent[Any]:
    args: dict[str, Any] = {
        "name": "python-bot",
        "instructions": CODE_PROMPT,
        "model": "fake-code",
        "tools": [add],
    }
    args.update(overrides)
    return Agent(**args)


# ─── LaunchDarkly doubles ────────────────────────────────────────────────────


def _variation(
    key: str = "code",
    *,
    instructions: str = CODE_PROMPT,
    model: str = "fake-code",
    provider: str = "OpenAI",
    enabled: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "_ldMeta": {
            "enabled": enabled,
            "variationKey": key,
            "version": 3,
            "mode": "agent",
        },
        "model": {"name": model, "parameters": extra.pop("parameters", {})},
        "provider": {"name": provider},
        "instructions": instructions,
        **extra,
    }


def _client(
    value: Any,
    reason: Any = FALLTHROUGH,
    *,
    variations: dict[str, Any] | None = None,
) -> MagicMock:
    client = MagicMock()
    client.track = MagicMock()
    client.flush = AsyncMock()
    client.close = AsyncMock()
    client.variation_detail = AsyncMock(
        return_value=SimpleNamespace(value=value, reason=reason)
    )

    async def _variation_of(key: str, *args: Any) -> Any:
        return (variations or {}).get(key)

    client.variation = AsyncMock(side_effect=_variation_of)
    lifecycle_module._set_client_for_testing(client)
    return client


def _events(client: MagicMock) -> list[tuple[str, dict[str, Any], Any]]:
    return [
        (c[0][0], c[0][2], c[0][3])
        for c in client.track.call_args_list
        if c[0][0] not in BOOKKEEPING
    ]


def _names(client: MagicMock) -> list[str]:
    return [name for name, _, _ in _events(client)]


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    lifecycle_module._reset_for_testing()
    reset_sdk_usage()
    yield
    lifecycle_module._reset_for_testing()


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    monkeypatch.setattr("opentelemetry.trace.get_tracer", provider.get_tracer)
    return spans


async def _settle() -> None:
    await core._wait_for_background_for_testing()


def _by_name(spans: tuple[ReadableSpan, ...], prefix: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name.startswith(prefix)]


async def _resolve(agent: Agent[Any] | None = None, **kwargs: Any) -> Any:
    kwargs.setdefault("key", KEY)
    kwargs.setdefault("context", CONTEXT)
    kwargs.setdefault("linked_variation", "code")
    return await resolve_openai_agent(agent or _code_agent(), **kwargs)


# ─── rows ──────────────────────────────────────────────────────────────


class TestRows:
    async def test_linked_variation_returns_a_copy_with_the_codes_content(self) -> None:
        _client(_variation("code", instructions="LaunchDarkly's older copy."))
        agent = _code_agent()
        before = _snapshot(agent)
        result = await _resolve(agent)
        assert result is not agent
        assert result.instructions is agent.instructions
        assert result.model is agent.model
        assert result.tools is agent.tools
        assert result.model_settings is agent.model_settings
        assert result.name is agent.name
        assert result.hooks is not None and agent.hooks is None
        assert _snapshot(agent) == before

    async def test_another_variation_is_mapped_onto_a_copy(self) -> None:
        _client(
            _variation(
                "candidate",
                instructions="Hi {{ldContext.key}}, {{tone}}.",
                model="gpt-5-mini",
                parameters={"temperature": 0.2, "max_turns": 3},
            )
        )
        guard = object()
        agent = _code_agent(
            model_settings=ModelSettings(top_p=0.9, temperature=0.9),
            input_guardrails=[guard],
            handoff_description="desc",
        )
        before = _snapshot(agent)
        result = await _resolve(agent, variables={"tone": "brief"})
        assert result.instructions == "Hi u1, brief."
        assert result.model == "gpt-5-mini"
        assert result.model_settings.temperature == 0.2
        assert result.model_settings.top_p == 0.9
        assert result.input_guardrails is agent.input_guardrails
        assert result.name is agent.name
        assert result.handoff_description is agent.handoff_description
        assert result.tools is agent.tools
        assert _snapshot(agent) == before

    async def test_case_only_difference_is_another_variation(self) -> None:
        _client(_variation("Code", instructions="Served."))
        result = await _resolve()
        assert result.instructions == "Served."

    @pytest.mark.parametrize(
        ("value", "reason", "level", "condition"),
        [
            (_variation(enabled=False), FALLTHROUGH, logging.INFO, "off"),
            (None, {"kind": "OFF"}, logging.INFO, "off"),
            (None, FALLTHROUGH, logging.WARNING, "missing"),
            (
                {"_ldMeta": {"enabled": True}, "model": "x"},
                FALLTHROUGH,
                logging.WARNING,
                "invalid",
            ),
            (
                _variation("b", provider="Anthropic"),
                FALLTHROUGH,
                logging.WARNING,
                "cannot",
            ),
        ],
    )
    async def test_fallback_rows_return_the_users_object_untracked(
        self,
        value: Any,
        reason: Any,
        level: int,
        condition: str,
        caplog: pytest.LogCaptureFixture,
        exporter: InMemorySpanExporter,
    ) -> None:
        client = _client(value, reason)
        provider = ScriptedProvider()
        agent = _code_agent()
        before = _snapshot(agent)
        with caplog.at_level(logging.DEBUG):
            result = await _resolve(agent)
            again = await _resolve(agent)
        assert result is agent and again is agent
        assert _snapshot(agent) == before
        records = [r for r in caplog.records if r.name.startswith("launchdarkly_ai")]
        assert len(records) == 1, records
        assert records[0].levelno == level
        await Runner.run(result, "hi", run_config=_run_config(provider))
        await _settle()
        assert _names(client) == []
        assert exporter.get_finished_spans() == ()

    async def test_unreachable_returns_the_users_object(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LD_SDK_KEY", raising=False)
        agent = _code_agent()
        with caplog.at_level(logging.WARNING):
            assert await _resolve(agent) is agent
            assert await _resolve(agent) is agent
        assert len([r for r in caplog.records if "unreachable" in r.message]) == 1

    async def test_client_not_ready_is_unreachable(self) -> None:
        client = _client(_variation())
        client.is_initialized = MagicMock(return_value=False)
        agent = _code_agent()
        assert await _resolve(agent) is agent

    async def test_client_whose_every_method_throws_never_raises(self) -> None:
        client = _client(_variation())
        client.variation_detail = AsyncMock(side_effect=RuntimeError("down"))
        client.variation = AsyncMock(side_effect=RuntimeError("down"))
        client.track.side_effect = RuntimeError("down")
        agent = _code_agent()
        assert await _resolve(agent) is agent

    async def test_sdk_failure_while_mapping_returns_the_users_object(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _client(_variation("b", instructions="x"))

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("mapping bug")

        monkeypatch.setattr(module, "_variation_changes", boom)
        agent = _code_agent()
        with caplog.at_level(logging.ERROR):
            assert await _resolve(agent) is agent
        assert [
            r.levelno for r in caplog.records if r.name.startswith("launchdarkly")
        ] == [logging.ERROR]

    async def test_empty_linked_variation_raises(self) -> None:
        _client(_variation())
        with pytest.raises(ValueError, match="linked_variation"):
            await _resolve(linked_variation="")

    async def test_skip_flags_need_their_callbacks(self) -> None:
        _client(_variation())
        with pytest.raises(ValueError, match="on_judge_task"):
            await _resolve(skip_judges=True)
        with pytest.raises(ValueError, match="on_shadow_task"):
            await _resolve(skip_shadows=True)

    async def test_two_calls_give_independent_copies(self) -> None:
        _client(_variation())
        agent = _code_agent()
        one, two = await _resolve(agent), await _resolve(agent)
        assert one is not two and one.hooks is not two.hooks


class TestDrift:
    async def test_equal_prompt_has_no_drift(
        self, exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(_variation("code", instructions=CODE_PROMPT + "  \n"))
        with caplog.at_level(logging.INFO):
            agent = await _resolve()
        await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        await _settle()
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert "launchdarkly.code.drift" not in (root.attributes or {})
        assert not [r for r in caplog.records if "differs" in r.message]

    async def test_different_prompt_keeps_the_codes_content_and_marks_drift(
        self, exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(_variation("code", instructions="LaunchDarkly's copy."))
        provider = ScriptedProvider()
        with caplog.at_level(logging.INFO):
            agent = await _resolve()
            await _resolve()
        await Runner.run(agent, "hi", run_config=_run_config(provider))
        await _settle()
        assert provider.calls[0]["system"] == CODE_PROMPT
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["launchdarkly.code.drift"] is True
        assert len([r for r in caplog.records if "differs" in r.message]) == 1

    async def test_different_model_is_drift(
        self, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation("code", model="gpt-4o"))
        agent = await _resolve()
        await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["launchdarkly.code.drift"] is True

    async def test_callable_instructions_are_not_compared(
        self, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation("code", instructions="different"))

        def dynamic(ctx: Any, agent: Any) -> str:
            return CODE_PROMPT

        agent = await _resolve(_code_agent(instructions=dynamic))
        assert agent.instructions is dynamic
        await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert "launchdarkly.code.drift" not in (root.attributes or {})


# ─── mapping ───────────────────────────────────────────────────────────


class TestMapping:
    async def test_messages_become_instructions_and_non_system_messages_are_dropped(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        value = _variation("b")
        del value["instructions"]
        value["messages"] = [
            {"role": "system", "content": "One."},
            {"role": "user", "content": "dropped"},
            {"role": "system", "content": "Two."},
        ]
        _client(value)
        with caplog.at_level(logging.WARNING):
            agent = await _resolve()
            await _resolve()
        assert agent.instructions == "One.\nTwo."
        assert len([r for r in caplog.records if "non-system" in r.message]) == 1

    async def test_callable_instructions_are_replaced_by_the_variations_string(
        self,
    ) -> None:
        _client(_variation("b", instructions="Served."))
        agent = await _resolve(_code_agent(instructions=lambda c, a: "code"))
        assert agent.instructions == "Served."

    async def test_tools_select_code_tools_by_name_with_the_variations_description(
        self,
    ) -> None:
        _client(
            _variation(
                "b",
                tools={
                    "add": {
                        "name": "add",
                        "type": "function",
                        "description": "Sum.",
                        "parameters": {},
                    }
                },
            )
        )
        agent = _code_agent(tools=[add, multiply])
        result = await _resolve(agent)
        assert [t.name for t in result.tools] == ["add"]
        assert result.tools[0].description == "Sum."
        assert result.tools[0].params_json_schema == add.params_json_schema
        assert add.description == "Add two numbers."

    async def test_variation_tool_without_code_tool_uses_tool_handlers(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tools = {
            "lookup": {
                "name": "lookup",
                "type": "function",
                "parameters": {"type": "object"},
            },
            "ghost": {"name": "ghost", "type": "function", "parameters": {}},
        }
        _client(_variation("b", tools=tools))
        with caplog.at_level(logging.WARNING):
            result = await _resolve(tool_handlers={"lookup": lambda args: "found"})
        assert sorted(t.name for t in result.tools) == ["lookup"]
        assert len([r for r in caplog.records if "ghost" in r.message]) == 1

    async def test_no_tools_field_leaves_the_codes_tools(self) -> None:
        _client(_variation("b"))
        agent = _code_agent(tools=[add, multiply])
        assert (await _resolve(agent)).tools is agent.tools

    async def test_unsupported_settings_are_dropped(self) -> None:
        _client(_variation("b", parameters={"store": True, "temperature": 0.1}))
        result = await _resolve()
        assert result.model_settings.store is None
        assert result.model_settings.temperature == 0.1

    async def test_offline_handler_uses_the_same_mapping(self) -> None:
        """The resolve call and the handler built with ``agent`` agree."""
        value = _variation(
            "b",
            instructions="Served for {{ldContext.key}}.",
            model="gpt-5-mini",
            parameters={"temperature": 0.3},
            tools={
                "add": {
                    "name": "add",
                    "type": "function",
                    "description": "Sum.",
                    "parameters": {},
                }
            },
        )
        _client(value)
        agent = _code_agent(tools=[add, multiply])
        resolved = await _resolve(agent)
        config = {k: v for k, v in value.items() if k != "_ldMeta"}
        offline, _, _ = _build_agent_and_prompt(
            config, "hi", {}, {"ldContext": CONTEXT}, None, agent
        )
        assert offline.instructions == resolved.instructions
        assert offline.model == resolved.model
        assert offline.model_settings == resolved.model_settings
        assert [(t.name, t.description) for t in offline.tools] == [
            (t.name, t.description) for t in resolved.tools
        ]

    def test_offline_handler_takes_the_agent(self) -> None:
        handler = create_openai_agents_handler(agent=_code_agent())
        assert handler.provides_for == ("OpenAI", "agent")


# ─── tracking ──────────────────────────────────────────────────────────


class TestTracking:
    async def test_one_tool_run_is_one_run_with_the_span_tree(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        provider = ScriptedProvider()
        agent = await _resolve()
        result = await Runner.run(
            agent, "use the tool", run_config=_run_config(provider)
        )
        await _settle()
        assert result.final_output == "the answer"

        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        chats = _by_name(spans, "chat ")
        (tool,) = _by_name(spans, "execute_tool")
        assert len(chats) == 2
        for child in [*chats, tool]:
            assert (
                child.parent is not None
                and child.parent.span_id == root.context.span_id
            )
            assert not any(
                k.startswith("launchdarkly.") for k in child.attributes or {}
            )
        assert root.status.status_code == StatusCode.OK
        assert root.attributes["launchdarkly.variation.key"] == "code"
        assert root.attributes["gen_ai.usage.input_tokens"] == 20
        assert [e.name for e in root.events].count("feature_flag") == 1

        events = _events(client)
        assert sorted(n for n, _, _ in events) == sorted(
            [
                "$ld:ai:tool_call",
                "$ld:ai:duration:total",
                "$ld:ai:generation:success",
                "$ld:ai:tokens:total",
                "$ld:ai:tokens:input",
                "$ld:ai:tokens:output",
            ]
        )
        run_ids = {data["runId"] for _, data, _ in events}
        assert run_ids == {root.attributes["launchdarkly.run.id"]}
        tool_event = next(d for n, d, _ in events if n == "$ld:ai:tool_call")
        assert tool_event["toolKey"] == "add"
        tokens = {n: v for n, _, v in events if n.startswith("$ld:ai:tokens")}
        assert tokens == {
            "$ld:ai:tokens:total": 30,
            "$ld:ai:tokens:input": 20,
            "$ld:ai:tokens:output": 10,
        }
        assert all(
            d["variationKey"] == "code" and d["version"] == 3 for _, d, _ in events
        )

    async def test_root_joins_the_apps_trace(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from opentelemetry import trace

        _client(_variation())
        agent = await _resolve()
        tracer = trace.get_tracer("app")
        with tracer.start_as_current_span("request") as app_span:
            await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.parent is not None
        assert root.parent.span_id == app_span.get_span_context().span_id

    async def test_served_variation_runs_its_prompt_and_tracks_under_it(self) -> None:
        client = _client(_variation("b", instructions="Served.", model="gpt-x"))
        provider = ScriptedProvider()
        agent = await _resolve()
        await Runner.run(agent, "hi", run_config=_run_config(provider))
        await _settle()
        assert provider.calls[0]["system"] == "Served."
        assert provider.calls[0]["model"] == "gpt-x"
        assert {d["variationKey"] for _, d, _ in _events(client)} == {"b"}

    async def test_two_runs_of_one_copy_have_two_run_ids(self) -> None:
        client = _client(_variation())
        agent = await _resolve()
        for _ in range(2):
            await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        await _settle()
        successes = [
            d for n, d, _ in _events(client) if n == "$ld:ai:generation:success"
        ]
        assert len(successes) == 2
        assert successes[0]["runId"] != successes[1]["runId"]

    async def test_concurrent_runs_do_not_mix(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        await asyncio.gather(
            Runner.run(agent, "use the tool", run_config=_run_config(provider)),
            Runner.run(agent, "plain", run_config=_run_config(provider)),
        )
        await _settle()
        by_run: dict[str, list[str]] = {}
        for name, data, _ in _events(client):
            by_run.setdefault(data["runId"], []).append(name)
        assert len(by_run) == 2
        tool_runs = [r for r, names in by_run.items() if "$ld:ai:tool_call" in names]
        assert len(tool_runs) == 1
        for names in by_run.values():
            assert names.count("$ld:ai:generation:success") == 1
        roots = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert len(roots) == 2

    async def test_handoff_away_and_back_is_two_runs(self) -> None:
        client = _client(_variation("code", model="fake-a"))
        b = Agent(name="b", instructions="B.", model="fake-b")
        agent = await _resolve(_code_agent(model="fake-a", handoffs=[b], tools=[]))
        b.handoffs = [agent]
        result = await Runner.run(
            agent, "start", run_config=_run_config(ScriptedProvider())
        )
        await _settle()
        assert result.final_output == "back in a"
        successes = [
            d for n, d, _ in _events(client) if n == "$ld:ai:generation:success"
        ]
        assert len(successes) == 2
        assert successes[0]["runId"] != successes[1]["runId"]

    async def test_user_hooks_fire_once_before_the_sdks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _client(_variation())
        order: list[str] = []

        class UserHooks(AgentHooks[Any]):
            async def on_start(self, context: Any, agent: Any) -> None:
                order.append("user:start")

            async def on_llm_start(self, *args: Any) -> None:
                order.append("user:llm_start")

            async def on_tool_start(self, *args: Any) -> None:
                order.append("user:tool_start")

            async def on_end(self, *args: Any) -> None:
                order.append("user:end")

        real_start = module.start_model_span
        real_tool = module.start_tool_span

        def model_span(*args: Any) -> Any:
            order.append("sdk:llm_start")
            return real_start(*args)

        def tool_span(*args: Any) -> Any:
            order.append("sdk:tool_start")
            return real_tool(*args)

        monkeypatch.setattr(module, "start_model_span", model_span)
        monkeypatch.setattr(module, "start_tool_span", tool_span)
        user_hooks = UserHooks()
        agent = await _resolve(_code_agent(hooks=user_hooks))
        await Runner.run(
            agent, "use the tool", run_config=_run_config(ScriptedProvider())
        )
        assert order == [
            "user:start",
            "user:llm_start",
            "sdk:llm_start",
            "user:tool_start",
            "sdk:tool_start",
            "user:llm_start",
            "sdk:llm_start",
            "user:end",
        ]

    async def test_tracking_that_throws_never_fails_the_run(self) -> None:
        client = _client(_variation())
        agent = await _resolve()
        client.track.side_effect = RuntimeError("track broke")
        result = await Runner.run(
            agent, "use the tool", run_config=_run_config(ScriptedProvider())
        )
        await _settle()
        assert result.final_output == "the answer"

    async def test_tracking_that_throws_keeps_the_frameworks_error(self) -> None:
        client = _client(_variation())
        agent = await _resolve()
        client.track.side_effect = RuntimeError("track broke")
        provider = ScriptedProvider()
        provider.error = ValueError("model down")
        with pytest.raises(ValueError, match="model down"):
            await Runner.run(agent, "hi", run_config=_run_config(provider))


class TestEndOfRunFallback:
    async def _failed_run(self, **kwargs: Any) -> tuple[MagicMock, Any]:
        client = _client(_variation())
        agent = await _resolve(**kwargs)
        provider = ScriptedProvider()
        provider.error = ValueError("model down")
        with pytest.raises(ValueError):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        return client, agent

    def _assert_one_error(
        self, client: MagicMock, exporter: InMemorySpanExporter
    ) -> None:
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert names.count("$ld:ai:duration:total") == 1
        assert "$ld:ai:generation:success" not in names
        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        assert root.status.status_code == StatusCode.ERROR
        assert root.attributes["error.type"] == "run_unfinished"
        (chat,) = _by_name(spans, "chat ")
        assert chat.attributes["error.type"] == "run_unfinished"

    async def test_timeout_ends_the_run_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client, _agent = await self._failed_run(run_timeout_s=0.05)
        assert "$ld:ai:generation:error" not in _names(client)
        await asyncio.sleep(0.1)
        await shutdown()
        self._assert_one_error(client, exporter)

    async def test_release_ends_the_run(self, exporter: InMemorySpanExporter) -> None:
        client = _client(_variation())
        agent = await _resolve()
        # A run the Runner started and never ended: one model turn opened, no end hook.
        context = SimpleNamespace(usage=Usage())
        await agent.hooks.on_start(context, agent)
        await agent.hooks.on_llm_start(context, agent, CODE_PROMPT, "hi")
        assert "$ld:ai:generation:error" not in _names(client)
        del agent
        gc.collect()
        self._assert_one_error(client, exporter)

    async def test_shutdown_ends_the_run(self, exporter: InMemorySpanExporter) -> None:
        client, agent = await self._failed_run()
        await shutdown()
        self._assert_one_error(client, exporter)
        del agent
        gc.collect()
        assert _names(client).count("$ld:ai:generation:error") == 1


# ─── content capture ──────────────────────────────────────────────────


class TestContentCapture:
    @pytest.mark.parametrize(
        ("capture", "default", "expected"),
        [
            (True, False, True),
            (False, True, False),
            (None, True, True),
            (None, False, False),
        ],
    )
    async def test_capture_follows_the_call_then_the_process_default(
        self,
        capture: bool | None,
        default: bool,
        expected: bool,
        exporter: InMemorySpanExporter,
    ) -> None:
        from launchdarkly_ai_server import SDKOptions, configure

        configure(options=SDKOptions(capture_content=default))
        _client(_variation("code", instructions="drifted"))
        agent = await _resolve(capture_content=capture)
        await Runner.run(
            agent, "use the tool", run_config=_run_config(ScriptedProvider())
        )
        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        (tool,) = _by_name(spans, "execute_tool")
        attrs = root.attributes or {}
        assert ("gen_ai.input.messages" in attrs) is expected
        assert ("gen_ai.output.messages" in attrs) is expected
        assert ("gen_ai.tool.call.arguments" in (tool.attributes or {})) is expected
        flag = next(e for e in root.events if e.name == "feature_flag")
        value = flag.attributes["feature_flag.result.value"]
        assert (value != json.dumps("code")) is expected
        # Never gated: identifiers, usage and drift.
        assert attrs["launchdarkly.run.id"]
        assert attrs["gen_ai.usage.input_tokens"] == 20
        assert attrs["launchdarkly.code.drift"] is True


# ─── judges, shadows ─────────────────────────────────────────────


def _judge_handler(calls: list[float]) -> ProviderHandler:
    async def judge(config: Any, user_input: Any, *args: Any) -> dict[str, Any]:
        calls.append(time.monotonic())
        return {"output": json.dumps({"score": 0.9, "reasoning": "good"}), "usage": {}}

    return ProviderHandler(fn=judge, provides_for=("JudgeProvider", "messages"))


JUDGE = {
    "_ldMeta": {"enabled": True, "variationKey": "j", "version": 1, "mode": "judge"},
    "model": {"name": "judge-model"},
    "provider": {"name": "JudgeProvider"},
    "messages": [{"role": "system", "content": "Grade {{message_history}}"}],
    "evaluationMetricKey": "$ld:ai:judge:quality",
}


def _judged_variation() -> dict[str, Any]:
    return _variation(
        "code", judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
    )


class TestJudges:
    async def test_judges_run_in_the_background_after_the_run(self) -> None:
        client = _client(_judged_variation(), variations={"judge": JUDGE})
        calls: list[float] = []
        agent = await _resolve(handlers=[_judge_handler(calls)])
        await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        returned = time.monotonic()
        assert calls == []
        await _settle()
        assert len(calls) == 1 and calls[0] > returned
        scores = [(d, v) for n, d, v in _events(client) if n == "$ld:ai:judge:quality"]
        success = next(
            d for n, d, _ in _events(client) if n == "$ld:ai:generation:success"
        )
        assert scores and scores[0][1] == 0.9
        assert scores[0][0]["runId"] == success["runId"]

    async def test_deferred_judges_hand_over_tasks_with_the_same_events(self) -> None:
        from launchdarkly_ai_server import run_judge

        client = _client(_judged_variation(), variations={"judge": JUDGE})
        calls: list[float] = []
        tasks: list[Any] = []
        agent = await _resolve(skip_judges=True, on_judge_task=tasks.append)
        await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        await _settle()
        assert calls == [] and len(tasks) == 1
        result = await run_judge(tasks[0], [_judge_handler(calls)])
        assert len(calls) == 1 and result is not None and result.score == 0.9
        success = next(
            d for n, d, _ in _events(client) if n == "$ld:ai:generation:success"
        )
        # run_judge returns the score for the app to track, under the run's runId.
        assert tasks[0].evaluation_metric_key == "$ld:ai:judge:quality"
        assert result.track_data["runId"] == success["runId"]

    async def test_no_judge_runs_for_a_failed_run(self) -> None:
        _client(_judged_variation(), variations={"judge": JUDGE})
        calls: list[float] = []
        agent = await _resolve(handlers=[_judge_handler(calls)], run_timeout_s=0.01)
        provider = ScriptedProvider()
        provider.error = ValueError("down")
        with pytest.raises(ValueError):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        await asyncio.sleep(0.05)
        await _settle()
        assert calls == []

    async def test_a_raising_callback_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(_judged_variation(), variations={"judge": JUDGE})

        def bad(task: Any) -> None:
            raise RuntimeError("queue full")

        agent = await _resolve(skip_judges=True, on_judge_task=bad)
        result = await Runner.run(
            agent, "hi", run_config=_run_config(ScriptedProvider())
        )
        await _settle()
        assert result.final_output == "the answer"
        assert any("on_judge_task" in r.message for r in caplog.records)


def _shadowed_variation() -> dict[str, Any]:
    value = _variation("code")
    value["shadowConfiguration"] = {
        "shadows": {
            "fallthrough": [
                {
                    "id": "s1",
                    "variationKey": "b",
                    "samplingRate": 1,
                    "endsAt": int(time.time() * 1000) + 3_600_000,
                }
            ]
        },
        "variations": {
            "b": {
                "_ldMeta": {
                    "enabled": True,
                    "variationKey": "b",
                    "version": 1,
                    "mode": "agent",
                },
                "model": {"name": "shadow-model"},
                "provider": {"name": "ShadowProvider"},
                "instructions": "Shadow.",
            }
        },
    }
    return value


def _shadow_handler(calls: list[Any]) -> ProviderHandler:
    async def shadow(config: Any, user_input: Any, *args: Any) -> dict[str, Any]:
        calls.append((time.monotonic(), user_input))
        return {
            "output": "shadow answer",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    return ProviderHandler(fn=shadow, provides_for=("ShadowProvider", "agent"))


class TestShadows:
    async def test_a_sampled_shadow_runs_after_the_apps_run(self) -> None:
        client = _client(_shadowed_variation())
        calls: list[Any] = []
        agent = await _resolve(handlers=[_shadow_handler(calls)])
        await Runner.run(
            agent, "the question", run_config=_run_config(ScriptedProvider())
        )
        returned = time.monotonic()
        assert calls == []
        await _settle()
        assert len(calls) == 1
        assert calls[0][0] > returned and calls[0][1] == "the question"
        shadow_events = [n for n, d, _ in _events(client) if d.get("isShadow")]
        assert "$ld:ai-shadow:generation:success" in shadow_events

    async def test_a_failed_run_starts_no_shadow(self) -> None:
        _client(_shadowed_variation())
        calls: list[Any] = []
        agent = await _resolve(handlers=[_shadow_handler(calls)], run_timeout_s=0.01)
        provider = ScriptedProvider()
        provider.error = ValueError("down")
        with pytest.raises(ValueError):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        await asyncio.sleep(0.05)
        await _settle()
        assert calls == []

    async def test_skip_shadows_hands_back_one_task(self) -> None:
        _client(_shadowed_variation())
        calls: list[Any] = []
        tasks: list[Any] = []
        agent = await _resolve(
            handlers=[_shadow_handler(calls)],
            skip_shadows=True,
            on_shadow_task=tasks.append,
        )
        await Runner.run(agent, "q", run_config=_run_config(ScriptedProvider()))
        await _settle()
        assert calls == [] and len(tasks) == 1
        assert tasks[0].user_input == "q"


# ─── graphs ───────────────────────────────────────────────────────────


def _graph(root_variation: str) -> GraphDefinition:
    root_config = {
        "model": {"name": "gpt-served"},
        "provider": {"name": "OpenAI"},
        "instructions": "Served root.",
    }
    leaf_config = {
        "model": {"name": "gpt-leaf"},
        "provider": {"name": "OpenAI"},
        "instructions": "Leaf.",
    }
    nodes = {
        "root": GraphNode(
            key="root",
            config=root_config,
            meta={"variationKey": root_variation, "version": 1},
            edges=[GraphEdge(key="root-leaf", source_key="root", target_key="leaf")],
        ),
        "leaf": GraphNode(
            key="leaf", config=leaf_config, meta={"variationKey": "v", "version": 1}
        ),
    }
    definition = MagicMock(spec=GraphDefinition)
    definition.key = "g"
    definition.enabled = True
    definition.root = nodes["root"]
    definition.get_node = nodes.get
    definition.edges_from = lambda k: nodes[k].edges
    return definition


async def _ready(value: Any) -> Any:
    return value


class TestGraph:
    async def _root_agent(self, monkeypatch: pytest.MonkeyPatch, variation: str) -> Any:
        captured: dict[str, Any] = {}

        async def fake_run(agent: Any, prompt: Any, **kwargs: Any) -> Any:
            captured["agent"] = agent
            return SimpleNamespace(final_output="ok", raw_responses=[])

        monkeypatch.setattr(Runner, "run", fake_run)
        code = _code_agent(handoffs=[Agent(name="custom")])
        await to_openai_agents(
            _ready(_graph(variation)),
            {"agents": {"root": code}, "linked_variations": {"root": "code"}},
        ).invoke("hi")
        return captured["agent"], code

    async def test_linked_node_uses_the_codes_content_and_the_graphs_edges(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent, code = await self._root_agent(monkeypatch, "code")
        assert agent.instructions == CODE_PROMPT
        assert agent.tools is code.tools
        assert [h.agent_name for h in agent.handoffs] == ["leaf"]
        assert [a.name for a in code.handoffs] == ["custom"]

    async def test_served_node_maps_the_variation_onto_the_code_agent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent, code = await self._root_agent(monkeypatch, "other")
        assert agent.instructions == "Served root."
        assert agent.model == "gpt-served"
        assert agent.tools is code.tools

    def test_code_agent_needs_a_linked_variation(self) -> None:
        pending = _ready(None)
        with pytest.raises(ValueError, match="linked_variations"):
            to_openai_agents(pending, {"agents": {"root": _code_agent()}})
        pending.close()


# ─── usage ────────────────────────────────────────────────────────────


class TestUsage:
    async def test_the_helper_reports_once_and_the_run_reports_nothing(self) -> None:
        client = _client(_variation())
        agent = await _resolve()
        await _resolve()
        await Runner.run(
            agent, "use the tool", run_config=_run_config(ScriptedProvider())
        )
        await _settle()
        helpers = [
            c[0][2].get("helper")
            for c in client.track.call_args_list
            if c[0][0] == "$ld:ai:sdk:usage"
        ]
        assert helpers == ["openai-agents.resolveOpenAIAgent"]


def test_resolve_hooks_subclass_agent_hooks() -> None:
    from agents.lifecycle import AgentHooksBase

    assert issubclass(module._ResolvedAgentHooks, AgentHooksBase)
    assert isinstance(add, FunctionTool)


# ─── ownership: _ldMeta.managedInCode ────────────────────────────────────────


def _owned(value: dict[str, Any], managed_in_code: Any) -> dict[str, Any]:
    value["_ldMeta"]["managedInCode"] = managed_in_code
    return value


class TestOwnership:
    async def test_detached_linked_variation_runs_launchdarklys_content(
        self, exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client(
            _owned(
                _variation(
                    "code", instructions="LD for {{ldContext.key}}.", model="gpt-ld"
                ),
                False,
            )
        )
        agent = _code_agent()
        before = _snapshot(agent)
        provider = ScriptedProvider()
        with caplog.at_level(logging.INFO):
            result = await _resolve(agent)
            await _resolve(agent)
        assert result is not agent
        assert result.instructions == "LD for u1."
        assert result.model == "gpt-ld"
        assert _snapshot(agent) == before
        assert (
            len([r for r in caplog.records if "owned by LaunchDarkly" in r.message])
            == 1
        )
        assert not [r for r in caplog.records if "differs" in r.message]
        await Runner.run(result, "hi", run_config=_run_config(provider))
        await _settle()
        assert provider.calls[0]["system"] == "LD for u1."
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert "launchdarkly.code.drift" not in (root.attributes or {})
        assert root.attributes["launchdarkly.variation.key"] == "code"
        events = _events(client)
        assert {(d["variationKey"], d["version"]) for _, d, _ in events} == {
            ("code", 3)
        }
        assert "$ld:ai:generation:success" in _names(client)

    @pytest.mark.parametrize(
        "managed_in_code", [True, "missing", "false", 0, None, "true"]
    )
    async def test_code_owned_linked_variation_runs_the_codes_content(
        self, managed_in_code: Any, exporter: InMemorySpanExporter
    ) -> None:
        value = _variation("code", instructions="LaunchDarkly's copy.")
        if managed_in_code != "missing":
            _owned(value, managed_in_code)
        _client(value)
        agent = _code_agent()
        result = await _resolve(agent)
        assert result.instructions is agent.instructions
        await Runner.run(result, "hi", run_config=_run_config(ScriptedProvider()))
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["launchdarkly.code.drift"] is True

    async def test_detached_linked_variation_the_agent_cannot_run_falls_back(
        self, caplog: pytest.LogCaptureFixture, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_owned(_variation("code", provider="Anthropic"), False))
        agent = _code_agent()
        with caplog.at_level(logging.WARNING):
            assert await _resolve(agent) is agent
        assert any("cannot run" in r.message for r in caplog.records)
        await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        await _settle()
        assert _names(client) == []
        assert exporter.get_finished_spans() == ()

    async def test_another_variation_marked_code_owned_is_still_another_variation(
        self,
    ) -> None:
        _client(_owned(_variation("other", instructions="Other."), True))
        assert (await _resolve()).instructions == "Other."

    async def test_ownership_is_read_on_every_evaluation(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        agent = _code_agent()
        _client(_owned(_variation("code", instructions="LD."), True))
        first = await _resolve(agent)
        _client(_owned(_variation("code", instructions="LD."), False))
        with caplog.at_level(logging.INFO):
            second = await _resolve(agent)
            await _resolve(agent)
        assert first.instructions == CODE_PROMPT
        assert second.instructions == "LD."
        assert (
            len([r for r in caplog.records if "owned by LaunchDarkly" in r.message])
            == 1
        )

    async def test_detached_graph_node_maps_launchdarklys_content(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        definition = _graph("code")
        definition.root.meta["managedInCode"] = False
        captured: dict[str, Any] = {}

        async def fake_run(agent: Any, prompt: Any, **kwargs: Any) -> Any:
            captured["agent"] = agent
            return SimpleNamespace(final_output="ok", raw_responses=[])

        monkeypatch.setattr(Runner, "run", fake_run)
        await to_openai_agents(
            _ready(definition),
            {"agents": {"root": _code_agent()}, "linked_variations": {"root": "code"}},
        ).invoke("hi")
        assert captured["agent"].instructions == "Served root."


class TestParser:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(True, True), (False, False), ("false", None), (0, None), (None, None)],
    )
    def test_only_a_boolean_is_kept(self, raw: Any, expected: Any) -> None:
        from launchdarkly_ai_server.lifecycle import _parse_variation

        parsed = _parse_variation(KEY, _owned(_variation(), raw))
        assert parsed["meta"].get("managedInCode") == expected
        assert ("managedInCode" in parsed["meta"]) is (expected is not None)

    def test_absent_is_not_set(self) -> None:
        from launchdarkly_ai_server.lifecycle import _parse_variation

        assert "managedInCode" not in _parse_variation(KEY, _variation())["meta"]
