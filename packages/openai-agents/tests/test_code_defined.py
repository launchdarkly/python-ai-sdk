"""Tests for ``resolve_openai_agent`` (code-defined agents).

The agent runs on the real ``agents.Runner`` with a scripted model provider, so the hooks
under test are the ones the Runner really calls.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import threading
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
from launchdarkly_ai_openai_agents.models import TrackedModel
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
        self.model = name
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
        await self._before_answer()
        output = self.provider.script(self.name, input)
        return ModelResponse(
            output=output,
            usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15),
            response_id=None,
        )

    async def _before_answer(self) -> None:
        if self.provider.failures:
            raise self.provider.failures.pop(0)()
        if self.provider.error is not None:
            # A fresh instance, so no traceback pins the run's frames (and the agent).
            raise type(self.provider.error)(*self.provider.error.args)
        await asyncio.sleep(self.provider.delay)

    async def stream_response(
        self,
        system_instructions: Any,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        **kwargs: Any,
    ) -> Any:
        from openai.types.responses import Response, ResponseCompletedEvent
        from openai.types.responses.response_usage import (
            InputTokensDetails,
            OutputTokensDetails,
            ResponseUsage,
        )

        self.provider.calls.append({"model": self.name, "settings": model_settings})
        await self._before_answer()
        response = Response.model_construct(
            id="r1",
            object="response",
            created_at=0,
            model=self.name,
            output=self.provider.script(self.name, input),
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=False,
            usage=ResponseUsage.model_construct(
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                input_tokens_details=InputTokensDetails.model_construct(
                    cached_tokens=0
                ),
                output_tokens_details=OutputTokensDetails.model_construct(
                    reasoning_tokens=0
                ),
            ),
        )
        yield ResponseCompletedEvent.model_construct(
            type="response.completed", response=response, sequence_number=0
        )


class ScriptedProvider(ModelProvider):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        #: Errors to raise first, one per model attempt, as factories.
        self.failures: list[Any] = []
        self.delay = 0.0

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


#: The provider of the run in flight. The copy carries a ``Model``, so the Runner does
#: not pass its model name through ``RunConfig.model_provider``; the copy resolves it
#: through ``model_provider=``, which the tests route to the run's provider.
_CURRENT: list[ScriptedProvider | None] = [None]


def _run_config(provider: ScriptedProvider) -> RunConfig:
    _CURRENT[0] = provider
    return RunConfig(model_provider=provider, tracing_disabled=True)


class _RoutingModel(Model):
    """Resolves its name through the current run's provider at each call."""

    def __init__(self, name: str | None) -> None:
        self.model = name or ""

    def _target(self) -> Model:
        assert _CURRENT[0] is not None, "call _run_config before running the agent"
        return _CURRENT[0].get_model(self.model)

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        return await self._target().get_response(*args, **kwargs)

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        return self._target().stream_response(*args, **kwargs)


class _RoutingProvider(ModelProvider):
    def get_model(self, model_name: str | None) -> Model:
        return _RoutingModel(model_name)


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


def _tool_names(agent: Any) -> list[str]:
    return [t.name for t in agent.tools]


def _by_name(spans: tuple[ReadableSpan, ...], prefix: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name.startswith(prefix)]


async def _resolve(agent: Agent[Any] | None = None, **kwargs: Any) -> Any:
    kwargs.setdefault("key", KEY)
    kwargs.setdefault("context", CONTEXT)
    kwargs.setdefault("linked_variation", "code")
    kwargs.setdefault("model_provider", _RoutingProvider())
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
        # The copy's model and tools wrap the code's own, to observe their errors.
        assert isinstance(result.model, TrackedModel)
        assert result.model.model == agent.model
        assert _tool_names(result) == _tool_names(agent)
        assert result.tools[0] is not agent.tools[0]
        assert result.model_settings == agent.model_settings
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
        assert result.model.model == "gpt-5-mini"
        assert result.model_settings.temperature == 0.2
        assert result.model_settings.top_p == 0.9
        # A guardrail the SDK cannot observe is kept as it is.
        assert result.input_guardrails == agent.input_guardrails
        assert result.name is agent.name
        assert result.handoff_description is agent.handoff_description
        assert _tool_names(result) == _tool_names(agent)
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
        assert _tool_names(await _resolve(agent)) == ["add", "multiply"]

    async def test_empty_instructions_with_messages_runs_the_messages(self) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                messages=[{"role": "system", "content": "From messages."}],
            )
        )
        assert (await _resolve()).instructions == "From messages."

    async def test_an_empty_system_message_defines_empty_instructions(self) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                messages=[{"role": "system", "content": ""}],
            )
        )
        assert (await _resolve()).instructions == ""

    async def test_only_non_system_messages_keep_the_codes(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                messages=[
                    {"role": "user", "content": "An example."},
                    {"role": "assistant", "content": "An answer."},
                ],
            )
        )
        with caplog.at_level(logging.WARNING):
            assert (await _resolve()).instructions == CODE_PROMPT
            assert (await _resolve()).instructions == CODE_PROMPT
        dropped = [r for r in caplog.records if "non-system messages" in r.message]
        assert len(dropped) == 1

    async def test_empty_instructions_and_no_messages_keeps_the_codes(self) -> None:
        _client(
            _variation(
                "b", instructions="", classifiers=[{"key": "c", "type": "label"}]
            )
        )
        assert (await _resolve()).instructions == CODE_PROMPT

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
        assert offline.model == resolved.model.model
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


#: The contexts of the runs left open, held so their release does not end them.
_OPEN_CONTEXTS: list[Any] = []


class TestEndOfRunFallback:
    async def _failed_run(self, **kwargs: Any) -> tuple[MagicMock, Any]:
        """A run the Runner started and never ended, failing where no observer sees it:
        one model turn opened, then no further signal."""
        client = _client(_variation())
        agent = await _resolve(**kwargs)
        context = SimpleNamespace(usage=Usage())
        _OPEN_CONTEXTS.append(context)
        await agent.hooks.on_start(context, agent)
        await agent.hooks.on_llm_start(context, agent, CODE_PROMPT, "hi")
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
        """A model call still open is in flight, so the timer waits for it. Once it
        ends and no further signal comes, the run ends as unfinished once."""
        client, agent = await self._failed_run(run_timeout_seconds=0.05)
        await asyncio.sleep(0.12)
        assert "$ld:ai:generation:error" not in _names(client)
        context = _OPEN_CONTEXTS[-1]
        await agent.hooks.on_llm_end(
            context,
            agent,
            ModelResponse(output=[], usage=Usage(requests=1), response_id=None),
        )
        await asyncio.sleep(0.02)
        assert "$ld:ai:generation:error" not in _names(client)
        # About 50 ms after the call ended, with no end signal: unfinished.
        await asyncio.sleep(0.08)
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["error.type"] == "run_unfinished"
        await shutdown()
        assert _names(client).count("$ld:ai:generation:error") == 1

    async def test_a_slow_model_call_outlasting_the_timeout_still_succeeds(
        self,
    ) -> None:
        client = _client(_variation())
        agent = await _resolve(run_timeout_seconds=0.1)
        provider = ScriptedProvider()
        provider.delay = 0.3
        result = await Runner.run(agent, "hi", run_config=_run_config(provider))
        await _settle()
        assert result.final_output == "the answer"
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names

    async def test_a_model_object_names_the_code_model_on_a_linked_run(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation("code", model="fake-code"))
        provider = ScriptedProvider()
        agent = await _resolve(
            _code_agent(model=provider.get_model("fake-other"), tools=[])
        )
        await Runner.run(agent, "hi", run_config=_run_config(provider))
        await _settle()
        models = {d.get("modelName") for _, d, _ in _events(client)}
        assert models == {"fake-other"}
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["gen_ai.request.model"] == "fake-other"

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

    @pytest.mark.parametrize("streamed", [False, True])
    async def test_no_judge_runs_before_the_runner_returns(
        self, streamed: bool
    ) -> None:
        """The Runner does 50 ms of work after the copy's last hook (a RunConfig
        output guardrail): a fixed delay would start the judge inside it, the
        Runner's return does not."""
        from agents import GuardrailFunctionOutput, output_guardrail

        guarded: list[float] = []

        @output_guardrail
        async def slow(ctx: Any, agent: Any, output: Any) -> Any:
            await asyncio.sleep(0.05)
            guarded.append(time.monotonic())
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

        _client(_judged_variation(), variations={"judge": JUDGE})
        calls: list[float] = []
        agent = await _resolve(handlers=[_judge_handler(calls)])
        provider = ScriptedProvider()
        _CURRENT[0] = provider
        run_config = RunConfig(
            model_provider=provider, tracing_disabled=True, output_guardrails=[slow]
        )
        if streamed:
            result = Runner.run_streamed(agent, "hi", run_config=run_config)
            async for _event in result.stream_events():
                pass
        else:
            await Runner.run(agent, "hi", run_config=run_config)
        returned = time.monotonic()
        if not streamed:
            assert calls == []
        await _settle()
        assert len(calls) == 1
        # After the Runner's last work, and promptly once it ended.
        assert calls[0] > guarded[0]
        assert calls[0] - guarded[0] < 0.05
        if not streamed:
            assert calls[0] >= returned

    @pytest.mark.parametrize("later_agent_raises", [False, True])
    async def test_a_handoff_skips_judges_and_its_shadow_waits_for_the_whole_run(
        self, later_agent_raises: bool
    ) -> None:
        """The copy's run ends at the handoff with no final output, so its judges are
        skipped. The Runner goes on with the other agent for 50 ms (and, in one case,
        that agent's call raises): the sampled shadow runs only once ``Runner.run``
        has returned or raised."""
        value = _shadowed_variation()
        value["judgeConfiguration"] = {"judges": [{"key": "judge", "samplingRate": 1}]}
        client = _client(value, variations={"judge": JUDGE})
        judged: list[float] = []
        shadowed: list[Any] = []
        provider = ScriptedProvider()
        other = Agent(name="b", instructions="B", model="fake-slow")
        agent = await _resolve(
            _code_agent(handoffs=[other]),
            handlers=[_judge_handler(judged), _shadow_handler(shadowed)],
        )
        original = provider.script

        def script(model: str, input: Any) -> list[Any]:
            if model == "fake-code":
                return [_message("handing off"), _call("transfer_to_b", call_id="h1")]
            if later_agent_raises:
                raise ValueError("the other agent failed")
            return original(model, input)

        provider.script = script  # type: ignore[method-assign]
        provider.delay = 0.05
        if later_agent_raises:
            with pytest.raises(ValueError):
                await Runner.run(
                    agent, "the question", run_config=_run_config(provider)
                )
        else:
            await Runner.run(agent, "the question", run_config=_run_config(provider))
        returned = time.monotonic()
        assert shadowed == []
        await _settle()
        assert judged == []
        assert len(shadowed) == 1 and shadowed[0][0] >= returned
        assert shadowed[0][1] == "the question"
        # The copy's own run succeeded at the handoff.
        success = [d for n, d, _ in _events(client) if n == "$ld:ai:generation:success"]
        assert len(success) == 1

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
        agent = await _resolve(
            handlers=[_judge_handler(calls)], run_timeout_seconds=0.01
        )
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
        agent = await _resolve(
            handlers=[_shadow_handler(calls)], run_timeout_seconds=0.01
        )
        provider = ScriptedProvider()
        provider.error = ValueError("down")
        with pytest.raises(ValueError):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        await asyncio.sleep(0.05)
        await _settle()
        assert calls == []

    async def test_skip_shadows_needs_no_handlers_beside_the_packages_own(
        self,
    ) -> None:
        _client(_shadowed_variation())
        tasks: list[Any] = []
        agent = await _resolve(skip_shadows=True, on_shadow_task=tasks.append)
        await Runner.run(agent, "q", run_config=_run_config(ScriptedProvider()))
        await _settle()
        assert len(tasks) == 1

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

    @pytest.mark.parametrize(
        ("served", "managed_in_code"),
        [("other", True), ("code", False)],
        ids=["different-served", "launchdarkly-owned"],
    )
    async def test_a_serving_node_offers_its_skill_tools_to_the_code_agent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        served: str,
        managed_in_code: bool,
    ) -> None:
        """A variation applied to a code agent — a served variation that differs
        from the linked one, or a linked one LaunchDarkly owns — offers a tool
        only an attached skill pins, built from its handler. The variation here
        selects no tools of its own, so the code's function tools stay beside
        the skill's."""
        import hashlib

        from launchdarkly_ai_server import InMemorySkillStore, set_skill_store
        from launchdarkly_ai_server.skills_core import clear_state

        body = "---\nname: W\n---\nWeather.\n"
        set_skill_store(
            InMemorySkillStore(
                {
                    "weather:1": {
                        "key": "weather",
                        "version": 1,
                        "content": body,
                        "contentHash": hashlib.sha256(body.encode()).hexdigest(),
                        "tools": [
                            {
                                "type": "function",
                                "name": "get-weather",
                                "description": "Gets the weather.",
                                "parameters": {"type": "object", "properties": {}},
                            }
                        ],
                    }
                }
            )
        )
        definition = _graph(served)
        definition.root.meta["managedInCode"] = managed_in_code
        definition.root.config["skills"] = [{"key": "weather", "version": 1}]
        captured: dict[str, Any] = {}

        async def fake_run(agent: Any, prompt: Any, **kwargs: Any) -> Any:
            captured["agent"] = agent
            return SimpleNamespace(final_output="ok", raw_responses=[])

        monkeypatch.setattr(Runner, "run", fake_run)

        async def weather(args: dict[str, Any]) -> str:
            return "sunny"

        try:
            await to_openai_agents(
                _ready(definition),
                {
                    "agents": {"root": _code_agent()},
                    "linked_variations": {"root": "code"},
                    "tool_handlers": {"get-weather": weather},
                },
            ).invoke("hi")
        finally:
            clear_state()
        names = [t.name for t in captured["agent"].tools]
        # The skill's tool and the code's own, unnamed by the variation.
        assert "get-weather" in names
        assert "add" in names

    async def test_a_serving_variation_that_selects_tools_drops_the_unnamed_code_tools(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A serving variation with a `tools` of its own makes the selection:
        its own tool and its skill's are offered, and the code's unnamed
        function tool is not."""
        import hashlib

        from launchdarkly_ai_server import InMemorySkillStore, set_skill_store
        from launchdarkly_ai_server.skills_core import clear_state

        body = "---\nname: W\n---\nWeather.\n"
        set_skill_store(
            InMemorySkillStore(
                {
                    "weather:1": {
                        "key": "weather",
                        "version": 1,
                        "content": body,
                        "contentHash": hashlib.sha256(body.encode()).hexdigest(),
                        "tools": [
                            {
                                "type": "function",
                                "name": "get-weather",
                                "description": "Gets the weather.",
                                "parameters": {"type": "object", "properties": {}},
                            }
                        ],
                    }
                }
            )
        )
        definition = _graph("other")
        definition.root.config["tools"] = {
            "lookup": {
                "type": "function",
                "name": "lookup",
                "description": "l",
                "parameters": {"type": "object", "properties": {}},
            }
        }
        definition.root.config["skills"] = [{"key": "weather", "version": 1}]
        captured: dict[str, Any] = {}

        async def fake_run(agent: Any, prompt: Any, **kwargs: Any) -> Any:
            captured["agent"] = agent
            return SimpleNamespace(final_output="ok", raw_responses=[])

        monkeypatch.setattr(Runner, "run", fake_run)

        async def weather(args: dict[str, Any]) -> str:
            return "sunny"

        async def lookup(args: dict[str, Any]) -> str:
            return "found"

        try:
            await to_openai_agents(
                _ready(definition),
                {
                    "agents": {"root": _code_agent()},
                    "linked_variations": {"root": "code"},
                    "tool_handlers": {
                        "get-weather": weather,
                        "lookup": lookup,
                    },
                },
            ).invoke("hi")
        finally:
            clear_state()
        names = [t.name for t in captured["agent"].tools]
        assert sorted(n for n in names if n in {"add", "get-weather", "lookup"}) == [
            "get-weather",
            "lookup",
        ]

    async def test_code_agents_with_one_name_are_tracked_as_their_own_nodes(
        self,
    ) -> None:
        """Two nodes built from code agents that share a ``name``: each entry is
        tracked under its own node, because nodes are keyed by the agent, not by
        its name."""
        client = _client(_variation())
        provider = ScriptedProvider()

        def script(model: str, input: Any) -> list[Any]:
            if model == "fake-root":
                return [_call("transfer_to_dup", call_id="h1")]
            return [_message("leaf answer")]

        provider.script = script  # type: ignore[method-assign]
        root = Agent(
            name="dup", instructions="R", model=provider.get_model("fake-root")
        )
        leaf = Agent(
            name="dup", instructions="L", model=provider.get_model("fake-leaf")
        )
        await to_openai_agents(
            _ready(_graph("code")),
            {
                "context": CONTEXT,
                "agents": {"root": root, "leaf": leaf},
                "linked_variations": {"root": "code", "leaf": "v"},
            },
        ).invoke("hi")
        generations = [
            d["configKey"]
            for n, d, _ in _events(client)
            if n == "$ld:ai:generation:success"
        ]
        assert generations == ["root", "leaf"]

    def test_code_agent_needs_a_linked_variation(self) -> None:
        pending = _ready(None)
        with pytest.raises(ValueError, match="linked_variations"):
            to_openai_agents(pending, {"agents": {"root": _code_agent()}})
        pending.close()

    @pytest.mark.parametrize("linked", ["", "  "])
    def test_an_empty_linked_variation_raises(self, linked: str) -> None:
        pending = _ready(None)
        with pytest.raises(ValueError, match="linked_variations"):
            to_openai_agents(
                pending,
                {
                    "agents": {"root": _code_agent()},
                    "linked_variations": {"root": linked},
                },
            )
        pending.close()

    async def test_a_custom_handoff_object_warns_once(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from agents import handoff

        captured: list[Any] = []

        async def fake_run(agent: Any, prompt: Any, **kwargs: Any) -> Any:
            captured.append(agent)
            return SimpleNamespace(final_output="ok", raw_responses=[])

        monkeypatch.setattr(Runner, "run", fake_run)
        code = _code_agent(handoffs=[handoff(Agent(name="custom"))])
        runner = to_openai_agents(
            _ready(_graph("code")),
            {"agents": {"root": code}, "linked_variations": {"root": "code"}},
        )
        with caplog.at_level(logging.WARNING):
            await runner.invoke("hi")
            await to_openai_agents(
                _ready(_graph("code")),
                {"agents": {"root": code}, "linked_variations": {"root": "code"}},
            ).invoke("hi")
        warnings = [r for r in caplog.records if "custom handoffs" in r.message]
        assert len(warnings) == 1
        assert [h.agent_name for h in captured[0].handoffs] == ["leaf"]

    async def test_a_disabled_graph_with_code_agents_raises(self) -> None:
        definition = _graph("code")
        definition.enabled = False
        with pytest.raises(ValueError, match="disabled"):
            await to_openai_agents(
                _ready(definition),
                {
                    "agents": {"root": _code_agent()},
                    "linked_variations": {"root": "code"},
                },
            ).invoke("hi")

    async def test_a_node_variation_the_code_agent_cannot_run_runs_the_codes(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        definition = _graph("other")
        definition.root.config["provider"] = {"name": "Anthropic"}
        captured: dict[str, Any] = {}

        async def fake_run(agent: Any, prompt: Any, **kwargs: Any) -> Any:
            captured["agent"] = agent
            return SimpleNamespace(final_output="ok", raw_responses=[])

        monkeypatch.setattr(Runner, "run", fake_run)
        code = _code_agent()
        with caplog.at_level(logging.WARNING):
            await to_openai_agents(
                _ready(definition),
                {"agents": {"root": code}, "linked_variations": {"root": "code"}},
            ).invoke("hi")
        assert any("cannot run on the code agent" in r.message for r in caplog.records)
        assert captured["agent"].instructions == CODE_PROMPT
        assert captured["agent"].model == code.model
        assert [h.agent_name for h in captured["agent"].handoffs] == ["leaf"]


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
        assert result.model.model == "gpt-ld"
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


# ─── errors reported exactly ─────────────────────────────────────────


def _http_error(cls_name: str, status: int) -> Any:
    """A factory of a real ``openai`` status error, as the provider raises it."""
    import httpx
    import openai

    def make() -> Exception:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        response = httpx.Response(status, request=request)
        return getattr(openai, cls_name)(
            f"{status} from the provider", response=response, body=None
        )

    return make


def _retrying(max_retries: int) -> ModelSettings:
    from agents import ModelRetrySettings, retry_policies

    return ModelSettings(
        retry=ModelRetrySettings(
            max_retries=max_retries,
            backoff={"initial_delay": 0.001, "max_delay": 0.001, "jitter": False},
            policy=retry_policies.http_status([429, 500]),
        )
    )


async def _release() -> None:
    """Lets the loop run the finished run's last callbacks, then collects it."""
    for _ in range(3):
        await asyncio.sleep(0.01)
    gc.collect()


def _root(exporter: InMemorySpanExporter) -> ReadableSpan:
    (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
    return root


def _chats(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return _by_name(exporter.get_finished_spans(), "chat ")


def _assert_failed(
    client: MagicMock, exporter: InMemorySpanExporter, error_type: str
) -> ReadableSpan:
    """The run ended once, as an error with *error_type*, at once."""
    names = _names(client)
    assert names.count("$ld:ai:generation:error") == 1
    assert names.count("$ld:ai:duration:total") == 1
    assert "$ld:ai:generation:success" not in names
    root = _root(exporter)
    assert root.status.status_code == StatusCode.ERROR
    assert root.attributes["error.type"] == error_type
    return root


class TestModelErrors:
    @pytest.mark.parametrize(
        ("cls_name", "status"),
        [("InternalServerError", 500), ("AuthenticationError", 401)],
    )
    async def test_a_provider_error_fails_the_run_at_once(
        self, cls_name: str, status: int, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        provider.failures = [_http_error(cls_name, status)]
        import openai

        with pytest.raises(getattr(openai, cls_name)):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        _assert_failed(client, exporter, cls_name)
        (chat,) = _chats(exporter)
        assert chat.status.status_code == StatusCode.ERROR
        assert chat.attributes["error.type"] == cls_name
        assert chat.attributes["http.response.status_code"] == status
        assert any(e.name == "exception" for e in chat.events)
        # The fallback never reports it a second time.
        await shutdown()
        assert _names(client).count("$ld:ai:generation:error") == 1

    async def test_a_streamed_provider_error_fails_the_run_at_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        provider.failures = [_http_error("InternalServerError", 500)]
        import openai

        streamed = Runner.run_streamed(agent, "hi", run_config=_run_config(provider))
        with pytest.raises(openai.InternalServerError):
            async for _event in streamed.stream_events():
                pass
        root = _assert_failed(client, exporter, "InternalServerError")
        assert root.attributes["http.response.status_code"] == 500

    async def test_a_streamed_run_succeeds(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve()
        streamed = Runner.run_streamed(
            agent, "use the tool", run_config=_run_config(ScriptedProvider())
        )
        async for _event in streamed.stream_events():
            pass
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        assert [c.status.status_code for c in _chats(exporter)] == [StatusCode.OK] * 2

    async def test_a_rate_limit_after_every_retry_fails_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve(_code_agent(model_settings=_retrying(2)))
        provider = ScriptedProvider()
        provider.failures = [_http_error("RateLimitError", 429) for _ in range(3)]
        import openai

        with pytest.raises(openai.RateLimitError):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        assert len(provider.calls) == 3
        _assert_failed(client, exporter, "RateLimitError")
        chats = _chats(exporter)
        # One span per attempt, each marked with the attempt's error.
        assert [c.attributes["error.type"] for c in chats] == ["RateLimitError"] * 3
        assert {c.attributes["http.response.status_code"] for c in chats} == {429}

    async def test_a_retry_that_succeeds_is_a_success(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve(_code_agent(model_settings=_retrying(2)))
        provider = ScriptedProvider()
        provider.failures = [_http_error("InternalServerError", 500)]
        result = await Runner.run(agent, "hi", run_config=_run_config(provider))
        assert result.final_output == "the answer"
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        failed, answered = _chats(exporter)
        assert failed.attributes["error.type"] == "InternalServerError"
        assert answered.status.status_code == StatusCode.OK
        assert _root(exporter).status.status_code == StatusCode.OK

    async def test_an_error_the_policy_declines_fails_at_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        # Retries allowed, but the policy retries only 429 and 500.
        agent = await _resolve(_code_agent(model_settings=_retrying(3)))
        provider = ScriptedProvider()
        provider.failures = [_http_error("AuthenticationError", 401)]
        import openai

        with pytest.raises(openai.AuthenticationError):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        assert len(provider.calls) == 1
        _assert_failed(client, exporter, "AuthenticationError")

    async def test_a_locked_conversation_is_retried_without_a_policy(
        self, exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import openai
        from agents.run_internal import model_retry

        async def no_sleep(delay: float) -> None:
            return None

        monkeypatch.setattr(model_retry, "_sleep_for_retry", no_sleep)

        def locked() -> Exception:
            error = _http_error("BadRequestError", 400)()
            error.code = "conversation_locked"
            return error

        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        provider.failures = [locked, locked]
        result = await Runner.run(agent, "hi", run_config=_run_config(provider))
        assert result.final_output == "the answer"
        assert "$ld:ai:generation:error" not in _names(client)
        provider.failures = [locked for _ in range(4)]
        with pytest.raises(openai.BadRequestError):
            await Runner.run(agent, "hi", run_config=_run_config(provider))
        assert _names(client).count("$ld:ai:generation:error") == 1

    async def test_a_cancelled_model_call_is_reported_as_cancelled(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        provider.delay = 10
        task = asyncio.create_task(
            Runner.run(agent, "hi", run_config=_run_config(provider))
        )
        while not provider.calls:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        root = _assert_failed(client, exporter, "cancelled")
        assert root.attributes["launchdarkly.run.cancelled"] is True
        (chat,) = _chats(exporter)
        assert chat.attributes["error.type"] == "cancelled"
        assert chat.attributes["launchdarkly.run.cancelled"] is True

    async def test_concurrent_runs_stay_separate(
        self, exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two runs in flight at once, one failing: the failure ends only its own run."""
        client = _client(_variation())
        good, bad = ScriptedProvider(), ScriptedProvider()
        bad.failures = [_http_error("InternalServerError", 500)]
        good.delay = 0.02
        bad.delay = 0.0
        providers = {"good": good, "bad": bad}

        class ByInput(ModelProvider):
            def get_model(self, model_name: str | None) -> Model:
                return _ByInput()

        class _ByInput(Model):
            model = "fake-code"

            async def get_response(self, *args: Any, **kwargs: Any) -> Any:
                text = json.dumps(kwargs.get("input", args[1] if len(args) > 1 else ""))
                target = providers["bad" if "bad" in text else "good"]
                return await ScriptedModel("fake-code", target).get_response(
                    *args, **kwargs
                )

            def stream_response(self, *args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError

        agent = await _resolve(model_provider=ByInput())
        import openai

        ok, failed = await asyncio.gather(
            Runner.run(agent, "good", run_config=RunConfig(tracing_disabled=True)),
            Runner.run(agent, "bad", run_config=RunConfig(tracing_disabled=True)),
            return_exceptions=True,
        )
        assert isinstance(failed, openai.InternalServerError)
        assert ok.final_output == "the answer"
        outcomes = [
            (name, data["runId"])
            for name, data, _ in _events(client)
            if name.startswith("$ld:ai:generation:")
        ]
        assert sorted(name for name, _ in outcomes) == [
            "$ld:ai:generation:error",
            "$ld:ai:generation:success",
        ]
        assert outcomes[0][1] != outcomes[1][1]
        roots = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert sorted(r.status.status_code.name for r in roots) == ["ERROR", "OK"]


class TestModelResolution:
    async def test_a_model_name_resolves_through_model_provider(self) -> None:
        _client(_variation())
        provider = ScriptedProvider()
        agent = await _resolve(model_provider=provider)
        # No RunConfig provider: the copy's model resolves the name itself.
        result = await Runner.run(
            agent, "hi", run_config=RunConfig(tracing_disabled=True)
        )
        assert result.final_output == "the answer"
        assert provider.calls[0]["model"] == "fake-code"

    async def test_an_agent_with_no_model_gets_the_providers_default(self) -> None:
        _client(_variation())
        provider = ScriptedProvider()
        agent = await _resolve(_code_agent(model=None), model_provider=provider)
        await Runner.run(agent, "hi", run_config=RunConfig(tracing_disabled=True))
        assert provider.calls[0]["model"] == ""

    async def test_the_implicit_gpt5_settings_still_apply(self) -> None:
        from agents.models.default_models import get_default_model_settings

        _client(_variation())
        provider = ScriptedProvider()
        code = _code_agent(model="gpt-5-mini")
        implicit = get_default_model_settings("gpt-5-mini")
        assert code.model_settings == implicit and implicit != ModelSettings()
        agent = await _resolve(code, model_provider=provider)
        assert agent.model_settings == ModelSettings()
        await Runner.run(agent, "hi", run_config=RunConfig(tracing_disabled=True))
        sent = provider.calls[0]["settings"]
        assert (sent.reasoning, sent.verbosity) == (
            implicit.reasoning,
            implicit.verbosity,
        )

    async def test_a_run_config_name_override_keeps_its_own_defaults(self) -> None:
        from launchdarkly_ai_openai_agents import wrap_model_provider

        _client(_variation())
        provider = ScriptedProvider()
        agent = await _resolve(_code_agent(model="gpt-5-mini"), model_provider=provider)
        await Runner.run(
            agent,
            "hi",
            run_config=RunConfig(
                model="fake-other",
                model_provider=wrap_model_provider(provider),
                tracing_disabled=True,
            ),
        )
        assert provider.calls[0]["model"] == "fake-other"
        # No GPT-5 settings reach a model that is not GPT-5.
        assert provider.calls[0]["settings"] == ModelSettings()

    async def test_a_wrapped_run_config_override_reports_errors_exactly(
        self, exporter: InMemorySpanExporter
    ) -> None:
        import openai

        from launchdarkly_ai_openai_agents import wrap_model, wrap_model_provider

        for wrap in ("provider", "model"):
            exporter.clear()
            client = _client(_variation())
            agent = await _resolve()
            provider = ScriptedProvider()
            provider.failures = [_http_error("InternalServerError", 500)]
            run_config = (
                RunConfig(
                    model="fake-override",
                    model_provider=wrap_model_provider(provider),
                    tracing_disabled=True,
                )
                if wrap == "provider"
                else RunConfig(
                    model=wrap_model(provider.get_model("fake-override")),
                    tracing_disabled=True,
                )
            )
            with pytest.raises(openai.InternalServerError):
                await Runner.run(agent, "hi", run_config=run_config)
            _assert_failed(client, exporter, "InternalServerError")
            (chat,) = _chats(exporter)
            assert chat.attributes["gen_ai.request.model"] == "fake-override"

    async def test_an_unwrapped_override_is_reported_when_the_run_ends(
        self, exporter: InMemorySpanExporter
    ) -> None:
        import openai

        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        provider.failures = [_http_error("InternalServerError", 500)]
        try:
            await Runner.run(
                agent,
                "hi",
                run_config=RunConfig(
                    model="fake-override",
                    model_provider=provider,
                    tracing_disabled=True,
                ),
            )
        except openai.InternalServerError:
            pass
        # The override's own chat span is not ours, but the run's end is exact.
        _assert_failed(client, exporter, "InternalServerError")

    async def test_unrelated_model_calls_pass_through(self) -> None:
        from launchdarkly_ai_openai_agents import wrap_model_provider

        provider = ScriptedProvider()
        plain = _code_agent()
        result = await Runner.run(
            plain,
            "hi",
            run_config=RunConfig(
                model_provider=wrap_model_provider(provider), tracing_disabled=True
            ),
        )
        assert result.final_output == "the answer"


def _boom_tool(**kwargs: Any) -> FunctionTool:
    @function_tool(name_override="add", **kwargs)
    def boom(a: int, b: int) -> int:
        """Add two numbers."""
        raise ValueError("tool broke")

    return boom


class TestToolErrors:
    async def test_an_answered_tool_error_marks_the_tool_and_the_run_goes_on(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from launchdarkly_ai_server import SDKOptions, configure

        configure(options=SDKOptions(capture_content=True))
        client = _client(_variation())
        agent = await _resolve(_code_agent(tools=[_boom_tool()]))
        result = await Runner.run(
            agent, "use the tool", run_config=_run_config(ScriptedProvider())
        )
        assert result.final_output == "the answer"
        names = _names(client)
        assert names.count("$ld:ai:tool_call") == 1
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.status.status_code == StatusCode.ERROR
        assert tool.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in tool.attributes
        assert _root(exporter).status.status_code == StatusCode.OK

    async def test_an_escaping_tool_error_fails_the_run_at_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents.exceptions import UserError

        client = _client(_variation())
        agent = await _resolve(
            _code_agent(tools=[_boom_tool(failure_error_function=None)])
        )
        with pytest.raises(UserError):
            await Runner.run(
                agent, "use the tool", run_config=_run_config(ScriptedProvider())
            )
        _assert_failed(client, exporter, "ValueError")
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.attributes["error.type"] == "tool_error"


class TestGuardrails:
    async def test_an_output_tripwire_is_an_error_not_a_success(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents import GuardrailFunctionOutput, output_guardrail
        from agents.exceptions import OutputGuardrailTripwireTriggered

        @output_guardrail
        async def no_answers(ctx: Any, agent: Any, output: Any) -> Any:
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

        calls: list[float] = []
        client = _client(_variation(judgeConfiguration={"judges": [{"key": "j"}]}))
        agent = await _resolve(
            _code_agent(output_guardrails=[no_answers]),
            handlers=[_judge_handler(calls)],
        )
        with pytest.raises(OutputGuardrailTripwireTriggered):
            await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        root = _assert_failed(client, exporter, "OutputGuardrailTripwireTriggered")
        assert "no_answers" in root.status.description
        await _settle()
        assert calls == []

    async def test_a_passing_output_guardrail_is_a_success(self) -> None:
        from agents import GuardrailFunctionOutput, output_guardrail

        @output_guardrail
        def fine(ctx: Any, agent: Any, output: Any) -> Any:
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

        client = _client(_variation())
        agent = await _resolve(_code_agent(output_guardrails=[fine]))
        await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names

    async def test_an_input_tripwire_is_an_error(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents import GuardrailFunctionOutput, input_guardrail
        from agents.exceptions import InputGuardrailTripwireTriggered

        @input_guardrail(run_in_parallel=False)
        def blocked(ctx: Any, agent: Any, input: Any) -> Any:
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

        client = _client(_variation())
        agent = await _resolve(_code_agent(input_guardrails=[blocked]))
        with pytest.raises(InputGuardrailTripwireTriggered):
            await Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        _assert_failed(client, exporter, "InputGuardrailTripwireTriggered")


class TestOtherFailures:
    async def test_max_turns_is_reported_at_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents.exceptions import MaxTurnsExceeded

        client = _client(_variation())
        agent = await _resolve()
        try:
            await Runner.run(
                agent,
                "use the tool",
                run_config=_run_config(ScriptedProvider()),
                max_turns=1,
            )
        except MaxTurnsExceeded:
            pass
        root = _assert_failed(client, exporter, "MaxTurnsExceeded")
        assert "Max turns (1) exceeded" in root.status.description

    async def test_streamed_max_turns_is_reported_at_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents.exceptions import MaxTurnsExceeded

        client = _client(_variation())
        agent = await _resolve()
        streamed = Runner.run_streamed(
            agent,
            "use the tool",
            run_config=_run_config(ScriptedProvider()),
            max_turns=1,
        )
        with pytest.raises(MaxTurnsExceeded):
            async for _event in streamed.stream_events():
                pass
        _assert_failed(client, exporter, "MaxTurnsExceeded")

    async def test_a_cancelled_streamed_run_is_reported_as_cancelled(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        provider.delay = 10
        streamed = Runner.run_streamed(agent, "hi", run_config=_run_config(provider))

        async def consume() -> None:
            async for _event in streamed.stream_events():
                pass

        consumer = asyncio.create_task(consume())
        while not provider.calls:
            await asyncio.sleep(0)
        streamed.cancel()
        await asyncio.wait_for(consumer, 2)
        for _ in range(5):
            await asyncio.sleep(0)
        _assert_failed(client, exporter, "cancelled")

    async def test_process_exit_ends_and_flushes_open_runs(self) -> None:
        client, _agent = await TestEndOfRunFallback()._failed_run()
        core._at_exit()
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        client.close.assert_called()


class TestCancellationBetweenTurns:
    async def test_a_run_cancelled_in_a_tool_is_reported_as_cancelled(
        self, exporter: InMemorySpanExporter
    ) -> None:
        started = asyncio.Event()

        @function_tool(name_override="add")
        async def slow(a: int, b: int) -> int:
            """Add two numbers."""
            started.set()
            await asyncio.sleep(10)
            return a + b

        client = _client(_variation())
        agent = await _resolve(_code_agent(tools=[slow]))
        task = asyncio.create_task(
            Runner.run(
                agent, "use the tool", run_config=_run_config(ScriptedProvider())
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        del task
        _assert_failed(client, exporter, "cancelled")
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True


class TestRunnerEnd:
    """Errors no hook reports, read at the end of the Runner's agent span."""

    async def test_an_error_in_the_apps_agent_hook_is_exact(
        self, exporter: InMemorySpanExporter
    ) -> None:
        class Broken(AgentHooks[Any]):
            async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
                raise KeyError("hook broke")

        client = _client(_variation())
        agent = await _resolve(_code_agent(hooks=Broken()))
        with pytest.raises(KeyError):
            await Runner.run(
                agent, "use the tool", run_config=_run_config(ScriptedProvider())
            )
        _assert_failed(client, exporter, "KeyError")

    async def test_an_error_in_run_hooks_is_exact(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents import RunHooks

        class Broken(RunHooks[Any]):
            async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
                raise LookupError("run hook broke")

        client = _client(_variation())
        agent = await _resolve()
        with pytest.raises(LookupError):
            await Runner.run(
                agent, "hi", run_config=_run_config(ScriptedProvider()), hooks=Broken()
            )
        _assert_failed(client, exporter, "LookupError")

    @pytest.mark.parametrize("streamed", [False, True])
    async def test_a_run_config_output_tripwire_is_an_error(
        self, streamed: bool, exporter: InMemorySpanExporter
    ) -> None:
        from agents import GuardrailFunctionOutput, output_guardrail
        from agents.exceptions import OutputGuardrailTripwireTriggered

        @output_guardrail
        def no(ctx: Any, agent: Any, output: Any) -> Any:
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        run_config = RunConfig(
            model_provider=provider, tracing_disabled=True, output_guardrails=[no]
        )
        _CURRENT[0] = provider
        with pytest.raises(OutputGuardrailTripwireTriggered):
            if streamed:
                result = Runner.run_streamed(agent, "hi", run_config=run_config)
                async for _event in result.stream_events():
                    pass
            else:
                await Runner.run(agent, "hi", run_config=run_config)
        _assert_failed(client, exporter, "OutputGuardrailTripwireTriggered")

    async def test_a_run_config_input_tripwire_is_an_error(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents import GuardrailFunctionOutput, input_guardrail
        from agents.exceptions import InputGuardrailTripwireTriggered

        @input_guardrail
        async def no(ctx: Any, agent: Any, input: Any) -> Any:
            await asyncio.sleep(0.01)
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        provider.delay = 1
        _CURRENT[0] = provider
        with pytest.raises(InputGuardrailTripwireTriggered):
            await Runner.run(
                agent,
                "hi",
                run_config=RunConfig(
                    model_provider=provider,
                    tracing_disabled=True,
                    input_guardrails=[no],
                ),
            )
        _assert_failed(client, exporter, "InputGuardrailTripwireTriggered")

    async def test_tracing_on_or_off_reads_the_same(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents.exceptions import MaxTurnsExceeded

        client = _client(_variation())
        agent = await _resolve()
        provider = ScriptedProvider()
        _CURRENT[0] = provider
        with pytest.raises(MaxTurnsExceeded):
            await Runner.run(
                agent,
                "use the tool",
                run_config=RunConfig(model_provider=provider, tracing_disabled=False),
                max_turns=1,
            )
        _assert_failed(client, exporter, "MaxTurnsExceeded")

    async def test_an_exception_the_app_is_handling_is_not_the_runs(self) -> None:
        client = _client(_variation())
        agent = await _resolve()
        try:
            raise RuntimeError("the app's own")
        except RuntimeError:
            result = await Runner.run(
                agent, "hi", run_config=_run_config(ScriptedProvider())
            )
        assert result.final_output == "the answer"
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names


class TestReviewFindings:
    async def test_a_run_inside_an_earlier_agents_error_handler_succeeds(self) -> None:
        """An earlier Agents error the app is still handling passed through the
        ``agents`` package too; it is not this run's error."""
        from agents.exceptions import MaxTurnsExceeded

        client = _client(_variation())
        agent = await _resolve()
        try:
            await Runner.run(
                agent,
                "use the tool",
                run_config=_run_config(ScriptedProvider()),
                max_turns=1,
            )
        except MaxTurnsExceeded:
            result = await Runner.run(
                agent, "hi", run_config=_run_config(ScriptedProvider())
            )
        assert result.final_output == "the answer"
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert names.count("$ld:ai:generation:success") == 1

    async def test_a_caller_cancelling_an_output_guardrail_is_cancelled(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents import GuardrailFunctionOutput, output_guardrail

        started = asyncio.Event()

        @output_guardrail
        async def slow(ctx: Any, agent: Any, output: Any) -> Any:
            started.set()
            await asyncio.sleep(10)
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

        client = _client(_variation())
        agent = await _resolve(_code_agent(output_guardrails=[slow]))
        task = asyncio.create_task(
            Runner.run(agent, "hi", run_config=_run_config(ScriptedProvider()))
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        root = _assert_failed(client, exporter, "cancelled")
        assert root.attributes["launchdarkly.run.cancelled"] is True

    async def test_a_guardrail_cancelled_by_another_tripwire_is_a_tripwire(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from agents import GuardrailFunctionOutput, output_guardrail
        from agents.exceptions import OutputGuardrailTripwireTriggered

        @output_guardrail
        async def slow(ctx: Any, agent: Any, output: Any) -> Any:
            await asyncio.sleep(10)
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

        @output_guardrail
        def trips(ctx: Any, agent: Any, output: Any) -> Any:
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

        client = _client(_variation())
        agent = await _resolve(_code_agent(output_guardrails=[slow]))
        provider = ScriptedProvider()
        _CURRENT[0] = provider
        with pytest.raises(OutputGuardrailTripwireTriggered):
            await Runner.run(
                agent,
                "hi",
                run_config=RunConfig(
                    model_provider=provider,
                    tracing_disabled=True,
                    output_guardrails=[trips],
                ),
            )
        _assert_failed(client, exporter, "OutputGuardrailTripwireTriggered")

    async def _handoff_run(
        self,
        monkeypatch: pytest.MonkeyPatch,
        run: Any,
        **resolve: Any,
    ) -> tuple[list[Any], float]:
        """A copy that hands off to an agent whose 50 ms call also drops every
        reference to the copy and collects it (the copy released mid-run), with the
        ``Runner.run`` task span hidden. Returns the shadow calls and the time the
        call returned."""
        holder, calls, run_config = await self._handoff_setup(monkeypatch, **resolve)
        await run(holder[0], "hi", run_config=run_config)
        return calls, time.monotonic()

    async def _handoff_setup(
        self, monkeypatch: pytest.MonkeyPatch, **resolve: Any
    ) -> tuple[list[Any], list[Any], Any]:
        """The copy of :meth:`_handoff_run` in a one-item list, the shadow calls,
        and the run config to run it with."""
        from launchdarkly_ai_openai_agents import runner_spans

        monkeypatch.setattr(runner_spans, "_task_span_above", lambda span: None)
        _client(_shadowed_variation())
        calls: list[Any] = []
        provider = ScriptedProvider()
        other = Agent(name="b", instructions="B", model="fake-slow")
        holder = [
            await _resolve(
                _code_agent(handoffs=[other]),
                handlers=[_shadow_handler(calls)],
                **resolve,
            )
        ]
        original = provider.script

        def script(model: str, input: Any) -> list[Any]:
            if model == "fake-code":
                self.handed_off_at = time.monotonic()
                return [_message("handing off"), _call("transfer_to_b", call_id="h1")]
            holder.clear()
            gc.collect()
            return original(model, input)

        provider.script = script  # type: ignore[method-assign]
        provider.delay = 0.05
        return holder, calls, _run_config(provider)

    async def test_a_wrapped_runner_call_holds_shadows_until_it_returns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No task span, a handoff, and the copy released mid-run: nothing starts
        before ``Runner.run`` returns, and the shadow starts once it has."""
        calls, returned = await self._handoff_run(monkeypatch, Runner.run)
        assert calls == []
        await _settle()
        assert len(calls) == 1 and calls[0][0] >= returned

    async def test_a_streamed_call_holds_shadows_until_its_stream_completes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``Runner.run_streamed`` does not call ``Runner.run``, and is wrapped on
        its own. The app reads the stream slowly, so the run loop ends well before
        the stream does: the shadow starts only once the stream has completed."""
        finished: list[float] = []

        async def run(agent: Any, input: Any, **kwargs: Any) -> None:
            result = Runner.run_streamed(agent, input, **kwargs)
            async for _event in result.stream_events():
                await asyncio.sleep(0.01)
            assert result.run_loop_task is not None and result.run_loop_task.done()
            finished.append(time.monotonic())

        calls, _ = await self._handoff_run(monkeypatch, run, run_timeout_seconds=30.0)
        assert calls == []
        await _settle()
        assert len(calls) == 1 and calls[0][0] >= finished[0]
        assert calls[0][0] - finished[0] < 1.0

    async def test_an_unread_streamed_call_settles_when_its_run_loop_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def run(agent: Any, input: Any, **kwargs: Any) -> None:
            result = Runner.run_streamed(agent, input, **kwargs)
            assert result.run_loop_task is not None
            await asyncio.wait([result.run_loop_task])

        calls, returned = await self._handoff_run(
            monkeypatch, run, run_timeout_seconds=30.0
        )
        await _settle()
        assert len(calls) == 1 and calls[0][0] - returned < 1.0

    async def test_a_slow_reader_is_not_cut_short_by_the_abandonment_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each read starts the wait again: a stream read for longer than
        ``run_timeout_seconds`` after its run loop ended, with shorter gaps, still
        holds the shadow until it completes."""
        finished: list[float] = []

        async def run(agent: Any, input: Any, **kwargs: Any) -> None:
            result = Runner.run_streamed(agent, input, **kwargs)
            assert result.run_loop_task is not None
            stream = result.stream_events()
            await stream.__anext__()  # reading when the run loop ends
            await asyncio.wait([result.run_loop_task])
            started = time.monotonic()
            async for _event in stream:
                await asyncio.sleep(0.05)
            finished.append(time.monotonic())
            assert finished[0] - started > 0.15

        calls, _ = await self._handoff_run(monkeypatch, run, run_timeout_seconds=0.1)
        await _settle()
        assert len(calls) == 1 and calls[0][0] >= finished[0]

    async def test_an_abandoned_stream_settles_after_run_timeout_seconds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The app reads one event and stops without closing the stream: once the
        run loop has finished, the call settles ``run_timeout_seconds`` later, so
        the shadow is not held for good."""
        streams: list[Any] = []

        async def run(agent: Any, input: Any, **kwargs: Any) -> None:
            result = Runner.run_streamed(agent, input, **kwargs)
            stream = result.stream_events()
            streams.append(stream)  # kept open, never closed
            await stream.__anext__()
            assert result.run_loop_task is not None
            await asyncio.wait([result.run_loop_task])

        calls, returned = await self._handoff_run(
            monkeypatch, run, run_timeout_seconds=0.2
        )
        await asyncio.sleep(0.1)
        assert calls == []
        await asyncio.sleep(0.3)
        await _settle()
        assert len(calls) == 1 and calls[0][0] - returned >= 0.15

    def test_a_run_sync_call_holds_shadows_until_it_returns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``Runner.run_sync`` does not call ``Runner.run``, and is wrapped on its
        own: nothing starts before it returns, and the shadow starts the next time
        the loop runs, not at ``run_timeout_seconds``."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            holder, calls, run_config = loop.run_until_complete(
                self._handoff_setup(monkeypatch, run_timeout_seconds=30.0)
            )
            Runner.run_sync(holder[0], "hi", run_config=run_config)
            returned = time.monotonic()
            assert calls == []
            loop.run_until_complete(_settle())
            assert len(calls) == 1
            assert returned <= calls[0][0] < returned + 1.0
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    def test_a_run_sync_whose_loop_never_runs_again_starts_on_the_sdks_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """After ``Runner.run_sync`` returns, nothing runs the default loop again:
        the shadow starts on the SDK's own loop once ``run_timeout_seconds`` has
        passed from the return, and not before."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            holder, calls, run_config = loop.run_until_complete(
                self._handoff_setup(monkeypatch, run_timeout_seconds=2.0)
            )
            Runner.run_sync(holder[0], "hi", run_config=run_config)
            returned = time.monotonic()
            time.sleep(1.0)
            assert calls == []
            deadline = time.monotonic() + 5
            while not calls and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(calls) == 1
            assert calls[0][0] - returned >= 1.99
            # The loop running later does not start it a second time.
            loop.run_until_complete(_settle())
            assert len(calls) == 1
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    def test_shutdown_drops_a_run_syncs_pending_sdk_loop_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            holder, calls, run_config = loop.run_until_complete(
                self._handoff_setup(monkeypatch, run_timeout_seconds=1.5)
            )
            Runner.run_sync(holder[0], "hi", run_config=run_config)
            # Another thread's loop runs shutdown(), so the run's loop stays idle.
            worker = threading.Thread(target=lambda: asyncio.run(shutdown()))
            worker.start()
            worker.join()
            time.sleep(2.0)
            assert calls == []
            # The run's own task was cancelled too: running the loop starts nothing.
            loop.run_until_complete(_settle())
            assert calls == []
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    async def test_an_unwrapped_runner_holds_shadows_until_the_run_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An ``AgentRunner`` the app drives itself is not wrapped, and with the
        task span hidden nothing says when it returned: the shadow waits for
        ``run_timeout_seconds``, never less."""
        from agents.run import AgentRunner

        calls, returned = await self._handoff_run(
            monkeypatch, AgentRunner().run, run_timeout_seconds=1.0
        )
        await asyncio.sleep(0.1)
        assert calls == []
        await _settle()
        # The bound runs from the copy's success, at the handoff.
        assert len(calls) == 1 and calls[0][0] - self.handed_off_at >= 0.99
        assert calls[0][0] > returned


# ─── the Runner's own provider ───────────────────────────────────────


class TestRunnerProviderRouting:
    async def test_a_string_model_still_goes_through_the_runners_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The app's Runner has its own provider and resolve_openai_agent is not told about it."""
        from agents.models.multi_provider import MultiProvider

        _client(_variation("code"))
        used_by_app: list[str] = []

        class AppProvider(ScriptedProvider):
            def get_model(self, model_name: str | None) -> Model:
                used_by_app.append(model_name or "")
                return super().get_model(model_name)

        def default_provider(self: Any, model_name: str | None) -> Model:
            raise AssertionError(
                "the code-owned linked run went through the SDK's default provider "
                "instead of the Runner's"
            )

        monkeypatch.setattr(MultiProvider, "get_model", default_provider)
        agent = await resolve_openai_agent(
            _code_agent(tools=[]),  # a string model, as most apps write it
            key=KEY,
            context=CONTEXT,
            linked_variation="code",
        )
        app = AppProvider()
        _CURRENT[0] = app
        await Runner.run(
            agent, "hi", run_config=RunConfig(model_provider=app, tracing_disabled=True)
        )
        assert used_by_app == ["fake-code"]

    async def test_each_run_uses_its_own_runners_provider(self) -> None:
        client = _client(_variation("code"))
        agent = await resolve_openai_agent(
            _code_agent(tools=[]), key=KEY, context=CONTEXT, linked_variation="code"
        )
        first, second = ScriptedProvider(), ScriptedProvider()
        for provider in (first, second):
            await Runner.run(
                agent,
                "hi",
                run_config=RunConfig(model_provider=provider, tracing_disabled=True),
            )
        await _settle()
        assert len(first.calls) == 1 and len(second.calls) == 1
        assert _names(client).count("$ld:ai:generation:success") == 2

    async def test_a_wrapped_runner_provider_reports_a_failed_call_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        from launchdarkly_ai_openai_agents import wrap_model_provider

        client = _client(_variation("code"))
        agent = await resolve_openai_agent(
            _code_agent(tools=[]), key=KEY, context=CONTEXT, linked_variation="code"
        )
        provider = ScriptedProvider()
        provider.failures = [_http_error("InternalServerError", 500)]
        import openai

        with pytest.raises(openai.InternalServerError):
            await Runner.run(
                agent,
                "hi",
                run_config=RunConfig(
                    model_provider=wrap_model_provider(provider), tracing_disabled=True
                ),
            )
        await _settle()
        assert len(_by_name(exporter.get_finished_spans(), "chat")) == 1
        _assert_failed(client, exporter, "InternalServerError")

    async def test_an_explicit_model_provider_still_wins(self) -> None:
        _client(_variation("code"))
        mine, runners = ScriptedProvider(), ScriptedProvider()
        agent = await resolve_openai_agent(
            _code_agent(tools=[]),
            key=KEY,
            context=CONTEXT,
            linked_variation="code",
            model_provider=mine,
        )
        await Runner.run(
            agent,
            "hi",
            run_config=RunConfig(model_provider=runners, tracing_disabled=True),
        )
        assert len(mine.calls) == 1 and runners.calls == []

    def test_the_default_timeouts(self) -> None:
        import inspect

        parameters = inspect.signature(resolve_openai_agent).parameters
        assert parameters["run_timeout_seconds"].default == 600.0
        assert parameters["shadow_timeout_seconds"].default == 30.0


class TestWrappedRunnerHoldsJudges:
    async def test_shadows_wait_for_the_runner_past_run_timeout_seconds(self) -> None:
        """After a handoff away, the Runner goes on for longer than
        ``run_timeout_seconds``: inside a wrapped ``Runner.run`` the shadow still
        waits for that call to return."""
        _client(_shadowed_variation())
        shadowed: list[Any] = []
        provider = ScriptedProvider()
        other = Agent(name="b", instructions="B", model="fake-slow")
        agent = await _resolve(
            _code_agent(handoffs=[other]),
            handlers=[_shadow_handler(shadowed)],
            run_timeout_seconds=0.05,
        )
        original = provider.script

        def script(model: str, input: Any) -> list[Any]:
            if model == "fake-code":
                return [_call("transfer_to_b", call_id="h1")]
            return original(model, input)

        async def slow_other(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0.3)

        provider.script = script  # type: ignore[method-assign]
        base = provider.get_model

        def get_model(name: str | None) -> Model:
            model = base(name)
            if name == "fake-slow":
                inner = model.get_response

                async def get_response(*args: Any, **kwargs: Any) -> Any:
                    await asyncio.sleep(0.3)
                    return await inner(*args, **kwargs)

                model.get_response = get_response  # type: ignore[method-assign]
            return model

        provider.get_model = get_model  # type: ignore[method-assign]
        await Runner.run(agent, "the question", run_config=_run_config(provider))
        returned = time.monotonic()
        await _settle()
        assert len(shadowed) == 1 and shadowed[0][0] >= returned


class TestToolCancellation:
    async def test_a_tool_that_raises_a_cancellation_is_cancelled(
        self, exporter: InMemorySpanExporter
    ) -> None:
        @function_tool(name_override="add")
        async def cancelling(a: int, b: int) -> int:
            """Add two numbers."""
            raise asyncio.CancelledError()

        client = _client(_variation())
        agent = await _resolve(_code_agent(tools=[cancelling]))
        # The Runner answers a tool's own cancellation through its failure
        # function, and the run goes on.
        result = await Runner.run(
            agent, "use the tool", run_config=_run_config(ScriptedProvider())
        )
        await _settle()
        assert result.final_output == "the answer"
        assert _names(client).count("$ld:ai:generation:success") == 1
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.status.status_code == StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
