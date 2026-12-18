"""Tests for ``resolve_langchain_prompt`` (code-defined prompts).

Runs go through a real ``langchain.agents.create_agent`` graph with a fake chat model,
so the callbacks under test are the ones LangChain really calls.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_langchain_agents import (
    LangChainResolvedPrompt,
    resolve_langchain_prompt,
)
from launchdarkly_ai_server import ProviderHandler
from launchdarkly_ai_server import code_defined as core
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage

CONTEXT = {"kind": "user", "key": "u1"}
KEY = "lc-prompt"
FALLTHROUGH = {"kind": "FALLTHROUGH"}
CODE_PROMPT = "You are the code's helper."
BOOKKEEPING = {"$ld:ai:sdk:usage", "$ld:ai:sdk:info"}


class FakeModel(BaseChatModel):
    """Calls ``add`` when asked about a tool and answers otherwise; fails on demand."""

    model_name: str = "fake-code-model"
    fail: bool = False
    delay: float = 0.0

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def _agenerate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        from langchain_core.outputs import ChatGeneration, ChatResult

        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("model down")
        last = messages[-1]
        usage = {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14}
        if last.type == "human" and "tool" in str(last.content):
            reply = AIMessage(
                content="",
                tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "c1"}],
                usage_metadata=usage,
            )
        else:
            reply = AIMessage(content="the answer", usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @property
    def _llm_type(self) -> str:
        return "fake"


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _variation(
    key: str = "code",
    *,
    instructions: str = CODE_PROMPT,
    model: str = "fake-code-model",
    provider: str = "OpenAI",
    enabled: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "_ldMeta": {
            "enabled": enabled,
            "variationKey": key,
            "version": 4,
            "mode": "agent",
        },
        "model": {"name": model, "parameters": extra.pop("parameters", {})},
        "provider": {"name": provider},
        "instructions": instructions,
        **extra,
    }


def _client(
    value: Any, reason: Any = FALLTHROUGH, variations: dict[str, Any] | None = None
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
    return [n for n, _, _ in _events(client)]


@pytest.fixture(autouse=True)
def _reset(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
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


def _by_name(spans: tuple[ReadableSpan, ...], prefix: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name.startswith(prefix)]


async def _settle() -> None:
    await core._wait_for_background_for_testing()


async def _resolve(
    prompt: Any = CODE_PROMPT, model: Any = None, **kwargs: Any
) -> LangChainResolvedPrompt:
    kwargs.setdefault("key", KEY)
    kwargs.setdefault("context", CONTEXT)
    kwargs.setdefault("linked_variation", "code")
    return await resolve_langchain_prompt(prompt, model=model, **kwargs)


async def _run(resolved: LangChainResolvedPrompt, text: str) -> Any:
    agent = create_agent(resolved.model, [add], system_prompt=resolved.prompt)
    return await agent.ainvoke(
        {"messages": [HumanMessage(text)]}, config={"callbacks": resolved.callbacks}
    )


class TestRows:
    async def test_linked_returns_the_codes_prompt_and_model(self) -> None:
        _client(_variation("code", instructions="older"))
        model = FakeModel()
        result = await _resolve(model=model)
        assert result.source == "linked" and result.variation_key == "code"
        assert result.prompt is CODE_PROMPT and result.model is model
        assert len(result.callbacks) == 1

    async def test_empty_instructions_with_messages_runs_the_messages(self) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": "From messages."}],
            )
        )
        result = await _resolve(model=FakeModel())
        assert result.prompt == "From messages."

    async def test_an_empty_system_message_defines_an_empty_prompt(self) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": ""}],
            )
        )
        result = await _resolve(model=FakeModel())
        assert result.prompt == ""

    async def test_only_non_system_messages_keep_the_codes_prompt(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                model="gpt-4o-mini",
                messages=[
                    {"role": "user", "content": "An example."},
                    {"role": "assistant", "content": "An answer."},
                ],
            )
        )
        with caplog.at_level(logging.WARNING):
            result = await _resolve(model=FakeModel())
            await _resolve(model=FakeModel())
        assert result.prompt is CODE_PROMPT
        dropped = [r for r in caplog.records if "non-system messages" in r.message]
        assert len(dropped) == 1

    async def test_empty_instructions_and_no_messages_keeps_the_codes_prompt(
        self,
    ) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                model="gpt-4o-mini",
                classifiers=[{"key": "c", "type": "label"}],
            )
        )
        result = await _resolve(model=FakeModel())
        assert result.prompt is CODE_PROMPT

    async def test_another_variation_builds_its_model_and_renders_its_prompt(
        self,
    ) -> None:
        _client(
            _variation(
                "b",
                instructions="Hi {{ldContext.key}} {{x}}",
                model="gpt-4o-mini",
                parameters={"temperature": 0.25},
            )
        )
        model = FakeModel()
        result = await _resolve(model=model, variables={"x": "!"})
        assert result.source == "variation"
        assert result.prompt == "Hi u1 !"
        assert result.model is not model
        assert result.model.model_name == "gpt-4o-mini"
        assert result.model.temperature == 0.25
        assert model.model_name == "fake-code-model"

    async def test_message_list_shape_is_kept(self) -> None:
        _client(_variation("b", instructions="Served."))
        prompt = [{"role": "system", "content": "code"}]
        result = await _resolve(prompt=prompt, model=FakeModel())
        assert result.prompt == [{"role": "system", "content": "Served."}]
        assert prompt == [{"role": "system", "content": "code"}]

    async def test_variation_tools_are_not_applied_and_warn_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(
            _variation(
                "b", tools={"t": {"name": "t", "type": "function", "parameters": {}}}
            )
        )
        with caplog.at_level(logging.WARNING):
            await _resolve(model=FakeModel())
            await _resolve(model=FakeModel())
        assert len([r for r in caplog.records if "tools" in r.message]) == 1

    @pytest.mark.parametrize(
        ("value", "reason", "level"),
        [
            (_variation(enabled=False), FALLTHROUGH, logging.INFO),
            (None, {"kind": "OFF"}, logging.INFO),
            (None, FALLTHROUGH, logging.WARNING),
            ({"_ldMeta": {"enabled": True}, "model": 1}, FALLTHROUGH, logging.WARNING),
            (_variation("b", provider="NoSuchProvider"), FALLTHROUGH, logging.WARNING),
        ],
    )
    async def test_fallback_rows(
        self, value: Any, reason: Any, level: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client(value, reason)
        model = FakeModel()
        with caplog.at_level(logging.DEBUG):
            result = await _resolve(model=model)
            await _resolve(model=model)
        assert result.source == "fallback"
        assert result.prompt is CODE_PROMPT and result.model is model
        assert result.callbacks == []
        records = [r for r in caplog.records if r.name.startswith("launchdarkly_ai")]
        assert [r.levelno for r in records] == [level]
        await _run(result, "hi")
        assert _names(client) == []

    async def test_unreachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LD_SDK_KEY", raising=False)
        assert (await _resolve(model=FakeModel())).source == "fallback"

    async def test_empty_linked_variation_raises(self) -> None:
        _client(_variation())
        with pytest.raises(ValueError):
            await _resolve(linked_variation="")


class TestTracking:
    async def test_one_tool_run(self, exporter: InMemorySpanExporter) -> None:
        client = _client(_variation("code", instructions="drifted"))
        resolved = await _resolve(model=FakeModel())
        result = await _run(resolved, "use the tool")
        await _settle()
        assert result["messages"][-1].content == "the answer"
        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        chats = _by_name(spans, "chat ")
        (tool_span,) = _by_name(spans, "execute_tool")
        assert len(chats) == 2
        assert chats[0].name == "chat fake-code-model"
        for child in [*chats, tool_span]:
            assert (
                child.parent is not None
                and child.parent.span_id == root.context.span_id
            )
        assert root.attributes["launchdarkly.code.drift"] is True
        assert root.attributes["gen_ai.system"] == "langchain"
        assert root.status.status_code == StatusCode.OK
        events = _events(client)
        assert {d["runId"] for _, d, _ in events} == {
            root.attributes["launchdarkly.run.id"]
        }
        tokens = {n: v for n, _, v in events if n.startswith("$ld:ai:tokens")}
        assert tokens == {
            "$ld:ai:tokens:input": 20,
            "$ld:ai:tokens:output": 8,
            "$ld:ai:tokens:total": 28,
        }
        assert [d["toolKey"] for n, d, _ in events if n == "$ld:ai:tool_call"] == [
            "add"
        ]

    async def test_a_failed_run_is_tracked_exactly(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        resolved = await _resolve(model=FakeModel(fail=True))
        with pytest.raises(RuntimeError, match="model down"):
            await _run(resolved, "hi")
        assert _names(client).count("$ld:ai:generation:error") == 1
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.status.status_code == StatusCode.ERROR

    async def test_a_bare_model_call_is_one_run(self) -> None:
        client = _client(_variation())
        resolved = await _resolve(model=FakeModel())
        await resolved.model.ainvoke(
            [SystemMessage(resolved.prompt), HumanMessage("hi")],
            config={"callbacks": resolved.callbacks},
        )
        await _settle()
        assert _names(client).count("$ld:ai:generation:success") == 1

    async def test_two_runs_and_concurrent_runs(self) -> None:
        client = _client(_variation())
        resolved = await _resolve(model=FakeModel())
        await asyncio.gather(_run(resolved, "use the tool"), _run(resolved, "plain"))
        await _run(resolved, "again")
        await _settle()
        by_run: dict[str, list[str]] = {}
        for name, data, _ in _events(client):
            by_run.setdefault(data["runId"], []).append(name)
        assert len(by_run) == 3
        assert sum("$ld:ai:tool_call" in names for names in by_run.values()) == 1
        assert all(
            names.count("$ld:ai:generation:success") == 1 for names in by_run.values()
        )

    async def test_tracking_that_throws_never_fails_the_run(self) -> None:
        client = _client(_variation())
        resolved = await _resolve(model=FakeModel())
        client.track.side_effect = RuntimeError("broken")
        result = await _run(resolved, "use the tool")
        assert result["messages"][-1].content == "the answer"

    @pytest.mark.parametrize("capture", [True, False])
    async def test_content_capture(
        self, capture: bool, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation())
        await _run(await _resolve(model=FakeModel(), capture_content=capture), "hi")
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert ("gen_ai.input.messages" in (root.attributes or {})) is capture
        assert ("gen_ai.output.messages" in (root.attributes or {})) is capture


JUDGE = {
    "_ldMeta": {"enabled": True, "variationKey": "j", "version": 1, "mode": "judge"},
    "model": {"name": "judge-model"},
    "provider": {"name": "JudgeProvider"},
    "messages": [{"role": "system", "content": "Grade {{message_history}}"}],
    "evaluationMetricKey": "$ld:ai:judge:quality",
}


def _recording(
    provider: str, mode: str, output: str, calls: list[Any]
) -> ProviderHandler:
    async def fn(config: Any, user_input: Any, *args: Any) -> dict[str, Any]:
        calls.append(user_input)
        return {"output": output, "usage": {}}

    return ProviderHandler(fn=fn, provides_for=(provider, mode))


class TestJudgesAndShadows:
    async def test_judges_run_after_the_run(self) -> None:
        client = _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        calls: list[Any] = []
        handler = _recording(
            "JudgeProvider",
            "messages",
            json.dumps({"score": 1, "reasoning": "ok"}),
            calls,
        )
        await _run(await _resolve(model=FakeModel(), handlers=[handler]), "hi")
        assert calls == []
        await _settle()
        assert calls == ["the answer"]
        assert "$ld:ai:judge:quality" in _names(client)

    async def test_deferred_judges(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        tasks: list[Any] = []
        await _run(
            await _resolve(
                model=FakeModel(), skip_judges=True, on_judge_task=tasks.append
            ),
            "hi",
        )
        await _settle()
        assert len(tasks) == 1 and tasks[0].actual_output == "the answer"

    async def test_shadows_run_after_the_run(self) -> None:
        value = _variation()
        value["shadowConfiguration"] = {
            "shadows": {
                "fallthrough": [
                    {
                        "id": "s",
                        "variationKey": "b",
                        "samplingRate": 1,
                        "endsAt": int(time.time() * 1000) + 60_000,
                    }
                ]
            },
            "variations": {"b": _variation("b", provider="ShadowProvider")},
        }
        client = _client(value)
        calls: list[Any] = []
        tasks: list[Any] = []
        handler = _recording("ShadowProvider", "agent", "s", calls)
        await _run(
            await _resolve(model=FakeModel(), handlers=[handler]), "the question"
        )
        await _settle()
        assert calls == ["the question"]
        assert "$ld:ai-shadow:generation:success" in _names(client)
        await _run(
            await _resolve(
                model=FakeModel(),
                handlers=[handler],
                skip_shadows=True,
                on_shadow_task=tasks.append,
            ),
            "q2",
        )
        await _settle()
        assert len(tasks) == 1 and calls == ["the question"]

    async def test_skip_shadows_needs_no_handlers_beside_the_packages_own(
        self,
    ) -> None:
        value = _variation()
        value["shadowConfiguration"] = {
            "shadows": {
                "fallthrough": [
                    {
                        "id": "s",
                        "variationKey": "b",
                        "samplingRate": 1,
                        "endsAt": int(time.time() * 1000) + 60_000,
                    }
                ]
            },
            "variations": {"b": _variation("b", provider="ShadowProvider")},
        }
        _client(value)
        tasks: list[Any] = []
        await _run(
            await _resolve(
                model=FakeModel(), skip_shadows=True, on_shadow_task=tasks.append
            ),
            "q",
        )
        await _settle()
        assert len(tasks) == 1

    async def test_a_failed_run_runs_no_judge_or_shadow(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        calls: list[Any] = []
        handler = _recording("JudgeProvider", "messages", "{}", calls)
        with pytest.raises(RuntimeError):
            await _run(
                await _resolve(model=FakeModel(fail=True), handlers=[handler]), "hi"
            )
        await _settle()
        assert calls == []


async def test_usage_reported_once() -> None:
    client = _client(_variation())
    resolved = await _resolve(model=FakeModel())
    await _resolve(model=FakeModel())
    await _run(resolved, "hi")
    await _settle()
    helpers = [
        c[0][2].get("helper")
        for c in client.track.call_args_list
        if c[0][0] == "$ld:ai:sdk:usage"
    ]
    assert helpers == ["langchain-agents.resolveLangChainPrompt"]


def test_result_is_frozen() -> None:
    result = LangChainResolvedPrompt(prompt="p", model=None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.prompt = "x"  # type: ignore[misc]


class TestOwnership:
    async def test_detached_linked_variation_builds_launchdarklys_content(self) -> None:
        value = _variation(
            "code", instructions="LD {{ldContext.key}}", model="gpt-4o-mini"
        )
        value["_ldMeta"]["managedInCode"] = False
        client = _client(value)
        model = FakeModel()
        result = await _resolve(model=model)
        assert (result.source, result.variation_key, result.prompt) == (
            "variation",
            "code",
            "LD u1",
        )
        assert result.model is not model and result.model.model_name == "gpt-4o-mini"
        assert result.callbacks
        result = dataclasses.replace(result, model=FakeModel())
        await _run(result, "hi")
        await _settle()
        assert {d["variationKey"] for _, d, _ in _events(client)} == {"code"}

    @pytest.mark.parametrize("managed_in_code", [True, "missing", "false", 0, None])
    async def test_code_owned_linked_variation_keeps_the_codes_values(
        self, managed_in_code: Any
    ) -> None:
        value = _variation("code", instructions="LD copy")
        if managed_in_code != "missing":
            value["_ldMeta"]["managedInCode"] = managed_in_code
        _client(value)
        model = FakeModel()
        result = await _resolve(model=model)
        assert (
            result.source == "linked"
            and result.prompt is CODE_PROMPT
            and result.model is model
        )

    async def test_detached_with_an_unbuildable_provider_falls_back(self) -> None:
        value = _variation("code", provider="NoSuchProvider")
        value["_ldMeta"]["managedInCode"] = False
        _client(value)
        model = FakeModel()
        result = await _resolve(model=model)
        assert (
            result.source == "fallback"
            and result.model is model
            and result.callbacks == []
        )


class TestRunTimeout:
    async def test_a_model_call_still_in_flight_is_not_reported_as_failed(
        self,
    ) -> None:
        """LangChain reports every run's end, so ``run_timeout_seconds`` never ends
        a run whose model call is still working."""
        client = _client(_variation())
        resolved = await _resolve(model=FakeModel(delay=0.5), run_timeout_seconds=0.2)
        pending = asyncio.ensure_future(_run(resolved, "hi"))
        await asyncio.sleep(0.35)
        assert "$ld:ai:generation:error" not in _names(client)
        result = await pending
        await _settle()
        assert result["messages"][-1].content == "the answer"
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names

    def test_the_default_timeouts(self) -> None:
        import inspect

        parameters = inspect.signature(resolve_langchain_prompt).parameters
        assert parameters["run_timeout_seconds"].default == 600.0
        assert parameters["shadow_timeout_seconds"].default == 30.0


class TestOwnershipFlipsAndClientFailures:
    async def test_ownership_flips_between_two_calls(self) -> None:
        owned = _variation("code", instructions="LD copy", model="gpt-4o-mini")
        model = FakeModel()
        _client(owned)
        first = await _resolve(model=model)
        detached = {**owned, "_ldMeta": {**owned["_ldMeta"], "managedInCode": False}}
        _client(detached)
        second = await _resolve(model=model)
        _client(owned)
        third = await _resolve(model=model)
        assert (first.source, first.prompt) == ("linked", CODE_PROMPT)
        assert (second.source, second.prompt) == ("variation", "LD copy")
        assert (third.source, third.prompt) == ("linked", CODE_PROMPT)

    async def test_client_whose_every_method_throws_never_raises(self) -> None:
        client = _client(_variation())
        client.variation_detail = AsyncMock(side_effect=RuntimeError("down"))
        client.variation = AsyncMock(side_effect=RuntimeError("down"))
        client.track.side_effect = RuntimeError("down")
        model = FakeModel()
        result = await _resolve(model=model)
        assert result.source == "fallback" and result.model is model
        assert (await _run(result, "hi"))["messages"][-1].content == "the answer"
