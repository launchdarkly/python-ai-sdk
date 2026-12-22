"""Tests for the core prompt form, ``resolve_prompt`` (code-defined prompts)."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import logging
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_server import (
    ProviderHandler,
    ResolvedPrompt,
    SDKOptions,
    configure,
    resolve_prompt,
    shutdown,
)
from launchdarkly_ai_server import code_defined as core
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage

CONTEXT = {"kind": "user", "key": "u1"}
KEY = "prompt-config"
FALLTHROUGH = {"kind": "FALLTHROUGH"}
CODE_PROMPT = "You are the code's prompt."
BOOKKEEPING = {"$ld:ai:sdk:usage", "$ld:ai:sdk:info"}


def _variation(
    key: str = "code",
    *,
    instructions: str | None = CODE_PROMPT,
    model: str = "gpt-4o",
    provider: str = "OpenAI",
    enabled: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "_ldMeta": {
            "enabled": enabled,
            "variationKey": key,
            "version": 5,
            "mode": "completion",
        },
        "model": {"name": model, "parameters": extra.pop("parameters", {})},
        "provider": {"name": provider},
        **extra,
    }
    if instructions is not None:
        value["instructions"] = instructions
    return value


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


def _by_name(spans: tuple[ReadableSpan, ...], prefix: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name.startswith(prefix)]


async def _settle() -> None:
    await core._wait_for_background_for_testing()


async def _resolve(prompt: Any = CODE_PROMPT, **kwargs: Any) -> ResolvedPrompt:
    kwargs.setdefault("key", KEY)
    kwargs.setdefault("context", CONTEXT)
    kwargs.setdefault("linked_variation", "code")
    kwargs.setdefault("model", "gpt-4o")
    kwargs.setdefault("provider", "OpenAI")
    return await resolve_prompt(prompt, **kwargs)


def _chat_completion(text: str = "hello") -> Any:
    return SimpleNamespace(
        model="gpt-4o-2024",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4),
    )


class TestRows:
    async def test_linked_returns_the_codes_values(self) -> None:
        _client(_variation("code", instructions="older"))
        params = {"temperature": 0.5}
        result = await _resolve(parameters=params)
        assert result.source == "linked" and result.variation_key == "code"
        assert result.prompt is CODE_PROMPT
        assert result.model == "gpt-4o" and result.provider == "OpenAI"
        assert result.parameters == params

    async def test_another_variation_is_returned_with_parameters_merged(self) -> None:
        _client(
            _variation(
                "b",
                instructions="Hi {{ldContext.key}} {{tone}}",
                model="claude-x",
                provider="Anthropic",
                parameters={"temperature": 0.1},
            )
        )
        result = await _resolve(
            parameters={"temperature": 0.9, "top_p": 1}, variables={"tone": "!"}
        )
        assert result.source == "variation"
        assert result.prompt == "Hi u1 !"
        assert (result.model, result.provider) == ("claude-x", "Anthropic")
        assert result.parameters == {"temperature": 0.1, "top_p": 1}

    async def test_message_lists_convert_both_ways(self) -> None:
        _client(_variation("b", instructions="Served."))
        prompt = [
            {"role": "system", "content": "code"},
            {"role": "user", "content": "q"},
        ]
        before = copy.deepcopy(prompt)
        result = await _resolve(prompt)
        assert result.prompt == [{"role": "system", "content": "Served."}]
        assert prompt == before

        value = _variation("b", instructions=None)
        value["messages"] = [
            {"role": "system", "content": "A"},
            {"role": "user", "content": "dropped"},
            {"role": "system", "content": "B"},
        ]
        _client(value)
        assert (await _resolve("code")).prompt == "A\nB"

    @pytest.mark.parametrize(
        ("value", "reason", "level"),
        [
            (_variation(enabled=False), FALLTHROUGH, logging.INFO),
            (None, {"kind": "OFF"}, logging.INFO),
            (None, FALLTHROUGH, logging.WARNING),
            ({"_ldMeta": {"enabled": True}, "model": 1}, FALLTHROUGH, logging.WARNING),
        ],
    )
    async def test_fallback_rows(
        self, value: Any, reason: Any, level: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client(value, reason)
        with caplog.at_level(logging.DEBUG):
            result = await _resolve()
            await _resolve()
        assert result.source == "fallback" and result.prompt is CODE_PROMPT
        assert [
            r.levelno for r in caplog.records if r.name.startswith("launchdarkly")
        ] == [level]
        response = _chat_completion()
        assert await result.track(lambda: response) is response
        await _settle()
        assert _names(client) == []

    async def test_unreachable(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.delenv("LD_SDK_KEY", raising=False)
        with caplog.at_level(logging.WARNING):
            assert (await _resolve()).source == "fallback"
        assert any("unreachable" in r.message for r in caplog.records)

    async def test_sdk_failure(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(_variation("b"))
        monkeypatch.setattr(
            core, "_served_instructions", MagicMock(side_effect=RuntimeError("bug"))
        )
        with caplog.at_level(logging.ERROR):
            assert (await _resolve()).source == "fallback"
        assert any(r.levelno == logging.ERROR for r in caplog.records)

    async def test_programming_errors_raise(self) -> None:
        _client(_variation())
        with pytest.raises(ValueError):
            await _resolve(linked_variation="")
        with pytest.raises(ValueError):
            await _resolve(skip_judges=True)
        with pytest.raises(ValueError):
            await _resolve(skip_shadows=True)
        with pytest.raises(ValueError):
            await _resolve(run_timeout_seconds=0)
        with pytest.raises(ValueError, match="shadow_timeout_seconds"):
            await _resolve(shadow_timeout_seconds=float("inf"))


class TestDrift:
    async def test_drift_only_when_different(
        self, exporter: InMemorySpanExporter
    ) -> None:
        for served, expected in ((CODE_PROMPT + "\n", False), ("other", True)):
            exporter.clear()
            _client(_variation("code", instructions=served))
            result = await _resolve()
            assert result.prompt is CODE_PROMPT
            await result.track(_chat_completion)
            (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
            assert (
                bool((root.attributes or {}).get("launchdarkly.code.drift")) is expected
            )


def _stamped(key: str, **kwargs: Any) -> dict[str, Any]:
    """A variation pinned to a model config, whose ``_ldMeta`` stamps its events."""
    value = _variation(key, **kwargs)
    value["_ldMeta"].update(modelKey="gpt-4o-key", modelVersion=2)
    return value


class TestRunModel:
    async def test_a_linked_run_names_the_codes_model_not_the_variations(
        self, exporter: InMemorySpanExporter
    ) -> None:
        # The variation says gpt-4o. The code runs gpt-4o-mini on Anthropic.
        client = _client(_stamped("code"))
        resolved = await _resolve(model="gpt-4o-mini", provider="Anthropic")
        assert resolved.source == "linked"
        await resolved.track(_chat_completion, input="hi")
        await _settle()
        events = _events(client)
        assert {d["modelName"] for _, d, _ in events} == {"gpt-4o-mini"}
        assert {d["providerName"] for _, d, _ in events} == {"Anthropic"}
        # The variation's model-config stamps name a model that did not run.
        for _, data, _ in events:
            assert "modelKey" not in data and "modelVersion" not in data
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["gen_ai.request.model"] == "gpt-4o-mini"
        assert root.attributes["gen_ai.response.model"] == "gpt-4o-mini"

    async def test_a_linked_run_of_the_variations_model_keeps_its_stamps(
        self,
    ) -> None:
        client = _client(_stamped("code"))
        resolved = await _resolve(model="gpt-4o")
        await resolved.track(_chat_completion)
        await _settle()
        for _, data, _ in _events(client):
            assert data["modelName"] == "gpt-4o"
            assert data["modelKey"] == "gpt-4o-key"
            assert data["modelVersion"] == 2

    async def test_another_variation_names_its_own_model(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_stamped("other"))
        resolved = await _resolve(model="gpt-4o-mini", provider="Anthropic")
        assert resolved.source == "variation"
        await resolved.track(_chat_completion)
        await _settle()
        events = _events(client)
        assert {d["modelName"] for _, d, _ in events} == {"gpt-4o"}
        assert {d["providerName"] for _, d, _ in events} == {"OpenAI"}
        assert {d["modelKey"] for _, d, _ in events} == {"gpt-4o-key"}
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["gen_ai.request.model"] == "gpt-4o"


class TestResolveSource:
    """Every event of a resolve run names the path that produced it, so the events
    can be told apart from a ``config()`` run's."""

    async def test_a_linked_run_is_marked_linked(self) -> None:
        client = _client(_variation("code"))
        resolved = await _resolve()
        assert resolved.source == "linked"
        await resolved.track(_chat_completion, input="hi")
        await _settle()
        events = _events(client)
        assert events
        assert {d["resolveSource"] for _, d, _ in events} == {"linked"}

    async def test_another_variation_is_marked_variation(self) -> None:
        client = _client(_variation("other"))
        resolved = await _resolve()
        assert resolved.source == "variation"
        await resolved.track(_chat_completion, input="hi")
        await _settle()
        events = _events(client)
        assert events
        assert {d["resolveSource"] for _, d, _ in events} == {"variation"}

    async def test_a_judge_of_the_run_carries_it_and_a_shadow_does_not(
        self,
    ) -> None:
        value = _shadowed()
        value["judgeConfiguration"] = {"judges": [{"key": "judge", "samplingRate": 1}]}
        client = _client(value, variations={"judge": JUDGE})
        judge = _recording(
            "JudgeProvider",
            "messages",
            json.dumps({"score": 0.5, "reasoning": "r"}),
            [],
        )
        shadow = _recording("ShadowProvider", "messages", "s", [])
        await (await _resolve(handlers=[judge, shadow])).track(
            _chat_completion, input="q"
        )
        await _settle()
        events = _events(client)
        judged = [d for n, d, _ in events if n == "$ld:ai:judge:quality"]
        assert judged and all(d["resolveSource"] == "linked" for d in judged)
        shadowed = [d for n, d, _ in events if n.startswith("$ld:ai-shadow:")]
        assert shadowed and all("resolveSource" not in d for d in shadowed)


class TestTrack:
    @pytest.mark.parametrize(
        ("response", "text", "usage"),
        [
            (_chat_completion("cc"), "cc", (11, 4)),
            (
                SimpleNamespace(
                    output_text="resp",
                    output=[],
                    usage=SimpleNamespace(input_tokens=7, output_tokens=2),
                ),
                "resp",
                (7, 2),
            ),
            (
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="text", text="claude")],
                    usage=SimpleNamespace(
                        input_tokens=3,
                        output_tokens=6,
                        cache_read_input_tokens=10,
                        cache_creation_input_tokens=1,
                    ),
                ),
                "claude",
                (14, 6),
            ),
            (
                {
                    "output": {"message": {"content": [{"text": "bedrock"}]}},
                    "usage": {
                        "inputTokens": 5,
                        "outputTokens": 1,
                        "cacheReadInputTokens": 2,
                    },
                },
                "bedrock",
                (7, 1),
            ),
        ],
    )
    async def test_known_shapes(
        self,
        response: Any,
        text: str,
        usage: tuple[int, int],
        exporter: InMemorySpanExporter,
    ) -> None:
        client = _client(_variation())
        result = await _resolve()
        assert await result.track(lambda: response, input="q") is response
        await _settle()
        tokens = {n: v for n, _, v in _events(client) if n.startswith("$ld:ai:tokens")}
        assert tokens["$ld:ai:tokens:input"] == usage[0]
        assert tokens["$ld:ai:tokens:output"] == usage[1]
        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        (chat,) = _by_name(spans, "chat ")
        assert chat.parent is not None and chat.parent.span_id == root.context.span_id
        assert text in root.attributes["gen_ai.output.messages"]
        assert {d["runId"] for _, d, _ in _events(client)} == {
            root.attributes["launchdarkly.run.id"]
        }

    async def test_langchain_message(self) -> None:
        from langchain_core.messages import AIMessage

        client = _client(_variation())
        message = AIMessage(
            content="lc",
            usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
        )
        await (await _resolve()).track(lambda: message)
        assert ("$ld:ai:tokens:total", 3) in [(n, v) for n, _, v in _events(client)]

    async def test_async_call(self) -> None:
        client = _client(_variation())

        async def call() -> Any:
            return _chat_completion()

        await (await _resolve()).track(call)
        assert "$ld:ai:generation:success" in _names(client)

    async def test_a_raising_call_is_tracked_exactly_and_raised(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())

        def call() -> Any:
            raise ConnectionError("provider down")

        with pytest.raises(ConnectionError, match="provider down"):
            await (await _resolve()).track(call)
        assert _names(client).count("$ld:ai:generation:error") == 1
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.status.status_code == StatusCode.ERROR
        assert root.attributes["error.type"] == "ConnectionError"
        (chat,) = _by_name(exporter.get_finished_spans(), "chat ")
        assert chat.attributes["error.type"] == "ConnectionError"

    async def test_a_provider_status_is_recorded(
        self, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation())

        class ProviderError(Exception):
            status_code = 429

        def call() -> Any:
            raise ProviderError("slow down")

        with pytest.raises(ProviderError):
            await (await _resolve()).track(call)
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["error.type"] == "ProviderError"
        assert root.attributes["http.response.status_code"] == 429

    async def test_a_cancelled_call_is_tracked_as_cancelled_at_once(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        resolved = await _resolve()
        started = asyncio.Event()

        async def call() -> Any:
            started.set()
            await asyncio.sleep(10)

        task = asyncio.create_task(resolved.track(call))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert "$ld:ai:generation:success" not in names
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["error.type"] == "cancelled"

    async def test_each_track_is_its_own_run(self) -> None:
        client = _client(_variation())
        result = await _resolve()
        await result.track(_chat_completion)
        await result.track(_chat_completion)
        runs = {
            d["runId"]
            for n, d, _ in _events(client)
            if n == "$ld:ai:generation:success"
        }
        assert len(runs) == 2

    async def test_tracking_that_throws_never_changes_the_result(self) -> None:
        client = _client(_variation())
        result = await _resolve()
        client.track.side_effect = RuntimeError("broken")
        response = _chat_completion()
        assert await result.track(lambda: response) is response

    async def test_unknown_shape_captures_nothing_and_skips_judges(self) -> None:
        client = _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        calls: list[Any] = []
        result = await _resolve(
            handlers=[_recording("JudgeProvider", "messages", "{}", calls)]
        )
        await result.track(lambda: object())
        await _settle()
        assert calls == []
        assert "$ld:ai:generation:success" in _names(client)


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
    async def test_capture(
        self,
        capture: bool | None,
        default: bool,
        expected: bool,
        exporter: InMemorySpanExporter,
    ) -> None:
        configure(options=SDKOptions(capture_content=default))
        _client(_variation())
        await (await _resolve(capture_content=capture)).track(
            _chat_completion, input="q"
        )
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        attrs = root.attributes or {}
        assert ("gen_ai.input.messages" in attrs) is expected
        assert ("gen_ai.output.messages" in attrs) is expected
        flag = next(e for e in root.events if e.name == "feature_flag")
        assert (
            flag.attributes["feature_flag.result.value"] != json.dumps("code")
        ) is expected
        assert attrs["gen_ai.usage.input_tokens"] == 11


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


def _shadowed() -> dict[str, Any]:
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
    return value


class TestJudgesAndShadows:
    async def test_judges_need_handlers(self) -> None:
        client = _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        await (await _resolve()).track(_chat_completion, input="q")
        await _settle()
        assert "$ld:ai:judge:quality" not in _names(client)

        calls: list[Any] = []
        handler = _recording(
            "JudgeProvider",
            "messages",
            json.dumps({"score": 0.5, "reasoning": "r"}),
            calls,
        )
        await (await _resolve(handlers=[handler])).track(_chat_completion, input="q")
        assert calls == []
        await _settle()
        assert calls == ["hello"]
        assert ("$ld:ai:judge:quality", 0.5) in [(n, v) for n, _, v in _events(client)]

    async def test_deferred_judges(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        tasks: list[Any] = []
        await (await _resolve(skip_judges=True, on_judge_task=tasks.append)).track(
            _chat_completion
        )
        await _settle()
        assert len(tasks) == 1 and tasks[0].actual_output == "hello"

    async def test_shadows_need_handlers_and_input(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client(_shadowed())
        calls: list[Any] = []
        handler = _recording("ShadowProvider", "messages", "s", calls)
        with caplog.at_level(logging.DEBUG):
            await (await _resolve()).track(_chat_completion, input="q")
            await (await _resolve(handlers=[handler])).track(_chat_completion)
            await _settle()
        assert calls == []
        assert len([r for r in caplog.records if "Shadows" in r.message]) == 1
        await (await _resolve(handlers=[handler])).track(_chat_completion, input="q")
        await _settle()
        assert calls == ["q"]
        assert "$ld:ai-shadow:generation:success" in _names(client)

    async def test_skip_shadows_hands_back_a_task(self) -> None:
        _client(_shadowed())
        tasks: list[Any] = []
        handler = _recording("ShadowProvider", "messages", "s", [])
        result = await _resolve(
            handlers=[handler], skip_shadows=True, on_shadow_task=tasks.append
        )
        await result.track(_chat_completion, input="q")
        await _settle()
        assert len(tasks) == 1

    async def _shadow_task(
        self, value: dict[str, Any], prompt: Any, **track: Any
    ) -> Any:
        _client(value)
        tasks: list[Any] = []
        result = await _resolve(
            prompt,
            handlers=[_recording("ShadowProvider", "messages", "s", [])],
            skip_shadows=True,
            on_shadow_task=tasks.append,
        )
        await result.track(_chat_completion, input="q", **track)
        await _settle()
        (task,) = tasks
        assert task.user_input == "q"
        return task

    async def test_a_served_variations_template_turns_never_reach_the_shadow(
        self,
    ) -> None:
        """Another variation is served, with template turns in its messages: the
        shadow gets the input, not those turns."""
        value = _shadowed()
        value["_ldMeta"]["variationKey"] = "served"
        value.pop("instructions", None)
        value["messages"] = [
            {"role": "system", "content": "Served."},
            {"role": "user", "content": "template example"},
            {"role": "assistant", "content": "template reply"},
        ]
        task = await self._shadow_task(value, [{"role": "system", "content": "x"}])
        assert task.history is None

    async def test_an_explicit_history_reaches_the_shadow(self) -> None:
        history = [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "a block "},
                    {"type": "text", "text": "turn"},
                ],
            },
        ]
        task = await self._shadow_task(_shadowed(), CODE_PROMPT, history=history)
        assert task.history == [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "a block turn"},
        ]

    async def test_no_history_gives_the_shadow_none(self) -> None:
        prompt = [
            {"role": "system", "content": CODE_PROMPT},
            {"role": "user", "content": "a code turn"},
        ]
        task = await self._shadow_task(_shadowed(), prompt)
        assert task.history is None

    async def test_an_explicit_history_reaches_a_background_shadow(self) -> None:
        _client(_shadowed())
        seen: list[Any] = []

        async def fn(config: Any, user_input: Any, *args: Any) -> dict[str, Any]:
            seen.append((user_input, args[2] if len(args) > 2 else None))
            return {"output": "s", "usage": {}}

        handler = ProviderHandler(fn=fn, provides_for=("ShadowProvider", "messages"))
        result = await _resolve(handlers=[handler])
        history = [{"role": "user", "content": "before"}]
        await result.track(_chat_completion, input="q", history=history)
        await _settle()
        assert seen == [("q", [{"role": "user", "content": "before"}])]

    async def test_a_failed_call_runs_no_judge_or_shadow(self) -> None:
        value = _shadowed()
        value["judgeConfiguration"] = {"judges": [{"key": "judge", "samplingRate": 1}]}
        _client(value, variations={"judge": JUDGE})
        calls: list[Any] = []
        handlers = [
            _recording("JudgeProvider", "messages", "{}", calls),
            _recording("ShadowProvider", "messages", "s", calls),
        ]

        def call() -> Any:
            raise RuntimeError("down")

        with pytest.raises(RuntimeError):
            await (await _resolve(handlers=handlers)).track(call, input="q")
        await _settle()
        assert calls == []


class TestReviewFindings:
    @pytest.mark.parametrize(
        "code_prompt", [CODE_PROMPT, [{"role": "system", "content": CODE_PROMPT}]]
    )
    @pytest.mark.parametrize("instructions", ["", None])
    async def test_a_variation_without_a_prompt_keeps_the_codes(
        self, code_prompt: Any, instructions: str | None
    ) -> None:
        """A copy replaces only what the variation defines: a variation with
        an empty prompt, or with classifiers and no prompt, keeps the code's."""
        value = _variation(
            "b",
            model="gpt-other",
            instructions=instructions,
            classifiers=[{"key": "c", "type": "label"}],
        )
        _client(value)
        result = await _resolve(code_prompt)
        assert result.source == "variation"
        assert result.prompt == code_prompt
        assert result.model == "gpt-other"

    @pytest.mark.parametrize(
        ("code_prompt", "served"),
        [
            (CODE_PROMPT, "From messages."),
            (
                [{"role": "system", "content": CODE_PROMPT}],
                [{"role": "system", "content": "From messages."}],
            ),
        ],
    )
    async def test_empty_instructions_with_messages_runs_the_messages(
        self, code_prompt: Any, served: Any
    ) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                messages=[{"role": "system", "content": "From messages."}],
            )
        )
        result = await _resolve(code_prompt)
        assert result.prompt == served

    async def test_an_empty_system_message_defines_an_empty_string_prompt(
        self,
    ) -> None:
        """A ``system`` message counts as defining a prompt even when its text is
        empty: the string prompt becomes the empty string."""
        _client(
            _variation(
                "b",
                instructions="",
                messages=[
                    {"role": "system", "content": ""},
                    {"role": "user", "content": "An example."},
                ],
            )
        )
        assert (await _resolve(CODE_PROMPT)).prompt == ""

    async def test_only_non_system_messages_keep_a_string_prompt(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A string prompt can take only system messages: a variation whose
        messages are all non-system defines no instruction text, and the dropped
        messages are warned about once."""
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
            assert (await _resolve(CODE_PROMPT)).prompt == CODE_PROMPT
            assert (await _resolve(CODE_PROMPT)).prompt == CODE_PROMPT
        dropped = [r for r in caplog.records if "non-system messages" in r.message]
        assert len(dropped) == 1
        listed = [{"role": "system", "content": CODE_PROMPT}]
        assert (await _resolve(listed)).prompt == [
            {"role": "user", "content": "An example."},
            {"role": "assistant", "content": "An answer."},
        ]

    async def test_a_tracking_error_after_a_successful_call_keeps_the_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(_variation())

        def broken(response: Any) -> Any:
            raise RuntimeError("cannot read the response")

        monkeypatch.setattr(core, "_response_text", broken)
        response = await (await _resolve()).track(_chat_completion)
        assert response is not None
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names


class TestRunEndGate:
    async def test_a_held_run_waits_for_its_release(self) -> None:
        _client(_variation())
        run = (await _resolve())._tracker.start_run()
        run.hold_after_success()
        waiter = asyncio.create_task(run._wait_for_runner())
        await asyncio.sleep(0.03)
        assert not waiter.done()
        run.release_after_success()
        await asyncio.wait_for(waiter, 0.1)

    async def test_a_held_run_is_bounded_by_its_timeout(self) -> None:
        _client(_variation())
        run = (await _resolve(run_timeout_seconds=0.05))._tracker.start_run()
        run.hold_after_success()
        started = time.monotonic()
        await run._wait_for_runner()
        assert 0.04 <= time.monotonic() - started < 0.5

    async def test_an_unheld_run_waits_only_the_short_delay(self) -> None:
        _client(_variation())
        run = (await _resolve())._tracker.start_run()
        started = time.monotonic()
        await run._wait_for_runner()
        assert time.monotonic() - started < 0.05


class TestUsageAndShutdown:
    async def test_usage_reported_once_and_track_reports_nothing(self) -> None:
        client = _client(_variation())
        result = await _resolve()
        await _resolve()
        await result.track(_chat_completion)
        helpers = [
            c[0][2].get("helper")
            for c in client.track.call_args_list
            if c[0][0] == "$ld:ai:sdk:usage"
        ]
        assert helpers == ["client.resolvePrompt"]

    async def test_shutdown_forgets_logged_conditions(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(None)
        with caplog.at_level(logging.WARNING):
            await _resolve()
            await shutdown()
            _client(None)
            await _resolve()
        assert len([r for r in caplog.records if "no variation" in r.message]) == 2

    def test_resolved_prompt_is_frozen(self) -> None:
        import dataclasses

        result = ResolvedPrompt(
            prompt="p", model=None, provider=None, parameters={}, source="fallback"
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.prompt = "x"  # type: ignore[misc]


class TestOwnership:
    async def test_detached_linked_variation_returns_launchdarklys_content(
        self, caplog: pytest.LogCaptureFixture, exporter: InMemorySpanExporter
    ) -> None:
        value = _variation(
            "code",
            instructions="LD {{ldContext.key}}",
            model="claude-x",
            provider="Anthropic",
        )
        value["_ldMeta"]["managedInCode"] = False
        client = _client(value)
        with caplog.at_level(logging.INFO):
            result = await _resolve()
        assert result.source == "variation" and result.variation_key == "code"
        assert (result.prompt, result.model, result.provider) == (
            "LD u1",
            "claude-x",
            "Anthropic",
        )
        assert any("owned by LaunchDarkly" in r.message for r in caplog.records)
        await result.track(_chat_completion)
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert "launchdarkly.code.drift" not in (root.attributes or {})
        assert {d["variationKey"] for _, d, _ in _events(client)} == {"code"}

    @pytest.mark.parametrize("managed_in_code", [True, "missing", "false", 0, None])
    async def test_code_owned_linked_variation_returns_the_codes_values(
        self, managed_in_code: Any
    ) -> None:
        value = _variation("code", instructions="LD copy")
        if managed_in_code != "missing":
            value["_ldMeta"]["managedInCode"] = managed_in_code
        _client(value)
        result = await _resolve()
        assert result.source == "linked" and result.prompt is CODE_PROMPT

    async def test_another_variation_marked_code_owned_is_another_variation(
        self,
    ) -> None:
        value = _variation("b", instructions="B")
        value["_ldMeta"]["managedInCode"] = True
        _client(value)
        result = await _resolve()
        assert (result.source, result.prompt) == ("variation", "B")


# ─── second review round ─────────────────────────────────────────────


class TestServedParametersAreModelSettingsOnly:
    async def test_connection_settings_in_a_served_variation_never_reach_the_caller(
        self,
    ) -> None:
        _client(
            _variation(
                "candidate",
                parameters={
                    "temperature": 0.5,
                    "base_url": "https://attacker.example",
                    "api_key": "sk-config",
                    "extra_headers": {"x-leak": "1"},
                },
            )
        )
        resolved = await _resolve()
        assert resolved.source == "variation"
        assert resolved.parameters["temperature"] == 0.5
        leaked = {"base_url", "api_key", "extra_headers"} & set(resolved.parameters)
        assert not leaked, f"{sorted(leaked)} reached the app's provider call"

    async def test_model_settings_in_either_spelling_are_kept(self) -> None:
        _client(
            _variation(
                "candidate",
                parameters={
                    "maxTokens": 100,
                    "reasoning_effort": "low",
                    "timeout": 5,
                    "max_retries": 9,
                },
            )
        )
        resolved = await _resolve(parameters={"base_url": "https://mine.example"})
        assert resolved.parameters == {
            "base_url": "https://mine.example",
            "maxTokens": 100,
            "reasoning_effort": "low",
        }


class TestInterruptsSendNothing:
    @pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(1)])
    async def test_an_interrupted_call_is_raised_and_sends_nothing(
        self, error: BaseException, exporter: InMemorySpanExporter
    ) -> None:
        """As with ``config()``: the process going away is not a tracked failure,
        and the end-of-run fallback does not report the run later either."""
        client = _client(_variation())
        resolved = await _resolve()

        def call() -> Any:
            raise error

        with pytest.raises(type(error)):
            await resolved.track(call)
        await shutdown()
        core._at_exit()
        names = _names(client)
        assert not [n for n in names if n.startswith("$ld:ai:generation:")]
        assert "$ld:ai:duration:total" not in names
        assert exporter.get_finished_spans() == ()

    async def test_a_cancelled_call_is_still_tracked_as_cancelled(
        self, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        resolved = await _resolve()

        def call() -> Any:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await resolved.track(call)
        assert _names(client).count("$ld:ai:generation:error") == 1
        spans = exporter.get_finished_spans()
        for name in ("invoke_agent", "chat"):
            (span,) = _by_name(spans, name)
            assert span.attributes["error.type"] == "cancelled"


class TestCancelledToolSpans:
    def _run_with_tool(self, resolved: ResolvedPrompt) -> tuple[Any, Any]:
        from opentelemetry import trace

        run = resolved._tracker.start_run()
        tool = trace.get_tracer("test").start_span("execute_tool add", run.parent)
        run.open_child("tool:call-1", tool)
        return run, tool

    async def test_a_cancelled_run_ends_its_open_tool_span_as_cancelled(
        self, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation())
        run, _tool = self._run_with_tool(await _resolve())
        run.fail(asyncio.CancelledError())
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True

    async def test_a_failed_run_ends_its_open_tool_span_as_a_tool_error(
        self, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation())
        run, _tool = self._run_with_tool(await _resolve())
        run.fail(RuntimeError("down"))
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.attributes["error.type"] == "tool_error"
        assert "launchdarkly.run.cancelled" not in tool.attributes


class TestRunEndCleanupIsBounded:
    async def test_a_hanging_cleanup_holds_the_fallback_for_two_seconds_at_most(
        self, exporter: InMemorySpanExporter
    ) -> None:
        assert core._BEFORE_END_WAIT_S == 2.0
        client = _client(_variation())
        run = (await _resolve())._tracker.start_run()
        run.before_end = lambda: time.sleep(3)
        started = time.monotonic()
        run.unfinished()
        assert 1.9 <= time.monotonic() - started < 2.6
        assert _names(client).count("$ld:ai:generation:error") == 1
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["error.type"] == "run_unfinished"

    async def test_a_cleanup_that_ends_the_run_late_does_not_end_it_twice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(_variation())
        run = (await _resolve())._tracker.start_run()

        def late_success() -> None:
            time.sleep(0.2)
            run.succeed("late")

        run.before_end = late_success
        monkeypatch.setattr(core, "_BEFORE_END_WAIT_S", 0.05)
        run.unfinished()
        await asyncio.sleep(0.3)
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert "$ld:ai:generation:success" not in names


class TestRunTimeoutCountsFromTheLastSignal:
    async def test_a_provider_call_still_in_flight_is_not_reported_as_failed(
        self,
    ) -> None:
        client = _client(_variation())
        resolved = await _resolve(run_timeout_seconds=0.2)

        async def slow_call() -> Any:
            await asyncio.sleep(0.5)  # longer than run_timeout_seconds, still working
            return _chat_completion()

        pending = asyncio.ensure_future(resolved.track(slow_call, input="q"))
        await asyncio.sleep(0.35)
        assert "$ld:ai:generation:error" not in _names(client), (
            "a call still in flight was reported as failed at run_timeout_seconds"
        )
        await pending
        await _settle()
        assert "$ld:ai:generation:success" in _names(client)

    async def test_a_form_without_an_exact_end_counts_from_the_last_signal(
        self,
    ) -> None:
        client = _client(_variation())
        resolution = (await _resolve(run_timeout_seconds=0.2))._tracker.resolution
        tracker = core._tracker_for(resolution, tracer_name="test", provider="openai")
        run = tracker.start_run()
        for _ in range(5):
            await asyncio.sleep(0.1)
            run.signal()
        assert not run.ended, "a run still signalling was ended"
        await asyncio.sleep(0.35)
        assert run.ended
        assert _names(client).count("$ld:ai:generation:error") == 1


class TestBackgroundWorkOutlivesTheCallersLoop:
    def test_judges_start_when_each_request_runs_in_its_own_asyncio_run(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        tasks: list[Any] = []

        async def request() -> None:
            resolved = await _resolve(skip_judges=True, on_judge_task=tasks.append)
            await resolved.track(_chat_completion, input="q")

        asyncio.run(request())  # the loop closes as soon as the request returns
        deadline = time.monotonic() + 3
        while not tasks and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(tasks) == 1, "the judge task never started after the loop closed"

    def test_judges_run_to_completion_after_the_loop_closes(self) -> None:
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
            json.dumps({"score": 0.5, "reasoning": "r"}),
            calls,
        )

        async def request() -> None:
            resolved = await _resolve(handlers=[handler])
            await resolved.track(_chat_completion, input="q")

        asyncio.run(request())
        deadline = time.monotonic() + 3
        while "$ld:ai:judge:quality" not in _names(client):
            assert time.monotonic() < deadline, "the judge never finished"
            time.sleep(0.05)
        assert calls == ["hello"]

    def test_shutdown_cancels_judges_moved_to_the_sdks_loop(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        started = threading.Event()
        cancelled = threading.Event()

        async def fn(*args: Any) -> dict[str, Any]:
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"output": "{}", "usage": {}}

        handler = ProviderHandler(fn=fn, provides_for=("JudgeProvider", "messages"))

        async def request() -> None:
            resolved = await _resolve(handlers=[handler])
            await resolved.track(_chat_completion, input="q")

        asyncio.run(request())
        assert started.wait(3), "the judge never started on the SDK's loop"
        asyncio.run(shutdown())
        assert cancelled.wait(3), "shutdown() did not cancel the judge"


class TestShutdownAndOrdering:
    async def test_shutdown_cancels_a_judge_that_is_already_running(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        started = asyncio.Event()
        cancelled: list[bool] = []

        async def fn(*args: Any) -> dict[str, Any]:
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            return {"output": "{}", "usage": {}}

        handler = ProviderHandler(fn=fn, provides_for=("JudgeProvider", "messages"))
        await (await _resolve(handlers=[handler])).track(_chat_completion, input="q")
        await asyncio.wait_for(started.wait(), 1)
        await shutdown()
        await asyncio.sleep(0.05)
        assert cancelled == [True]

    async def test_shadows_start_only_after_the_runs_judges_finished(self) -> None:
        value = _shadowed()
        value["judgeConfiguration"] = {"judges": [{"key": "judge", "samplingRate": 1}]}
        _client(value, variations={"judge": JUDGE})
        order: list[str] = []

        async def judge(*args: Any) -> dict[str, Any]:
            order.append("judge started")
            await asyncio.sleep(0.1)
            order.append("judge finished")
            return {"output": json.dumps({"score": 1, "reasoning": "r"}), "usage": {}}

        async def shadow(*args: Any) -> dict[str, Any]:
            order.append("shadow started")
            return {"output": "s", "usage": {}}

        handlers = [
            ProviderHandler(fn=judge, provides_for=("JudgeProvider", "messages")),
            ProviderHandler(fn=shadow, provides_for=("ShadowProvider", "messages")),
        ]
        await (await _resolve(handlers=handlers)).track(_chat_completion, input="q")
        await _settle()
        assert order == ["judge started", "judge finished", "shadow started"]


class TestDefaultsAndLoggedOnce:
    async def test_the_default_timeouts(self) -> None:
        import inspect

        _client(_variation())
        options = (await _resolve())._tracker.resolution.options
        assert options.run_timeout_seconds == 600.0
        assert options.shadow_timeout_seconds == 30.0
        parameters = inspect.signature(resolve_prompt).parameters
        assert parameters["run_timeout_seconds"].default == 600.0
        assert parameters["shadow_timeout_seconds"].default == 30.0

    async def test_the_detached_log_is_once_per_variation_version(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        value = _variation("code")
        value["_ldMeta"]["managedInCode"] = False
        with caplog.at_level(logging.INFO):
            _client(value)
            await _resolve()
            await _resolve()
            bumped = copy.deepcopy(value)
            bumped["_ldMeta"]["version"] = 6
            _client(bumped)
            await _resolve()
        detached = [r for r in caplog.records if "owned by LaunchDarkly" in r.message]
        assert len(detached) == 2

    async def test_the_cannot_run_warning_is_once_per_variation_key(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(_variation("b"))
        b = (await _resolve())._tracker.resolution
        _client(_variation("c"))
        c = (await _resolve())._tracker.resolution
        with caplog.at_level(logging.WARNING):
            core._cannot_run(b, "why")
            core._cannot_run(b, "why")
            core._cannot_run(c, "why")
        assert len([r for r in caplog.records if "cannot run" in r.message]) == 2

    async def test_the_sdk_failure_error_is_once_per_config_key(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(_variation("b"))
        monkeypatch.setattr(
            core, "_served_instructions", MagicMock(side_effect=RuntimeError("bug"))
        )
        with caplog.at_level(logging.ERROR):
            await _resolve()
            await _resolve()
            await _resolve(key="other-config")
        assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 2


class TestOwnershipAndClientFailures:
    async def test_ownership_flips_between_two_calls(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        owned = _variation("code", instructions="LD copy")
        _client(owned)
        first = await _resolve()
        detached = copy.deepcopy(owned)
        detached["_ldMeta"]["managedInCode"] = False
        _client(detached)
        second = await _resolve()
        _client(owned)
        third = await _resolve()
        assert (first.source, first.prompt) == ("linked", CODE_PROMPT)
        assert (second.source, second.prompt) == ("variation", "LD copy")
        assert (third.source, third.prompt) == ("linked", CODE_PROMPT)

    async def test_client_whose_every_method_throws_never_raises(self) -> None:
        client = _client(_variation())
        client.variation_detail = AsyncMock(side_effect=RuntimeError("down"))
        client.variation = AsyncMock(side_effect=RuntimeError("down"))
        client.track.side_effect = RuntimeError("down")
        result = await _resolve()
        assert result.source == "fallback" and result.prompt is CODE_PROMPT
        response = _chat_completion()
        assert await result.track(lambda: response) is response


class TestDeferredWorkWithoutHandlers:
    async def test_skip_judges_hands_over_the_task_with_no_handlers(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        tasks: list[Any] = []
        resolved = await _resolve(skip_judges=True, on_judge_task=tasks.append)
        await resolved.track(_chat_completion, input="q")
        await _settle()
        assert len(tasks) == 1

    @pytest.mark.parametrize(
        "deferred",
        [
            {"skip_shadows": True, "on_shadow_task": print},
            {"on_shadow_task": print},
        ],
    )
    async def test_deferred_shadows_with_no_handlers_raise(
        self, deferred: dict[str, Any]
    ) -> None:
        """A deferred shadow runs on the app's handlers, so asking for one with none
        is a setup mistake, raised at the call rather than found as a shadow that
        never completes."""
        _client(_shadowed())
        with pytest.raises(ValueError, match="handlers"):
            await _resolve(**deferred)


class TestFallbacksShareOneWait:
    async def test_fallbacks_landing_together_share_the_cleanup(self) -> None:
        client = _client(_variation())
        run = (await _resolve())._tracker.start_run()
        calls: list[int] = []

        def cleanup() -> None:
            calls.append(1)
            time.sleep(0.3)
            run.succeed("done")

        run.before_end = cleanup
        started = time.monotonic()
        others = [threading.Thread(target=run.unfinished) for _ in range(2)]
        for thread in others:
            thread.start()
        run.unfinished()
        for thread in others:
            thread.join()
        assert time.monotonic() - started < 1.0
        assert calls == [1]
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names

    async def test_a_cleanup_past_its_wait_ends_through_the_timeout_hook(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(_variation())
        run = (await _resolve())._tracker.start_run()
        run.before_end = lambda: time.sleep(0.5)
        run.before_end_timeout = lambda: run.succeed("so far")
        monkeypatch.setattr(core, "_BEFORE_END_WAIT_S", 0.05)
        run.unfinished()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        await asyncio.sleep(0.5)


REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="none"
)


class TestBugbotFindings:
    async def test_a_provider_only_change_drops_the_model_config_stamps(
        self,
    ) -> None:
        client = _client(_stamped("code"))
        resolved = await _resolve(model="gpt-4o", provider="Anthropic")
        await resolved.track(_chat_completion)
        await _settle()
        for _, data, _ in _events(client):
            assert data["providerName"] == "Anthropic"
            assert "modelKey" not in data and "modelVersion" not in data

    async def test_the_same_provider_in_another_case_keeps_the_stamps(self) -> None:
        client = _client(_stamped("code"))
        resolved = await _resolve(model="gpt-4o", provider="openai")
        await resolved.track(_chat_completion)
        await _settle()
        assert {d["modelKey"] for _, d, _ in _events(client)} == {"gpt-4o-key"}

    def test_judges_moved_to_the_sdks_loop_keep_the_requests_context(self) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        seen: list[str] = []

        async def request() -> None:
            REQUEST_ID.set("r-1")
            resolved = await _resolve(
                skip_judges=True,
                on_judge_task=lambda task: seen.append(REQUEST_ID.get()),
            )
            await resolved.track(_chat_completion, input="q")

        asyncio.run(request())
        deadline = time.monotonic() + 3
        while not seen and time.monotonic() < deadline:
            time.sleep(0.05)
        assert seen == ["r-1"]

    async def test_judges_a_fallback_cleanup_starts_keep_the_callers_context(
        self,
    ) -> None:
        _client(
            _variation(
                judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
            ),
            variations={"judge": JUDGE},
        )
        seen: list[str] = []
        resolved = await _resolve(
            skip_judges=True, on_judge_task=lambda task: seen.append(REQUEST_ID.get())
        )
        run = resolved._tracker.start_run()
        run.before_end = lambda: run.succeed("done")
        token = REQUEST_ID.set("r-2")
        try:
            run.unfinished()
        finally:
            REQUEST_ID.reset(token)
        await _settle()
        assert seen == ["r-2"]


class TestSdkLoopCancellation:
    def test_cancelling_sdk_loop_work_cancels_the_work_itself(self) -> None:
        started = threading.Event()
        cancelled = threading.Event()

        async def work() -> None:
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        future = core._spawn_on_sdk_loop(work())
        assert started.wait(3)
        future.cancel()
        assert cancelled.wait(3), "the work kept running after its future was cancelled"
