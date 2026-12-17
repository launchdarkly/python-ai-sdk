"""Tests for shadow requests, run by ``config()``."""

import asyncio
import contextlib
import dataclasses
import logging
import pickle
import threading
import time
from collections.abc import Iterator
from contextlib import aclosing
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from opentelemetry import context as otel_context
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_server
import launchdarkly_ai_server.client as client_module
import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_server import (
    ProviderHandler,
    Registry,
    ShadowResult,
    ShadowTask,
    agui,
    config,
    conversation_id,
    run_shadow,
    shutdown,
)
from launchdarkly_ai_server import shadows as sr
from launchdarkly_ai_server.conversation import _conversation_id_from
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage
from launchdarkly_ai_server.shutdown_hooks import _hooks
from launchdarkly_ai_server.utils import set_ld_span_attributes

CONTEXT = {"kind": "user", "key": "u1"}
FUTURE = int(time.time() * 1000) + 3_600_000
PAST = int(time.time() * 1000) - 1
FALLTHROUGH = {"kind": "FALLTHROUGH"}
SHADOW_FIELDS = {
    "isShadow",
    "primaryVariationKey",
    "shadowRequestId",
    "ownerKind",
    "ownerId",
}
BOOKKEEPING = {"$ld:ai:sdk:usage", "$ld:ai:sdk:info"}


def _entry(**overrides: Any) -> dict[str, Any]:
    entry = {
        "id": "shadow-1",
        "variationKey": "b",
        "samplingRate": 1.0,
        "endsAt": FUTURE,
        "ownerKind": "member",
        "ownerId": "member-1",
    }
    entry.update(overrides)
    return entry


def _variation_b(
    enabled: bool = True, judges: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    variation: dict[str, Any] = {
        "_ldMeta": {
            "enabled": enabled,
            "variationKey": "b",
            "version": 7,
            "mode": "messages",
            "modelKey": "claude",
            "modelVersion": 2,
        },
        "model": {"name": "claude-x"},
        "provider": {"name": "ShadowProvider"},
        "instructions": "Shadow.",
        "tools": {"search": {"name": "search", "type": "function", "parameters": {}}},
    }
    if judges is not None:
        variation["judgeConfiguration"] = {"judges": judges}
    return variation


def _variation_a(
    shadows: dict[str, Any] | None = None, variations: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "_ldMeta": {
            "enabled": True,
            "variationKey": "a",
            "version": 1,
            "mode": "messages",
        },
        "model": {"name": "gpt-4"},
        "provider": {"name": "TestProvider"},
        "instructions": "Be helpful.",
        "shadowConfiguration": {
            "shadows": shadows if shadows is not None else {"fallthrough": [_entry()]},
            "variations": variations
            if variations is not None
            else {"b": _variation_b()},
        },
    }


def _make_client(
    value: dict[str, Any], reason: dict[str, Any] | None = FALLTHROUGH
) -> MagicMock:
    c = MagicMock()
    c.track = MagicMock()
    c.flush = AsyncMock()
    c.close = AsyncMock()
    c.variation = AsyncMock(return_value=value)
    c.variation_detail = AsyncMock(
        return_value=SimpleNamespace(value=value, reason=reason)
    )
    return c


class _Recorder:
    def __init__(
        self,
        provider: str,
        output: str = "ok",
        *,
        sleep_s: float = 0,
        error: Exception | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.streamed = 0
        self._output = output
        self._sleep_s = sleep_s
        self._error = error
        self.handler = ProviderHandler(
            fn=self._fn,  # type: ignore[arg-type]
            provides_for=(provider, "messages"),
            stream_fn=self._stream,  # type: ignore[arg-type]
        )

    async def _fn(
        self,
        cfg: Any,
        user_input: Any,
        tool_handlers: Any,
        variables: Any,
        history: Any = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "config": cfg,
                "input": user_input,
                "tools": tool_handlers,
                "variables": variables,
                "history": history,
                "conversation_id": _conversation_id_from(otel_context.get_current()),
            }
        )
        if self._sleep_s:
            await asyncio.sleep(self._sleep_s)
        if self._error is not None:
            raise self._error
        return {
            "output": self._output,
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }

    async def _stream(self, cfg: Any, *args: Any) -> Any:
        self.streamed += 1
        self.calls.append(
            {
                "config": cfg,
                "streamed": True,
                "conversation_id": _conversation_id_from(otel_context.get_current()),
            }
        )
        yield {"type": "chunk", "text": self._output}
        yield {"type": "done", "usage": {"input_tokens": 3, "output_tokens": 2}}


_span_exporter = InMemorySpanExporter()
_span_provider = TracerProvider()
_span_provider.add_span_processor(SimpleSpanProcessor(_span_exporter))


class _SpanRecorder(_Recorder):
    """A recorder that opens a real root span the way a provider handler does, and
    writes the LaunchDarkly attributes on it from the variables the core passed."""

    async def _fn(
        self,
        cfg: Any,
        user_input: Any,
        tool_handlers: Any,
        variables: Any,
        history: Any = None,
    ) -> dict[str, Any]:
        tracer = _span_provider.get_tracer("test")
        with tracer.start_as_current_span("invoke_agent") as span:
            set_ld_span_attributes(span, variables)
            return await super()._fn(cfg, user_input, tool_handlers, variables, history)


def _root_spans() -> tuple[ReadableSpan, ReadableSpan]:
    """The served and shadow root spans, told apart by the shadow marker."""
    spans = _span_exporter.get_finished_spans()
    assert len(spans) == 2, spans
    served = [
        s for s in spans if not (s.attributes or {}).get("launchdarkly.is_shadow")
    ]
    shadow = [s for s in spans if (s.attributes or {}).get("launchdarkly.is_shadow")]
    assert len(served) == 1 and len(shadow) == 1, spans
    return served[0], shadow[0]


def _events(client: MagicMock) -> list[tuple[str, dict[str, Any]]]:
    return [
        (c[0][0], c[0][2])
        for c in client.track.call_args_list
        if c[0][0] not in BOOKKEEPING
    ]


def _shadow_events(client: MagicMock) -> list[tuple[str, dict[str, Any]]]:
    return [e for e in _events(client) if e[1].get("isShadow")]


def _real_events(client: MagicMock) -> list[tuple[str, dict[str, Any]]]:
    return [e for e in _events(client) if not e[1].get("isShadow")]


def _without_run_id(
    events: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    return [(n, {k: v for k, v in d.items() if k != "runId"}) for n, d in events]


def _usage_helpers(client: MagicMock) -> list[str]:
    return [
        c[0][2].get("helper")
        for c in client.track.call_args_list
        if c[0][0] == "$ld:ai:sdk:usage"
    ]


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    lifecycle_module._reset_for_testing()
    reset_sdk_usage()
    yield
    lifecycle_module._reset_for_testing()


def _use(client: MagicMock) -> MagicMock:
    lifecycle_module._set_client_for_testing(client)
    return client


async def _invoke(
    client: MagicMock,
    *,
    user_input: str = "hi",
    history: list[dict[str, Any]] | None = None,
    a: _Recorder | None = None,
    b: _Recorder | None = None,
    **shadow_args: Any,
) -> tuple[Any, _Recorder, _Recorder]:
    _use(client)
    a = a or _Recorder("TestProvider", "real answer")
    b = b or _Recorder("ShadowProvider", "shadow answer")
    response = await config(
        key="flag", handler=[a.handler, b.handler], **shadow_args
    ).invoke(user_input, CONTEXT, {"topic": "x"}, history)
    await sr._wait_for_shadows_for_testing()
    return response, a, b


async def _deferred_task(client: MagicMock) -> ShadowTask:
    response, _, _ = await _invoke(client, skip_shadows=True)
    assert len(response.shadow_tasks) == 1
    return response.shadow_tasks[0]


class TestPlainConfig:
    """Shadows are core: plain ``config()`` runs them."""

    async def test_config_invoke_runs_shadows_in_the_background(self) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider", "shadow answer")
        response = await config(key="flag", handler=[a.handler, b.handler]).invoke(
            "hi", CONTEXT
        )
        assert response.shadow_tasks is None
        await sr._wait_for_shadows_for_testing()
        assert response.response == "real answer"
        client.variation_detail.assert_called_once()
        client.variation.assert_not_called()
        assert len(b.calls) == 1
        assert b.calls[0]["input"] == "hi"
        assert not b.calls[0]["tools"]
        assert {n for n, _ in _shadow_events(client)} >= {
            "$ld:ai-shadow:generation:success",
            "$ld:ai-shadow:duration:total",
        }
        assert all(d["isShadow"] is True for _, d in _shadow_events(client))

    async def test_a_shadow_runs_on_a_handler_from_the_registry(self) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider", "shadow answer")
        response = await config(
            key="flag", handler=a.handler, registry=Registry(handlers=[b.handler])
        ).invoke("hi", CONTEXT)
        await sr._wait_for_shadows_for_testing()
        assert response.response == "real answer"
        assert len(b.calls) == 1
        names = {n for n, _ in _shadow_events(client)}
        assert "$ld:ai-shadow:generation:success" in names

    async def test_config_stream_runs_shadows(self) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider")
        events = [
            e
            async for e in config(key="flag", handler=[a.handler, b.handler]).stream(
                "hi", CONTEXT
            )
        ]
        await sr._wait_for_shadows_for_testing()
        assert "shadow_tasks" not in events[-1]
        client.variation_detail.assert_called_once()
        assert len(b.calls) == 1

    async def test_skip_shadows_returns_tasks_and_runs_nothing(self) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider")
        response = await config(
            key="flag", handler=[a.handler, b.handler], skip_shadows=True
        ).invoke("hi", CONTEXT)
        await sr._wait_for_shadows_for_testing()
        assert not sr._running
        assert b.calls == []
        assert _shadow_events(client) == []
        assert [t.shadow_request_id for t in response.shadow_tasks] == ["shadow-1"]
        result = await run_shadow(response.shadow_tasks[0], [b.handler])
        assert result.error is None
        assert len(b.calls) == 1

    async def test_skip_shadows_without_a_sampled_shadow_returns_an_empty_list(
        self,
    ) -> None:
        _use(_make_client(_variation_a(shadows={})))
        a = _Recorder("TestProvider", "real answer")
        response = await config(
            key="flag", handler=a.handler, skip_shadows=True
        ).invoke("hi", CONTEXT)
        assert response.shadow_tasks == []

    async def test_skip_shadows_stream_puts_tasks_on_the_done_event(self) -> None:
        _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider")
        events = [
            e
            async for e in config(
                key="flag", handler=[a.handler, b.handler], skip_shadows=True
            ).stream("hi", CONTEXT)
        ]
        await sr._wait_for_shadows_for_testing()
        assert b.calls == []
        tasks = events[-1]["shadow_tasks"]
        assert [t.shadow_request_id for t in tasks] == ["shadow-1"]

    async def test_shadows_never_change_the_served_response(self) -> None:
        value = _variation_a()
        _use(_make_client(value))
        a = _Recorder("TestProvider", "real answer")
        with_shadows = await config(
            key="flag", handler=[a.handler, _Recorder("ShadowProvider").handler]
        ).invoke("hi", CONTEXT)
        skipped = await config(
            key="flag",
            handler=[a.handler, _Recorder("ShadowProvider").handler],
            skip_shadows=True,
        ).invoke("hi", CONTEXT)
        await sr._wait_for_shadows_for_testing()
        assert with_shadows.response == skipped.response == "real answer"
        assert with_shadows.usage == skipped.usage

    def test_root_exports_the_shadow_names(self) -> None:
        for name in ("run_shadow", "ShadowTask", "ShadowResult"):
            assert name in launchdarkly_ai_server.__all__
        assert launchdarkly_ai_server.run_shadow is run_shadow
        assert "shadow_config" not in launchdarkly_ai_server.__all__

    def test_config_takes_the_shadow_options(self) -> None:
        import inspect

        params = inspect.signature(config).parameters
        assert params["skip_shadows"].default is False
        assert params["shadow_timeout_seconds"].default == 30.0


class TestCoreSeams:
    async def test_fetch_variation_reads_the_reason_only_when_asked(self) -> None:
        detail = SimpleNamespace(value={"v": 1}, reason={"kind": "FALLTHROUGH"})
        client = MagicMock()
        client.variation.return_value = {"v": 0}
        client.variation_detail.return_value = detail
        _use(client)
        assert await lifecycle_module._fetch_variation("flag", CONTEXT) == (
            {"v": 0},
            None,
        )
        assert await lifecycle_module._fetch_variation(
            "flag", CONTEXT, with_reason=True
        ) == ({"v": 1}, {"kind": "FALLTHROUGH"})
        client.variation_detail.assert_called_once()


class TestPrimary:
    async def test_primary_matches_plain_config(self) -> None:
        value = _variation_a(shadows={})
        baseline = _use(_make_client(value))
        a = _Recorder("TestProvider", "real answer")
        expected = await config(key="flag", handler=a.handler).invoke(
            "hi", CONTEXT, {"topic": "x"}
        )
        lifecycle_module._reset_for_testing()
        client = _make_client(value)
        response, a2, _ = await _invoke(client)
        assert response.response == expected.response
        assert response.usage == expected.usage
        assert _without_run_id(_events(client)) == _without_run_id(_events(baseline))
        served = {
            k: v for k, v in a.calls[0]["config"].items() if k != "shadowConfiguration"
        }
        assert a2.calls[0]["config"] == served

    async def test_shadow_configuration_never_reaches_a_handler(self) -> None:
        _, a, b = await _invoke(_make_client(_variation_a()))
        assert "shadowConfiguration" not in a.calls[0]["config"]
        assert "shadowConfiguration" not in b.calls[0]["config"]

    async def test_captured_variation_value_has_no_shadow_configuration(self) -> None:
        _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        capturing = ProviderHandler(
            fn=a._fn,  # type: ignore[arg-type]
            provides_for=("TestProvider", "messages"),
            capture_content=True,
        )
        await config(
            key="flag", handler=[capturing, _Recorder("ShadowProvider").handler]
        ).invoke("hi", CONTEXT)
        await sr._wait_for_shadows_for_testing()
        captured = a.calls[0]["variables"]["__ldValue"]
        assert captured["_ldMeta"]["variationKey"] == "a"
        assert "shadowConfiguration" not in captured

    async def test_primary_failure_starts_no_shadows(self) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", error=RuntimeError("primary failed"))
        b = _Recorder("ShadowProvider")
        with pytest.raises(RuntimeError, match="primary failed"):
            await config(key="flag", handler=[a.handler, b.handler]).invoke(
                "hi", CONTEXT
            )
        await sr._wait_for_shadows_for_testing()
        assert b.calls == []
        assert _shadow_events(client) == []

    async def test_disabled_primary_raises_like_config(self) -> None:
        value = _variation_a()
        value["_ldMeta"]["enabled"] = False
        _use(_make_client(value))
        a = _Recorder("TestProvider")
        with pytest.raises(RuntimeError, match="disabled"):
            await config(key="flag", handler=a.handler).invoke("hi", CONTEXT)

    @pytest.mark.parametrize(
        "shadow_configuration",
        [
            "nope",
            {"shadows": "nope", "variations": {"b": _variation_b()}},
            {"shadows": {"fallthrough": "nope"}, "variations": {"b": _variation_b()}},
            {"shadows": {"fallthrough": ["nope"]}, "variations": {"b": _variation_b()}},
            {"shadows": {"fallthrough": [{"id": "x"}]}, "variations": {"b": {}}},
            {
                "shadows": {"fallthrough": [_entry(id=None)]},
                "variations": {"b": _variation_b()},
            },
            {
                "shadows": {"fallthrough": [_entry(variationKey=None)]},
                "variations": {"b": _variation_b()},
            },
            {
                "shadows": {"fallthrough": [_entry(samplingRate="high")]},
                "variations": {"b": _variation_b()},
            },
            {
                "shadows": {"fallthrough": [_entry(endsAt=None)]},
                "variations": {"b": _variation_b()},
            },
        ],
    )
    async def test_malformed_configuration_is_ignored(
        self, shadow_configuration: Any
    ) -> None:
        value = _variation_a()
        value["shadowConfiguration"] = shadow_configuration
        response, a, b = await _invoke(_make_client(value))
        assert response.response == "real answer"
        assert len(a.calls) == 1
        assert b.calls == []


class TestSelection:
    async def test_evaluates_once_with_variation_detail(self) -> None:
        client = _make_client(_variation_a())
        await _invoke(client)
        client.variation_detail.assert_called_once()
        client.variation.assert_not_called()

    async def test_client_without_variation_detail_runs_no_shadows(self) -> None:
        client = _make_client(_variation_a())
        del client.variation_detail
        response, a, b = await _invoke(client)
        assert response.response == "real answer"
        assert len(a.calls) == 1
        assert b.calls == []

    async def test_rule_match_uses_only_that_rule(self) -> None:
        shadows = {
            "r1": [_entry(id="rule-shadow")],
            "fallthrough": [_entry(id="ft-shadow")],
        }
        client = _make_client(
            _variation_a(shadows), {"kind": "RULE_MATCH", "ruleId": "r1"}
        )
        await _invoke(client)
        assert {e[1]["shadowRequestId"] for e in _shadow_events(client)} == {
            "rule-shadow"
        }

    async def test_fallthrough_uses_the_fallthrough_slot(self) -> None:
        shadows = {"r1": [_entry(id="rule-shadow")], "fallthrough": [_entry(id="ft")]}
        client = _make_client(_variation_a(shadows))
        await _invoke(client)
        assert {e[1]["shadowRequestId"] for e in _shadow_events(client)} == {"ft"}

    @pytest.mark.parametrize(
        "reason",
        [
            {"kind": "TARGET_MATCH"},
            {"kind": "OFF"},
            {"kind": "PREREQUISITE_FAILED"},
            {"kind": "ERROR"},
            {"kind": "RULE_MATCH"},
            None,
        ],
    )
    async def test_other_reasons_run_nothing(
        self, reason: dict[str, Any] | None
    ) -> None:
        _, _, b = await _invoke(_make_client(_variation_a(), reason))
        assert b.calls == []

    async def test_entry_past_its_end_is_skipped(self) -> None:
        shadows = {"fallthrough": [_entry(id="ended", endsAt=PAST), _entry(id="live")]}
        client = _make_client(_variation_a(shadows))
        await _invoke(client)
        assert {e[1]["shadowRequestId"] for e in _shadow_events(client)} == {"live"}

    async def test_missing_variation_is_skipped(self) -> None:
        shadows = {"fallthrough": [_entry(variationKey="gone")]}
        _, _, b = await _invoke(_make_client(_variation_a(shadows)))
        assert b.calls == []

    async def test_disabled_variation_is_skipped(self) -> None:
        value = _variation_a(variations={"b": _variation_b(enabled=False)})
        _, _, b = await _invoke(_make_client(value))
        assert b.calls == []

    async def test_no_matching_handler_is_skipped(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        with caplog.at_level(logging.DEBUG, logger=sr.logger.name):
            response = await config(
                key="flag", handler=a.handler, skip_shadows=True
            ).invoke("hi", CONTEXT)
        await sr._wait_for_shadows_for_testing()
        assert response.response == "real answer"
        assert response.shadow_tasks == []
        assert _shadow_events(client) == []
        assert any("shadow-1" in m for m in caplog.messages)

    def test_sampling_is_sticky(self) -> None:
        answers = {sr._in_sample("s1", CONTEXT, 0.5) for _ in range(20)}
        assert len(answers) == 1

    def test_sampling_honors_the_rate(self) -> None:
        hits = sum(
            sr._in_sample("s1", {"kind": "user", "key": f"k{i}"}, 0.2)
            for i in range(10_000)
        )
        assert 1800 <= hits <= 2200

    def test_sampling_edges(self) -> None:
        contexts = [{"kind": "user", "key": f"k{i}"} for i in range(200)]
        assert all(sr._in_sample("s1", c, 1.0) for c in contexts)
        assert not any(sr._in_sample("s1", c, 0.0) for c in contexts)

    def test_sampling_bucket_value(self) -> None:
        assert sr._in_sample("s1", CONTEXT, 0.732)
        assert not sr._in_sample("s1", CONTEXT, 0.731)

    def test_context_without_key_is_not_sampled(self) -> None:
        assert not sr._in_sample("s1", {"kind": "user"}, 1.0)


class TestStream:
    async def test_stream_runs_the_shadow_as_a_plain_invoke_after_done(self) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider", "shadow answer")
        events = [
            e
            async for e in config(key="flag", handler=[a.handler, b.handler]).stream(
                "hi", CONTEXT
            )
        ]
        await sr._wait_for_shadows_for_testing()
        assert events[-1]["type"] == "done"
        assert events[-1]["response"] == "real answer"
        assert a.streamed == 1
        assert len(b.calls) == 1
        assert b.streamed == 0
        client.variation_detail.assert_called_once()
        client.variation.assert_not_called()

    async def test_stream_matches_plain_config_stream(self) -> None:
        value = _variation_a(shadows={})
        _use(_make_client(value))
        a = _Recorder("TestProvider", "real answer")
        expected = [
            e async for e in config(key="flag", handler=a.handler).stream("hi", CONTEXT)
        ]
        lifecycle_module._reset_for_testing()
        _use(_make_client(value))
        actual = [
            e async for e in config(key="flag", handler=a.handler).stream("hi", CONTEXT)
        ]
        assert actual == expected

    async def test_stream_deferred_hands_over_the_task(self) -> None:
        client = _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider")
        events = [
            e
            async for e in config(
                key="flag", handler=[a.handler, b.handler], skip_shadows=True
            ).stream("hi", CONTEXT)
        ]
        tasks = events[-1]["shadow_tasks"]
        assert [t.shadow_request_id for t in tasks] == ["shadow-1"]
        assert b.calls == []
        primary_run_ids = {d["runId"] for _, d in _real_events(client)}
        assert tasks[0].track_data["runId"] in primary_run_ids

    async def test_stream_starts_shadows_after_judges(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use(_make_client(_variation_a()))
        tasks_when_judged: list[int] = []

        async def judge(*args: Any) -> list[Any]:
            tasks_when_judged.append(len(tasks))
            return []

        monkeypatch.setattr(client_module, "judge_completed_stream", judge)
        b = _Recorder("ShadowProvider")
        tasks = b.calls
        async for _ in config(
            key="flag",
            handler=[_Recorder("TestProvider", "real answer").handler, b.handler],
        ).stream("hi", CONTEXT):
            pass
        await sr._wait_for_shadows_for_testing()
        assert tasks_when_judged == [0]
        assert len(tasks) == 1

    async def test_agui_stream_starts_shadows_after_judges(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use(_make_client(_variation_a()))
        tasks_when_judged: list[int] = []

        async def judge(*args: Any) -> list[Any]:
            tasks_when_judged.append(len(tasks))
            return []

        monkeypatch.setattr(client_module, "judge_completed_stream", judge)
        b = _Recorder("ShadowProvider")
        tasks = b.calls
        instance = config(
            key="flag",
            handler=[_Recorder("TestProvider", "real answer").handler, b.handler],
        )
        async for _ in agui.stream(instance, "hi", CONTEXT):
            pass
        await sr._wait_for_shadows_for_testing()
        assert tasks_when_judged == [0]
        assert len(tasks) == 1

    async def test_stream_binds_the_conversation_id_at_call_time(self) -> None:
        _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider")
        with conversation_id("conv-1"):
            stream = config(key="flag", handler=[a.handler, b.handler]).stream(
                "hi", CONTEXT
            )
        async for _ in stream:
            pass
        await sr._wait_for_shadows_for_testing()
        assert a.calls[0]["conversation_id"] == "conv-1"
        assert b.calls[0]["conversation_id"] == "conv-1"

    async def test_agui_stream_runs_shadows(self) -> None:
        _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider")
        instance = config(key="flag", handler=[a.handler, b.handler])
        async for _ in agui.stream(instance, "hi", CONTEXT):
            pass
        await sr._wait_for_shadows_for_testing()
        assert len(b.calls) == 1


class TestRunning:
    async def test_same_input_on_the_stripped_config(self) -> None:
        history = [{"role": "user", "content": "earlier"}]
        _, _, b = await _invoke(
            _make_client(_variation_a()), user_input="question", history=history
        )
        call = b.calls[0]
        assert call["input"] == "question"
        assert call["history"] == history
        assert call["variables"]["topic"] == "x"
        assert call["config"]["instructions"] == "Shadow."
        assert "tools" not in call["config"]
        assert "_ldMeta" not in call["config"]
        assert not call["tools"]

    async def test_shadow_answer_never_joins_history(self) -> None:
        history = [{"role": "user", "content": "earlier"}]
        await _invoke(_make_client(_variation_a()), history=history)
        assert history == [{"role": "user", "content": "earlier"}]

    async def test_background_shadow_does_not_delay_the_caller(self) -> None:
        _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider", sleep_s=5)
        response = await asyncio.wait_for(
            config(key="flag", handler=[a.handler, b.handler]).invoke("hi", CONTEXT),
            timeout=1,
        )
        assert response.response == "real answer"
        assert sr._running
        await shutdown()

    async def test_failing_shadow_never_reaches_the_caller(self) -> None:
        client = _make_client(_variation_a())
        response, _, _ = await _invoke(
            client, b=_Recorder("ShadowProvider", error=RuntimeError("boom"))
        )
        assert response.response == "real answer"
        assert "$ld:ai:generation:success" in [e[0] for e in _real_events(client)]
        assert "$ld:ai-shadow:generation:error" in [
            e[0] for e in _shadow_events(client)
        ]

    async def test_timed_out_shadow_never_reaches_the_caller(self) -> None:
        client = _make_client(_variation_a())
        response, _, _ = await _invoke(
            client,
            b=_Recorder("ShadowProvider", sleep_s=1),
            shadow_timeout_seconds=0.05,
        )
        assert response.response == "real answer"
        assert "$ld:ai:generation:success" in [e[0] for e in _real_events(client)]

    @pytest.mark.parametrize("timeout_seconds", [0, -1, float("inf"), float("nan")])
    def test_timeout_must_be_finite_and_positive(self, timeout_seconds: float) -> None:
        with pytest.raises(ValueError):
            config(key="flag", shadow_timeout_seconds=timeout_seconds)

    async def test_timeout_is_tracked_once(self) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        task = dataclasses.replace(task, timeout_seconds=0.05)
        result = await run_shadow(
            task, [_Recorder("ShadowProvider", sleep_s=1).handler]
        )
        names = [e[0] for e in _shadow_events(client)]
        assert result.error == "timeout"
        assert result.track_data["configKey"] == "flag"
        assert result.track_data["variationKey"] == "b"
        assert names.count("$ld:ai-shadow:generation:error") == 1
        assert names.count("$ld:ai-shadow:duration:total") == 1
        assert "$ld:ai-shadow:generation:success" not in names

    async def test_default_shadow_timeout_is_30_seconds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        assert task.timeout_seconds == 30.0
        deadlines: list[float] = []
        with_deadline = sr._with_deadline

        def record(handler: ProviderHandler, deadline_s: float) -> ProviderHandler:
            deadlines.append(deadline_s)
            return with_deadline(handler, deadline_s)

        monkeypatch.setattr(sr, "_with_deadline", record)
        await _invoke(client)
        assert deadlines == [30.0]

    @pytest.mark.parametrize(
        "timeout_seconds", [0, -1, float("inf"), float("nan"), None]
    )
    async def test_run_shadow_falls_back_to_the_default_timeout(
        self,
        timeout_seconds: Any,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        client = _make_client(_variation_a())
        task = dataclasses.replace(
            await _deferred_task(client), timeout_seconds=timeout_seconds
        )
        deadlines: list[float] = []
        with_deadline = sr._with_deadline

        def record(handler: ProviderHandler, deadline_s: float) -> ProviderHandler:
            deadlines.append(deadline_s)
            return with_deadline(handler, deadline_s)

        monkeypatch.setattr(sr, "_with_deadline", record)
        with caplog.at_level(logging.WARNING, logger="launchdarkly_ai_server.shadows"):
            result = await run_shadow(
                task, [_Recorder("ShadowProvider", sleep_s=0.01).handler]
            )
        assert result.error is None
        assert deadlines == [30.0]
        assert "using 30.0s" in caplog.text
        names = [e[0] for e in _shadow_events(client)]
        assert "$ld:ai-shadow:generation:success" in names

    async def test_shadow_timeout_seconds_times_out_after_about_50_ms(self) -> None:
        client = _make_client(_variation_a())
        started: list[float] = []
        ended: list[float] = []

        async def slow(*args: Any) -> dict[str, Any]:
            started.append(time.monotonic())
            try:
                await asyncio.sleep(5)
            finally:
                ended.append(time.monotonic())
            return {"output": "late", "usage": {}}

        b = ProviderHandler(fn=slow, provides_for=("ShadowProvider", "messages"))  # type: ignore[arg-type]
        _use(client)
        a = _Recorder("TestProvider", "real answer")
        await config(
            key="flag", handler=[a.handler, b], shadow_timeout_seconds=0.05
        ).invoke("hi", CONTEXT)
        await sr._wait_for_shadows_for_testing()
        elapsed = ended[0] - started[0]
        assert 0.04 <= elapsed < 0.5
        names = [e[0] for e in _shadow_events(client)]
        assert names.count("$ld:ai-shadow:generation:error") == 1
        assert "$ld:ai-shadow:generation:success" not in names

    async def test_handler_timeout_error_is_an_ordinary_failure(self) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        b = _Recorder("ShadowProvider", error=TimeoutError("provider timeout"))
        result = await run_shadow(task, [b.handler])
        names = [e[0] for e in _shadow_events(client)]
        assert result.error == "provider timeout"
        assert names.count("$ld:ai-shadow:generation:error") == 1

    async def test_shutdown_cancels_running_shadows(self) -> None:
        _use(_make_client(_variation_a()))
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider", sleep_s=5)
        await config(key="flag", handler=[a.handler, b.handler]).invoke("hi", CONTEXT)
        running = list(sr._running)
        assert running
        await shutdown()
        assert not sr._running
        await asyncio.gather(*running, return_exceptions=True)
        assert all(t.cancelled() for t in running)

    def test_shutdown_hook_is_registered(self) -> None:
        assert "Shadow requests" in _hooks

    async def test_background_shadows_report_only_config_usage(self) -> None:
        client = _make_client(_variation_a())
        await _invoke(client)
        assert _usage_helpers(client) == ["client.config.invoke"]


class TestDeferred:
    async def test_skip_shadows_returns_each_sampled_shadow_and_nothing_runs(
        self,
    ) -> None:
        shadows = {"fallthrough": [_entry(id="one"), _entry(id="two")]}
        client = _make_client(_variation_a(shadows))
        response, a, b = await _invoke(client, skip_shadows=True)
        assert len(a.calls) == 1
        assert b.calls == []
        tasks = response.shadow_tasks
        assert all(isinstance(t, ShadowTask) for t in tasks)
        assert [t.shadow_request_id for t in tasks] == ["one", "two"]
        assert _shadow_events(client) == []
        assert not sr._running

    async def test_task_copies_the_context(self) -> None:
        client = _make_client(_variation_a())
        _use(client)
        context: dict[str, Any] = {
            "kind": "multi",
            "user": {"key": "u1", "name": "Ann"},
        }
        response = await config(
            key="flag",
            handler=[
                _Recorder("TestProvider", "a").handler,
                _Recorder("ShadowProvider", "b").handler,
            ],
            skip_shadows=True,
        ).invoke("hi", context)
        tasks = response.shadow_tasks
        context["user"]["key"] = "someone-else"
        assert tasks[0].user_context == {
            "kind": "multi",
            "user": {"key": "u1", "name": "Ann"},
        }

    async def test_served_response_survives_a_failure_building_shadows(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _make_client(_variation_a())
        _use(client)
        context: dict[str, Any] = {
            "kind": "user",
            "key": "u1",
            "lock": threading.Lock(),
        }
        with caplog.at_level(logging.WARNING, logger=sr.logger.name):
            response = await config(
                key="flag",
                handler=[
                    _Recorder("TestProvider", "real answer").handler,
                    _Recorder("ShadowProvider", "b").handler,
                ],
                skip_shadows=True,
            ).invoke("hi", context)
        assert response.response == "real answer"
        assert response.shadow_tasks == []
        assert caplog.messages

    async def test_task_is_self_contained_and_survives_pickle(self) -> None:
        history = [{"role": "user", "content": "earlier"}]
        response, _, _ = await _invoke(
            _make_client(_variation_a()),
            user_input="question",
            history=history,
            skip_shadows=True,
            shadow_timeout_seconds=12.5,
        )
        task = response.shadow_tasks[0]
        restored = pickle.loads(pickle.dumps(task))
        assert restored == task
        assert restored.config_key == "flag"
        assert restored.shadow_request_id == "shadow-1"
        assert restored.shadow_meta["variationKey"] == "b"
        assert "tools" not in restored.shadow_config
        assert restored.user_input == "question"
        assert restored.history == history
        assert restored.variables == {"topic": "x"}
        assert restored.user_context == CONTEXT
        assert restored.timeout_seconds == 12.5
        assert restored.track_data["runId"] == response.track_data["runId"]
        assert restored.span_attributes["launchdarkly.is_shadow"] is True
        with pytest.raises(dataclasses.FrozenInstanceError):
            task.timeout_seconds = 1  # type: ignore[misc]

    async def test_run_shadow_matches_background_mode(self) -> None:
        deferred_client = _make_client(_variation_a())
        task = await _deferred_task(deferred_client)
        result = await run_shadow(task, [_Recorder("ShadowProvider").handler])
        assert isinstance(result, ShadowResult)
        assert result.error is None
        assert result.usage["total"] == 5
        assert result.track_data["isShadow"] is True
        deferred = _without_run_id(_shadow_events(deferred_client))

        lifecycle_module._reset_for_testing()
        background_client = _make_client(_variation_a())
        await _invoke(background_client)
        background = _without_run_id(_shadow_events(background_client))
        assert deferred == background

    async def test_run_shadow_never_raises(self) -> None:
        task = await _deferred_task(_make_client(_variation_a()))
        failed = await run_shadow(
            task, [_Recorder("ShadowProvider", error=RuntimeError("boom")).handler]
        )
        unrouted = await run_shadow(task, [])
        assert failed.error == "boom"
        assert unrouted.error
        for result in (failed, unrouted):
            assert result.track_data["configKey"] == "flag"
            assert result.track_data["variationKey"] == "b"
            assert result.track_data["providerName"] == "ShadowProvider"
            assert SHADOW_FIELDS <= set(result.track_data)
            assert result.track_data["runId"] == task.track_data["runId"]

    async def test_task_carries_the_conversation_id(self) -> None:
        client = _make_client(_variation_a())
        with conversation_id("conv-1"):
            task = await _deferred_task(client)
        assert task.conversation_id == "conv-1"
        assert pickle.loads(pickle.dumps(task)).conversation_id == "conv-1"
        b = _Recorder("ShadowProvider")
        await run_shadow(task, [b.handler])
        assert b.calls[0]["conversation_id"] == "conv-1"

    async def test_task_without_a_bound_conversation_id(self) -> None:
        task = await _deferred_task(_make_client(_variation_a()))
        assert task.conversation_id is None
        b = _Recorder("ShadowProvider")
        await run_shadow(task, [b.handler])
        assert b.calls[0]["conversation_id"] is None

    async def test_task_without_an_id_ignores_the_workers_conversation(self) -> None:
        task = await _deferred_task(_make_client(_variation_a()))
        b = _Recorder("ShadowProvider")
        with conversation_id("worker-conversation"):
            await run_shadow(task, [b.handler])
        assert b.calls[0]["conversation_id"] is None

    async def test_task_id_replaces_the_workers_conversation(self) -> None:
        client = _make_client(_variation_a())
        with conversation_id("conv-1"):
            task = await _deferred_task(client)
        b = _Recorder("ShadowProvider")
        with conversation_id("worker-conversation"):
            await run_shadow(task, [b.handler])
        assert b.calls[0]["conversation_id"] == "conv-1"

    async def test_run_shadow_reports_usage(self) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        await run_shadow(task, [_Recorder("ShadowProvider").handler])
        assert "client.runShadow" in _usage_helpers(client)


class TestEvents:
    async def test_shadow_events_describe_the_shadow_variation(self) -> None:
        client = _make_client(_variation_a())
        response, _, _ = await _invoke(client)
        events = _shadow_events(client)
        assert {e[0] for e in events} >= {
            "$ld:ai-shadow:duration:total",
            "$ld:ai-shadow:generation:success",
            "$ld:ai-shadow:tokens:total",
        }
        data = events[0][1]
        assert data["configKey"] == "flag"
        assert data["variationKey"] == "b"
        assert data["version"] == 7
        assert data["modelName"] == "claude-x"
        assert data["providerName"] == "ShadowProvider"
        assert data["modelKey"] == "claude"
        assert data["modelVersion"] == 2
        assert data["runId"] == response.track_data["runId"]
        assert data["isShadow"] is True
        assert data["primaryVariationKey"] == "a"
        assert data["shadowRequestId"] == "shadow-1"
        assert data["ownerKind"] == "member"
        assert data["ownerId"] == "member-1"

    async def test_nothing_is_added_to_primary_events(self) -> None:
        client = _make_client(_variation_a())
        response, _, _ = await _invoke(client)
        assert not (SHADOW_FIELDS & set(response.track_data))
        for _, data in _real_events(client):
            assert not (SHADOW_FIELDS & set(data))

    async def test_shadow_span_attributes_reach_the_root_span(
        self, mock_span: MagicMock
    ) -> None:
        _, _, b = await _invoke(_make_client(_variation_a()))
        set_ld_span_attributes(mock_span, b.calls[0]["variables"])
        mock_span.set_attribute.assert_any_call("launchdarkly.is_shadow", True)
        mock_span.set_attribute.assert_any_call(
            "launchdarkly.shadow.request.id", "shadow-1"
        )
        mock_span.set_attribute.assert_any_call(
            "launchdarkly.shadow.primary.variation.key", "a"
        )

    async def test_shadow_root_span_has_no_feature_flag_event(self) -> None:
        _, a, b = await _invoke(_make_client(_variation_a()))
        primary_span, shadow_span = MagicMock(), MagicMock()
        set_ld_span_attributes(primary_span, a.calls[0]["variables"])
        set_ld_span_attributes(shadow_span, b.calls[0]["variables"])
        assert "feature_flag" in [
            c[0][0] for c in primary_span.add_event.call_args_list
        ]
        shadow_span.add_event.assert_not_called()

    async def test_shadow_root_keeps_the_environment_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LD_ENVIRONMENT_ID", "env-123")
        _span_exporter.clear()
        await _invoke(
            _make_client(_variation_a()),
            a=_SpanRecorder("TestProvider", "real answer"),
            b=_SpanRecorder("ShadowProvider", "shadow answer"),
        )
        served, shadow = _root_spans()
        assert (served.attributes or {})["launchdarkly.environment.id"] == "env-123"
        (event,) = [e for e in served.events if e.name == "feature_flag"]
        assert (event.attributes or {})["feature_flag.set.id"] == "env-123"
        assert (shadow.attributes or {})["launchdarkly.environment.id"] == "env-123"
        assert [e.name for e in shadow.events if e.name == "feature_flag"] == []

    async def test_unknown_environment_id_is_omitted_on_both_roots(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LD_ENVIRONMENT_ID", raising=False)
        _span_exporter.clear()
        await _invoke(
            _make_client(_variation_a()),
            a=_SpanRecorder("TestProvider", "real answer"),
            b=_SpanRecorder("ShadowProvider", "shadow answer"),
        )
        for span in _root_spans():
            assert "launchdarkly.environment.id" not in (span.attributes or {})
            for e in span.events:
                assert "feature_flag.set.id" not in (e.attributes or {})

    async def test_template_variables_cannot_set_span_attributes(
        self, mock_span: MagicMock
    ) -> None:
        _use(_make_client(_variation_a(shadows={})))
        a = _Recorder("TestProvider", "real answer")
        await config(key="flag", handler=a.handler).invoke(
            "hi", CONTEXT, {"__ld_span": {"launchdarkly.is_shadow": True}}
        )
        set_ld_span_attributes(mock_span, a.calls[0]["variables"])
        names = [c[0][0] for c in mock_span.set_attribute.call_args_list]
        assert "launchdarkly.is_shadow" not in names

    async def test_template_variables_cannot_skip_the_feature_flag_event(
        self, mock_span: MagicMock
    ) -> None:
        _use(_make_client(_variation_a(shadows={})))
        a = _Recorder("TestProvider", "real answer")
        await config(key="flag", handler=a.handler).invoke(
            "hi", CONTEXT, {"__ld_no_feature_flag_event": True}
        )
        set_ld_span_attributes(mock_span, a.calls[0]["variables"])
        assert "feature_flag" in [c[0][0] for c in mock_span.add_event.call_args_list]


class TestFailureEdges:
    async def test_handler_that_swallows_cancellation_is_still_a_timeout(self) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        task = dataclasses.replace(task, timeout_seconds=0.05)

        async def swallows(*args: Any) -> dict[str, Any]:
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                pass
            return {"output": "late", "usage": {}}

        handler = ProviderHandler(
            fn=swallows, provides_for=("ShadowProvider", "messages")
        )  # type: ignore[arg-type]
        result = await run_shadow(task, [handler])
        names = [e[0] for e in _shadow_events(client)]
        assert result.error == "timeout"
        assert "$ld:ai-shadow:generation:success" not in names
        assert names.count("$ld:ai-shadow:generation:error") == 1

    async def test_error_without_a_message_uses_the_type_name(self) -> None:
        task = await _deferred_task(_make_client(_variation_a()))
        result = await run_shadow(
            task, [_Recorder("ShadowProvider", error=TimeoutError()).handler]
        )
        assert result.error == "TimeoutError"

    def test_rate_above_one_is_treated_as_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        top = SimpleNamespace(hexdigest=lambda: "f" * 40)
        monkeypatch.setattr(sr.hashlib, "sha1", lambda *a, **k: top)
        assert sr._in_sample("shadow-1", CONTEXT, 1.0)
        assert sr._in_sample("shadow-1", CONTEXT, 1.5)
        assert not sr._in_sample("shadow-1", CONTEXT, 0.999)

    async def test_failed_served_call_hands_over_no_task(self) -> None:
        _use(_make_client(_variation_a()))
        b = _Recorder("ShadowProvider")
        failing = _Recorder("TestProvider", error=RuntimeError("primary failed"))
        with pytest.raises(RuntimeError):
            await config(
                key="flag",
                handler=[failing.handler, b.handler],
                skip_shadows=True,
            ).invoke("hi", CONTEXT)
        await sr._wait_for_shadows_for_testing()
        assert b.calls == []

    async def test_abandoned_stream_starts_no_shadow(self) -> None:
        client = _use(_make_client(_variation_a()))
        b = _Recorder("ShadowProvider")
        for skip_shadows in (False, True):
            stream = config(
                key="flag",
                handler=[_Recorder("TestProvider", "real answer").handler, b.handler],
                skip_shadows=skip_shadows,
            ).stream("hi", CONTEXT)
            async with aclosing(stream):
                async for _ in stream:
                    break
        await sr._wait_for_shadows_for_testing()
        assert b.calls == []
        assert _shadow_events(client) == []

    async def test_failing_shadow_leaves_served_events_unchanged(self) -> None:
        with_shadow = _make_client(_variation_a())
        await _invoke(
            with_shadow, b=_Recorder("ShadowProvider", error=RuntimeError("boom"))
        )
        lifecycle_module._reset_for_testing()
        without_shadow = _make_client(_variation_a(shadows={}))
        await _invoke(without_shadow)
        assert _without_run_id(_real_events(with_shadow)) == _without_run_id(
            _events(without_shadow)
        )

    async def test_shadow_with_malformed_tools_still_runs(self) -> None:
        variation = _variation_b()
        variation["tools"] = "not-a-tools-map"
        _, _, b = await _invoke(_make_client(_variation_a(variations={"b": variation})))
        assert len(b.calls) == 1
        assert "tools" not in b.calls[0]["config"]


JUDGE_VERDICT = '{"score": 0.8, "reasoning": "good"}'


def _judge_variation() -> dict[str, Any]:
    return {
        "_ldMeta": {
            "enabled": True,
            "variationKey": "jv",
            "version": 1,
            "mode": "judge",
        },
        "model": {"name": "judge-model"},
        "provider": {"name": "JudgeProvider"},
        "instructions": "Judge.",
        "evaluationMetricKey": "judge-score",
    }


def _judged_client(
    b_rate: float = 1, a_judged: bool = False
) -> tuple[MagicMock, dict[str, Any]]:
    value = _variation_a(
        variations={"b": _variation_b(judges=[{"key": "j", "samplingRate": b_rate}])}
    )
    if a_judged:
        value["judgeConfiguration"] = {"judges": [{"key": "j", "samplingRate": 1}]}
    client = _make_client(value)

    async def variation(key: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return _judge_variation() if key == "j" else value

    client.variation = AsyncMock(side_effect=variation)
    return client, value


def _judge_events(client: MagicMock) -> list[dict[str, Any]]:
    return [
        d
        for n, d in _events(client)
        if n in ("judge-score", "$ld:ai-shadow:judge-score")
    ]


async def _invoke_judged(
    client: MagicMock,
    *,
    b: _Recorder | None = None,
    judge: _Recorder | None = None,
    **shadow_args: Any,
) -> tuple[Any, _Recorder, _Recorder, _Recorder]:
    _use(client)
    a = _Recorder("TestProvider", "real answer")
    b = b or _Recorder("ShadowProvider", "shadow answer")
    judge = judge or _Recorder("JudgeProvider", JUDGE_VERDICT)
    response = await config(
        key="flag", handler=[a.handler, b.handler, judge.handler], **shadow_args
    ).invoke("question", CONTEXT)
    await sr._wait_for_shadows_for_testing()
    return response, a, b, judge


class TestShadowFailureTracking:
    """Shadows follow config()'s failure rules through the same path, under
    ``$ld:ai-shadow:`` keys: a failed, timed-out or cancelled shadow tracks its error and
    duration once, plus the tokens its handler had already spent."""

    @staticmethod
    def _spending(
        *, error: BaseException | None = None, sleep_s: float = 0
    ) -> ProviderHandler:
        async def fn(
            cfg: Any, user_input: Any, tools: Any, variables: Any, history: Any = None
        ) -> dict[str, Any]:
            try:
                if sleep_s:
                    await asyncio.sleep(sleep_s)
                if error is not None:
                    raise error
            finally:
                launchdarkly_ai_server._report_spent_usage(
                    variables, {"input_tokens": 6, "output_tokens": 3}
                )
            return {
                "output": "shadow",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }

        return ProviderHandler(fn=fn, provides_for=("ShadowProvider", "messages"))  # type: ignore[arg-type]

    @staticmethod
    def _shadow_names(client: MagicMock) -> list[str]:
        return [e[0] for e in _shadow_events(client)]

    def _assert_spent(self, client: MagicMock) -> None:
        events = {
            c[0][0]: c[0][3]
            for c in client.track.call_args_list
            if c[0][0].startswith("$ld:ai-shadow:tokens:")
        }
        assert events == {
            "$ld:ai-shadow:tokens:total": 9,
            "$ld:ai-shadow:tokens:input": 6,
            "$ld:ai-shadow:tokens:output": 3,
        }
        names = self._shadow_names(client)
        for key in events:
            assert names.count(key) == 1

    async def test_a_failed_shadow_sends_the_tokens_it_spent(self) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        served = _real_events(client)
        result = await run_shadow(
            task, [self._spending(error=RuntimeError("second turn"))]
        )
        names = self._shadow_names(client)
        assert result.error == "second turn"
        assert names.count("$ld:ai-shadow:generation:error") == 1
        assert names.count("$ld:ai-shadow:duration:total") == 1
        self._assert_spent(client)
        assert _real_events(client) == served

    async def test_a_timed_out_shadow_sends_the_tokens_it_spent(self) -> None:
        client = _make_client(_variation_a())
        task = dataclasses.replace(await _deferred_task(client), timeout_seconds=0.05)
        result = await run_shadow(task, [self._spending(sleep_s=1)])
        names = self._shadow_names(client)
        assert result.error == "timeout"
        assert names.count("$ld:ai-shadow:generation:error") == 1
        self._assert_spent(client)

    async def test_a_timed_out_shadow_ends_its_span_cancelled(self) -> None:
        # The deadline reaches the handler as a CancelledError, so its root span ends
        # the way any cancelled run's does, while the result names the timeout.
        async def fn(
            cfg: Any, user_input: Any, tools: Any, variables: Any, history: Any = None
        ) -> dict[str, Any]:
            span = _span_provider.get_tracer("test").start_span("invoke_agent")
            try:
                await asyncio.sleep(1)
                return {"output": "shadow"}
            finally:
                launchdarkly_ai_server.end_unfinished_spans(span)

        client = _make_client(_variation_a())
        task = dataclasses.replace(await _deferred_task(client), timeout_seconds=0.05)
        _span_exporter.clear()
        handler = ProviderHandler(fn=fn, provides_for=("ShadowProvider", "messages"))  # type: ignore[arg-type]
        result = await run_shadow(task, [handler])
        assert result.error == "timeout"
        [span] = _span_exporter.get_finished_spans()
        attributes = span.attributes or {}
        assert span.status.status_code is StatusCode.ERROR
        assert attributes.get("error.type") == "cancelled"
        assert attributes.get("launchdarkly.run.cancelled") is True
        _span_exporter.clear()

    async def test_a_cancelled_shadow_is_a_failure(self) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        running = asyncio.create_task(run_shadow(task, [self._spending(sleep_s=5)]))
        await asyncio.sleep(0.01)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        names = self._shadow_names(client)
        assert names.count("$ld:ai-shadow:generation:error") == 1
        assert names.count("$ld:ai-shadow:duration:total") == 1
        self._assert_spent(client)
        assert "$ld:ai:generation:error" not in [n for n, _ in _real_events(client)]


class TestJudges:
    async def test_judge_scores_the_shadow_response(self) -> None:
        client, _ = _judged_client()
        response, _, b, judge = await _invoke_judged(client)
        assert response.response == "real answer"
        assert len(b.calls) == 1
        assert len(judge.calls) == 1
        assert judge.calls[0]["variables"]["response_to_evaluate"] == "shadow answer"
        assert judge.calls[0]["variables"]["input"] == "question"

    async def test_judge_runs_after_the_caller_returns(self) -> None:
        client, _ = _judged_client()
        _use(client)
        a = _Recorder("TestProvider", "real answer")
        b = _Recorder("ShadowProvider", "shadow answer")
        judge = _Recorder("JudgeProvider", JUDGE_VERDICT)
        await config(key="flag", handler=[a.handler, b.handler, judge.handler]).invoke(
            "question", CONTEXT
        )
        assert judge.calls == []
        await sr._wait_for_shadows_for_testing()
        assert len(judge.calls) == 1

    async def test_shadow_judge_event_is_tracked_under_the_shadow(self) -> None:
        client, _ = _judged_client(a_judged=True)
        await _invoke_judged(client)
        shadow = [d for d in _judge_events(client) if d.get("isShadow")]
        real = [d for d in _judge_events(client) if not d.get("isShadow")]
        assert len(shadow) == 1
        assert len(real) == 1
        assert shadow[0]["variationKey"] == "b"
        assert shadow[0]["shadowRequestId"] == "shadow-1"
        assert shadow[0]["primaryVariationKey"] == "a"
        assert shadow[0]["judgeConfigKey"] == "j"
        assert shadow[0]["ownerKind"] == "member"
        assert shadow[0]["ownerId"] == "member-1"
        assert shadow[0]["runId"] == real[0]["runId"]
        assert not SHADOW_FIELDS & real[0].keys()

    async def test_shadow_handler_receives_the_judge_configuration(self) -> None:
        client, _ = _judged_client()
        _, _, b, _ = await _invoke_judged(client)
        assert b.calls[0]["config"]["judgeConfiguration"] == {
            "judges": [{"key": "j", "samplingRate": 1}]
        }

    async def test_no_judge_without_a_matching_shadow_handler(self) -> None:
        client, _ = _judged_client()
        _use(client)
        a = _Recorder("TestProvider", "real answer")
        judge = _Recorder("JudgeProvider", JUDGE_VERDICT)
        response = await config(key="flag", handler=[a.handler, judge.handler]).invoke(
            "question", CONTEXT
        )
        await sr._wait_for_shadows_for_testing()
        assert response.response == "real answer"
        assert judge.calls == []
        assert _judge_events(client) == []
        assert _shadow_events(client) == []

    async def test_judge_sees_the_tasks_conversation_id(self) -> None:
        client, _ = _judged_client()
        with conversation_id("conv-1"):
            task = await _deferred_task_judged(client)
        b = _Recorder("ShadowProvider", "shadow answer")
        judge = _Recorder("JudgeProvider", JUDGE_VERDICT)
        with conversation_id("worker-conversation"):
            await run_shadow(task, [b.handler, judge.handler])
        assert b.calls[0]["conversation_id"] == "conv-1"
        assert judge.calls[0]["conversation_id"] == "conv-1"

    async def test_no_judge_without_a_live_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        init = AsyncMock()
        monkeypatch.setattr(lifecycle_module, "init_client", init)
        monkeypatch.setattr(sr, "_existing_client", lambda: None)
        judge = _Recorder("JudgeProvider", JUDGE_VERDICT)
        result = await run_shadow(
            task, [_Recorder("ShadowProvider", "shadow answer").handler, judge.handler]
        )
        assert result.error is None
        assert judge.calls == []
        assert result.judge_results is None
        init.assert_not_awaited()

    async def test_shadow_judges_never_start_a_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        init = AsyncMock()
        monkeypatch.setattr(lifecycle_module, "init_client", init)
        lifecycle_module._set_client_for_testing(None)
        with pytest.raises(RuntimeError):
            await lifecycle_module._extract_existing_variation("j", CONTEXT)
        init.assert_not_awaited()

    @pytest.mark.parametrize(("rate", "runs"), [(0, 0), (1, 1)])
    async def test_judge_sampling_rate_applies(self, rate: float, runs: int) -> None:
        client, _ = _judged_client(b_rate=rate)
        _, _, b, judge = await _invoke_judged(client)
        assert len(b.calls) == 1
        assert len(judge.calls) == runs
        assert len(_judge_events(client)) == runs

    @pytest.mark.parametrize(
        "b",
        [
            _Recorder("ShadowProvider", error=RuntimeError("boom")),
            _Recorder("ShadowProvider", sleep_s=1),
        ],
        ids=["error", "timeout"],
    )
    async def test_no_judge_when_the_shadow_fails(self, b: _Recorder) -> None:
        client, _ = _judged_client()
        _, _, _, judge = await _invoke_judged(client, b=b, shadow_timeout_seconds=0.05)
        assert judge.calls == []
        assert _judge_events(client) == []

    async def test_judge_failure_is_not_a_shadow_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        judge = _Recorder("JudgeProvider", "not json")
        with caplog.at_level(logging.ERROR):
            result = await run_shadow(
                task,
                [_Recorder("ShadowProvider", "shadow answer").handler, judge.handler],
            )
        assert len(judge.calls) == 1
        assert result.error is None
        assert result.judge_results is None
        assert "$ld:ai-shadow:generation:success" in [
            e[0] for e in _shadow_events(client)
        ]
        assert any("Judge 'j' failed" in m for m in caplog.messages)

    async def test_one_judge_failing_leaves_the_others_scoring(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        value = _variation_a(
            variations={
                "b": _variation_b(
                    judges=[
                        {"key": "failing", "samplingRate": 1},
                        {"key": "j", "samplingRate": 1},
                    ]
                )
            }
        )
        client = _make_client(value)
        failing = {**_judge_variation(), "provider": {"name": "FailingProvider"}}

        async def variation(key: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if key == "failing":
                return failing
            return _judge_variation() if key == "j" else value

        client.variation = AsyncMock(side_effect=variation)
        task = await _deferred_task_judged(client)
        broken = _Recorder("FailingProvider", error=RuntimeError("provider down"))
        judge = _Recorder("JudgeProvider", JUDGE_VERDICT)
        with caplog.at_level(logging.ERROR):
            result = await run_shadow(
                task,
                [
                    _Recorder("ShadowProvider", "shadow answer").handler,
                    broken.handler,
                    judge.handler,
                ],
            )
        assert len(broken.calls) == 1
        assert len(judge.calls) == 1
        assert result.error is None
        assert result.judge_results is not None
        assert set(result.judge_results) == {"j"}
        assert len(_judge_events(client)) == 1
        assert any("Judge 'failing' failed" in m for m in caplog.messages)

    async def test_timeout_does_not_cover_judges(self) -> None:
        client, _ = _judged_client()
        task = dataclasses.replace(
            await _deferred_task_judged(client), timeout_seconds=0.2
        )
        judge = _Recorder("JudgeProvider", JUDGE_VERDICT, sleep_s=0.3)
        result = await run_shadow(
            task, [_Recorder("ShadowProvider", "shadow answer").handler, judge.handler]
        )
        assert result.error is None
        assert result.judge_results is not None
        assert result.judge_results["j"].score == 0.8

    async def test_result_carries_judge_results_only_when_a_judge_ran(self) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        handlers = [
            _Recorder("ShadowProvider", "shadow answer").handler,
            _Recorder("JudgeProvider", JUDGE_VERDICT).handler,
        ]
        judged = await run_shadow(task, handlers)
        assert judged.judge_results is not None
        assert judged.judge_results["j"].score == 0.8
        assert "shadow answer" not in repr(judged)

        unjudged = await run_shadow(
            await _deferred_task(_make_client(_variation_a())), handlers
        )
        assert unjudged.judge_results is None

    async def test_skip_judges_applies_to_the_served_variation_only(self) -> None:
        client, _ = _judged_client(a_judged=True)
        response, _, _, judge = await _invoke_judged(client, skip_judges=True)
        assert response.judge_tasks is not None
        assert len(judge.calls) == 1
        assert [d.get("isShadow") for d in _judge_events(client)] == [True]

    async def test_deferred_and_background_emit_the_same_judge_events(self) -> None:
        background, _ = _judged_client()
        await _invoke_judged(background)

        deferred, _ = _judged_client()
        task = await _deferred_task_judged(deferred)
        deferred.track.reset_mock()
        await run_shadow(
            task,
            [
                _Recorder("ShadowProvider", "shadow answer").handler,
                _Recorder("JudgeProvider", JUDGE_VERDICT).handler,
            ],
        )
        assert _without_run_id(_shadow_events(background)) == _without_run_id(
            _shadow_events(deferred)
        )

    async def test_judged_task_survives_pickle(self) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        assert pickle.loads(pickle.dumps(task)) == task
        assert task.shadow_config["judgeConfiguration"]["judges"][0]["key"] == "j"


async def _deferred_task_judged(client: MagicMock) -> ShadowTask:
    response, _, _, _ = await _invoke_judged(client, skip_shadows=True)
    assert len(response.shadow_tasks) == 1
    return response.shadow_tasks[0]


def _calls(client: MagicMock) -> list[tuple[str, dict[str, Any]]]:
    return [(c[0][0], c[0][2]) for c in client.track.call_args_list]


def _keys(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [n for n, _ in events if n not in BOOKKEEPING]


def _expected_shadow_key(key: str) -> str:
    if key.startswith("$ld:ai-shadow:"):
        return key
    if key.startswith("$ld:ai:"):
        return "$ld:ai-shadow:" + key[len("$ld:ai:") :]
    return "$ld:ai-shadow:" + key


def _key_client(metric_key: str = "judge-score", *, a_judged: bool = True) -> MagicMock:
    """A client whose served variation A and shadow variation B each have one
    judge ``j`` at rate 1, scored on *metric_key*."""
    judge = {**_judge_variation(), "evaluationMetricKey": metric_key}
    value = _variation_a(
        variations={"b": _variation_b(judges=[{"key": "j", "samplingRate": 1}])}
    )
    if a_judged:
        value["judgeConfiguration"] = {"judges": [{"key": "j", "samplingRate": 1}]}
    client = _make_client(value)

    async def variation(key: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return judge if key == "j" else value

    client.variation = AsyncMock(side_effect=variation)
    return client


def _b_outcome(outcome: str) -> _Recorder:
    if outcome == "failure":
        return _Recorder("ShadowProvider", error=RuntimeError("boom"))
    if outcome == "timeout":
        return _Recorder("ShadowProvider", sleep_s=1)
    return _Recorder("ShadowProvider", "shadow answer")


async def _config_keys(
    variation: dict[str, Any], outcome: str, metric_key: str = "judge-score"
) -> list[str]:
    """The keys ``config().invoke()`` sends running *variation* with one judge,
    for *outcome*. A timeout is a handler failure to ``config()``."""
    lifecycle_module._reset_for_testing()
    judge = {**_judge_variation(), "evaluationMetricKey": metric_key}
    client = _make_client(variation)

    async def resolve(key: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return judge if key == "j" else variation

    client.variation = AsyncMock(side_effect=resolve)
    _use(client)
    provider = variation["provider"]["name"]
    handler = (
        _Recorder(provider, error=RuntimeError("boom"))
        if outcome != "success"
        else _Recorder(provider, "shadow answer")
    )
    with contextlib.suppress(Exception):
        await config(
            key="flag",
            handler=[
                handler.handler,
                _Recorder("JudgeProvider", JUDGE_VERDICT).handler,
            ],
        ).invoke("question", CONTEXT)
    keys = _keys(_calls(client))
    lifecycle_module._reset_for_testing()
    return keys


def _b_as_served() -> dict[str, Any]:
    b = _variation_b(judges=[{"key": "j", "samplingRate": 1}])
    return {k: v for k, v in b.items() if k != "tools"}


def _a_as_served() -> dict[str, Any]:
    a = _variation_a()
    a.pop("shadowConfiguration")
    a["judgeConfiguration"] = {"judges": [{"key": "j", "samplingRate": 1}]}
    return a


async def _background_run(
    outcome: str, metric_key: str = "judge-score"
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]], Any]:
    """Runs A with one judge and a background B with one judge. Returns A's
    events, the events sent once A returned (the shadow's), and A's response."""
    client = _use(_key_client(metric_key))
    instance = config(
        key="flag",
        handler=[
            _Recorder("TestProvider", "real answer").handler,
            _b_outcome(outcome).handler,
            _Recorder("JudgeProvider", JUDGE_VERDICT).handler,
        ],
        shadow_timeout_seconds=0.05,
    )
    response = await instance.invoke("question", CONTEXT)
    served = len(client.track.call_args_list)
    await sr._wait_for_shadows_for_testing()
    calls = _calls(client)
    return calls[:served], calls[served:], response


async def _deferred_run(
    outcome: str, metric_key: str = "judge-score"
) -> list[tuple[str, dict[str, Any]]]:
    """Builds a task for B with one judge and returns every event ``run_shadow``
    sends for it."""
    events, _ = await _deferred_run_with_response(outcome, metric_key)
    return events


async def _deferred_run_with_response(
    outcome: str, metric_key: str = "judge-score"
) -> tuple[list[tuple[str, dict[str, Any]]], Any]:
    """``_deferred_run``, also returning A's response."""
    client = _use(_key_client(metric_key, a_judged=False))
    response = await config(
        key="flag",
        handler=[
            _Recorder("TestProvider", "real answer").handler,
            _Recorder("ShadowProvider").handler,
        ],
        skip_shadows=True,
    ).invoke("question", CONTEXT)
    task = dataclasses.replace(response.shadow_tasks[0], timeout_seconds=0.05)
    client.track.reset_mock()
    await run_shadow(
        task,
        [
            _b_outcome(outcome).handler,
            _Recorder("JudgeProvider", JUDGE_VERDICT).handler,
        ],
    )
    return _calls(client), response


def _is_run_shadow_usage(event: tuple[str, dict[str, Any]]) -> bool:
    name, data = event
    return name == "$ld:ai:sdk:usage" and data.get("helper") == "client.runShadow"


OUTCOMES = ["success", "failure", "timeout"]


class TestShadowEventKeys:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("$ld:ai:tokens:input", "$ld:ai-shadow:tokens:input"),
            ("$ld:ai:generation:error", "$ld:ai-shadow:generation:error"),
            ("$ld:ai:judge:relevance", "$ld:ai-shadow:judge:relevance"),
            ("my-relevance", "$ld:ai-shadow:my-relevance"),
            ("$ld:ai-shadow:tokens:input", "$ld:ai-shadow:tokens:input"),
            ("$ld:ai:shadow:x", "$ld:ai-shadow:shadow:x"),
            ("$ld:aix", "$ld:ai-shadow:$ld:aix"),
        ],
    )
    def test_key_mapping(self, key: str, expected: str) -> None:
        assert sr._shadow_event_key(key) == expected

    @pytest.mark.parametrize("outcome", OUTCOMES)
    async def test_background_shadow_keys(self, outcome: str) -> None:
        served, shadow, _ = await _background_run(outcome)
        shadow_keys = _keys(shadow)
        assert shadow_keys
        assert not [k for k in shadow_keys if k.startswith("$ld:ai:")]
        expected = await _config_keys(_b_as_served(), outcome)
        assert shadow_keys == [_expected_shadow_key(k) for k in expected]
        if outcome == "success":
            assert shadow_keys.count("$ld:ai-shadow:generation:success") == 2
            assert shadow_keys[-1] == "$ld:ai-shadow:judge-score"
        else:
            assert shadow_keys == [
                "$ld:ai-shadow:duration:total",
                "$ld:ai-shadow:generation:error",
            ]

        served_keys = _keys(served)
        assert served_keys == await _config_keys(_a_as_served(), "success")
        assert not [k for k in served_keys if k.startswith("$ld:ai-shadow:")]

    @pytest.mark.parametrize("outcome", OUTCOMES)
    async def test_run_shadow_keys(self, outcome: str) -> None:
        events = await _deferred_run(outcome)
        stray = [
            n
            for n, d in events
            if n.startswith("$ld:ai:") and not _is_run_shadow_usage((n, d))
        ]
        assert stray == []
        assert any(_is_run_shadow_usage(e) for e in events)
        expected = await _config_keys(_b_as_served(), outcome)
        assert _keys(events) == [_expected_shadow_key(k) for k in expected]

    async def test_background_and_deferred_send_the_same_keys(self) -> None:
        _, background, _ = await _background_run("success")
        lifecycle_module._reset_for_testing()
        reset_sdk_usage()
        deferred = await _deferred_run("success")
        assert _keys(background) == _keys(deferred)

    @pytest.mark.parametrize(
        ("metric_key", "sent"),
        [
            ("my-relevance", "$ld:ai-shadow:my-relevance"),
            ("$ld:ai:judge:relevance", "$ld:ai-shadow:judge:relevance"),
            ("$ld:ai-shadow:judge:relevance", "$ld:ai-shadow:judge:relevance"),
        ],
    )
    async def test_judge_score_key(self, metric_key: str, sent: str) -> None:
        served, shadow, response = await _background_run("success", metric_key)
        scores = [(n, d) for n, d in shadow if "judgeConfigKey" in d]
        assert [n for n, _ in scores] == [sent]
        data = scores[0][1]
        assert data["isShadow"] is True
        assert data["variationKey"] == "b"
        assert data["runId"] == response.track_data["runId"]
        assert SHADOW_FIELDS <= data.keys()

        a_scores = [(n, d) for n, d in served if "judgeConfigKey" in d]
        assert [n for n, _ in a_scores] == [metric_key]
        assert not SHADOW_FIELDS & a_scores[0][1].keys()

        deferred = await _deferred_run("success", metric_key)
        assert [n for n, d in deferred if "judgeConfigKey" in d] == [sent]

    @pytest.mark.parametrize("mode", ["background", "deferred"])
    async def test_judge_call_events_are_shadow_events(self, mode: str) -> None:
        if mode == "background":
            served, shadow, response = await _background_run("success")
        else:
            served = []
            shadow, response = await _deferred_run_with_response("success")
        a_run_id = response.track_data["runId"]
        shadow = [(n, d) for n, d in shadow if n not in BOOKKEEPING]

        # B's run events and the judge's score: B's configKey and variationKey,
        # and A's runId.
        b_run = [
            (n, d)
            for n, d in shadow
            if d.get("configKey") == "flag" and "judgeConfigKey" not in d
        ]
        score = [(n, d) for n, d in shadow if "judgeConfigKey" in d]
        assert [n for n, _ in b_run] == [
            "$ld:ai-shadow:duration:total",
            "$ld:ai-shadow:generation:success",
            "$ld:ai-shadow:tokens:total",
            "$ld:ai-shadow:tokens:input",
            "$ld:ai-shadow:tokens:output",
        ]
        assert [n for n, _ in score] == ["$ld:ai-shadow:judge-score"]
        for _, data in b_run + score:
            assert data["configKey"] == "flag"
            assert data["variationKey"] == "b"
            assert data["runId"] == a_run_id

        judge_call = [(n, d) for n, d in shadow if d.get("configKey") == "j"]
        # Every shadow event is one of B's, the score, or the judge call's.
        assert len(b_run) + len(score) + len(judge_call) == len(shadow)
        assert [n for n, _ in judge_call] == [
            "$ld:ai-shadow:duration:total",
            "$ld:ai-shadow:generation:success",
            "$ld:ai-shadow:tokens:total",
            "$ld:ai-shadow:tokens:input",
            "$ld:ai-shadow:tokens:output",
        ]
        for _, data in judge_call:
            assert data["isShadow"] is True
            assert data["primaryVariationKey"] == "a"
            assert data["shadowRequestId"] == "shadow-1"
            assert data["ownerKind"] == "member"
            assert data["ownerId"] == "member-1"
            # The judge config's own track data, as on the served variation.
            assert data["variationKey"] == "jv"
            assert data["modelName"] == "judge-model"
        # The judge call's own events: the judge config's configKey and the
        # judge call's own runId, never B's configKey or variationKey, nor A's
        # runId.
        judge_run_ids = {data["runId"] for _, data in judge_call}
        assert len(judge_run_ids) == 1
        assert None not in judge_run_ids
        assert a_run_id not in judge_run_ids
        for _, data in judge_call:
            assert data["configKey"] == "j"
            assert data["variationKey"] != "b"

        a_judge_call = [(n, d) for n, d in served if d.get("configKey") == "j"]
        if mode == "background":
            assert [n for n, _ in a_judge_call] == [
                "$ld:ai:duration:total",
                "$ld:ai:generation:success",
                "$ld:ai:tokens:total",
                "$ld:ai:tokens:input",
                "$ld:ai:tokens:output",
            ]
            for _, data in a_judge_call:
                assert not SHADOW_FIELDS & data.keys()

    async def test_agui_stream_shadow_keys(self) -> None:
        client = _use(_key_client())
        instance = config(
            key="flag",
            handler=[
                _Recorder("TestProvider", "real answer").handler,
                _Recorder("ShadowProvider", "shadow answer").handler,
                _Recorder("JudgeProvider", JUDGE_VERDICT).handler,
            ],
        )
        async for _ in agui.stream(instance, "question", CONTEXT):
            pass
        served = len(client.track.call_args_list)
        await sr._wait_for_shadows_for_testing()
        calls = _calls(client)
        shadow_keys = _keys(calls[served:])
        assert shadow_keys
        assert not [k for k in shadow_keys if k.startswith("$ld:ai:")]
        assert "$ld:ai-shadow:judge-score" in shadow_keys
        assert not [k for k in _keys(calls[:served]) if k.startswith("$ld:ai-shadow:")]

    async def test_usage_events_keep_their_key(self) -> None:
        served, shadow, _ = await _background_run("success")
        assert ("$ld:ai:sdk:usage", "client.config.invoke") in [
            (n, d.get("helper")) for n, d in served
        ]
        lifecycle_module._reset_for_testing()
        reset_sdk_usage()
        events = await _deferred_run("success")
        assert any(_is_run_shadow_usage(e) for e in events)
        assert not [n for n, _ in shadow + events if ":sdk:" in n and "shadow" in n]


class _Gated(_Recorder):
    """A recorder that stops mid-call until the test releases it, so a test can
    replace the client while the call is in flight."""

    def __init__(self, provider: str, output: str = "ok") -> None:
        super().__init__(provider, output)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def _fn(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.started.set()
        await self.release.wait()
        return await super()._fn(*args, **kwargs)


async def _replace_client() -> MagicMock:
    """What an app that restarts the SDK does: shutdown(), then init_client()."""
    await shutdown()
    replacement, _ = _judged_client()
    await lifecycle_module.init_client(client=replacement)
    return replacement


def _asked_for(client: MagicMock, key: str) -> bool:
    return any(c.args[0] == key for c in client.variation.call_args_list)


async def _settle() -> None:
    await asyncio.sleep(0.02)


class TestShadowOutlivesItsClient:
    """A shadow reports only to the client that was current when it started."""

    async def test_handler_stage_tracks_nothing_on_the_new_client(self) -> None:
        client = _make_client(_variation_a())
        task = await _deferred_task(client)
        b = _Gated("ShadowProvider", "shadow answer")
        pending = asyncio.create_task(run_shadow(task, [b.handler]))
        await asyncio.wait_for(b.started.wait(), 5)
        await shutdown()
        replacement = _make_client(_variation_a())
        await lifecycle_module.init_client(client=replacement)
        b.release.set()
        result = await pending
        await _settle()
        assert result.error is None
        assert _shadow_events(replacement) == []
        assert "$ld:ai-shadow:generation:success" in [
            n for n, _ in _shadow_events(client)
        ]

    async def test_judge_stage_runs_no_judge_on_the_new_client(self) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        judge = _Gated("JudgeProvider", JUDGE_VERDICT)
        b = _Recorder("ShadowProvider", "shadow answer")
        pending = asyncio.create_task(run_shadow(task, [b.handler, judge.handler]))
        await asyncio.wait_for(judge.started.wait(), 5)
        replacement = await _replace_client()
        judge.release.set()
        result = await pending
        await _settle()
        assert result.error is None
        assert _events(replacement) == []
        assert not _asked_for(replacement, "j")

    async def test_judge_stage_does_not_start_a_judge_after_the_swap(self) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        b = _Gated("ShadowProvider", "shadow answer")
        judge = _Recorder("JudgeProvider", JUDGE_VERDICT)
        pending = asyncio.create_task(run_shadow(task, [b.handler, judge.handler]))
        await asyncio.wait_for(b.started.wait(), 5)
        replacement = await _replace_client()
        b.release.set()
        await pending
        await _settle()
        assert judge.calls == []
        assert _events(replacement) == []
        assert not _asked_for(replacement, "j")

    async def test_background_shadow_cancelled_by_shutdown_reaches_nothing(
        self,
    ) -> None:
        client, _ = _judged_client()
        _use(client)
        judge = _Gated("JudgeProvider", JUDGE_VERDICT)
        await config(
            key="flag",
            handler=[
                _Recorder("TestProvider", "real answer").handler,
                _Recorder("ShadowProvider", "shadow answer").handler,
                judge.handler,
            ],
        ).invoke("question", CONTEXT)
        await asyncio.wait_for(judge.started.wait(), 5)
        running = list(sr._running)
        assert running
        replacement = await _replace_client()
        judge.release.set()
        await asyncio.gather(*running, return_exceptions=True)
        await _settle()
        assert all(t.cancelled() for t in running)
        assert _events(replacement) == []
        assert not _asked_for(replacement, "j")

    async def test_an_uninterrupted_judge_tracks_on_its_own_client(self) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        result = await run_shadow(
            task,
            [
                _Recorder("ShadowProvider", "shadow answer").handler,
                _Recorder("JudgeProvider", JUDGE_VERDICT).handler,
            ],
        )
        assert result.judge_results is not None
        assert [d["isShadow"] for d in _judge_events(client)] == [True]

    async def test_a_call_after_the_swap_tracks_on_the_new_client(self) -> None:
        client, _ = _judged_client()
        _use(client)
        await shutdown()
        replacement, _ = _judged_client()
        await lifecycle_module.init_client(client=replacement)
        await _invoke_judged(replacement)
        names = [n for n, _ in _events(replacement)]
        assert "$ld:ai:generation:success" in names
        assert "$ld:ai-shadow:generation:success" in names
        assert len(_judge_events(replacement)) == 1
        assert _events(client) == []

    @pytest.mark.parametrize("stage", ["handler", "judge"])
    async def test_shutdown_without_a_new_client_throws_nothing(
        self, stage: str
    ) -> None:
        client, _ = _judged_client()
        task = await _deferred_task_judged(client)
        gated = _Gated("ShadowProvider" if stage == "handler" else "JudgeProvider")
        other = _Recorder(
            "JudgeProvider" if stage == "handler" else "ShadowProvider",
            JUDGE_VERDICT if stage == "handler" else "shadow answer",
        )
        pending = asyncio.create_task(run_shadow(task, [gated.handler, other.handler]))
        await asyncio.wait_for(gated.started.wait(), 5)
        await shutdown()
        gated.release.set()
        result = await pending
        await _settle()
        assert result.error is None
        assert lifecycle_module._existing_client() is None
