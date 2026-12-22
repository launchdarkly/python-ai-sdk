"""Span helpers for the ADK telemetry plugin."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import launchdarkly_ai_google_adk_agents.spans as spans_mod
from launchdarkly_ai_google_adk_agents.spans import (
    abandon_open_spans,
    start_model_span,
    start_root_span,
    start_tool_span,
)

CONFIG = {
    "model": {"name": "gemini-2.5-flash"},
    "provider": {"name": "Google"},
    "instructions": "Be helpful.",
}
VARIABLES = {
    "__ld": {
        "configKey": "cfg",
        "variationKey": "var",
        "runId": "run-1",
    },
    "ldContext": {"kind": "user", "key": "user-1"},
}


class _Span:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.ended = False
        self.failed = False

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.attributes.setdefault("events", []).append(name)

    def end(self) -> None:
        self.ended = True

    def set_status(self, *args: Any, **kwargs: Any) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        self.failed = True


def test_root_span_identity(monkeypatch: Any) -> None:
    spans: list[_Span] = []

    def start_span(name: str, **kwargs: Any) -> _Span:
        span = _Span(name)
        spans.append(span)
        return span

    tracer = SimpleNamespace(start_span=start_span)
    monkeypatch.setattr(spans_mod.trace, "get_tracer", lambda name: tracer)
    root = start_root_span(CONFIG, VARIABLES)
    assert root is spans[0]
    assert root.name == "invoke_agent"
    assert root.attributes["gen_ai.system"] == "google_adk"
    assert root.attributes["gen_ai.provider.name"] == "gcp.gemini"
    assert root.attributes["gen_ai.request.model"] == "gemini-2.5-flash"
    assert root.attributes["launchdarkly.config.key"] == "cfg"
    assert "feature_flag" in root.attributes["events"]


def test_child_spans_do_not_repeat_launchdarkly_identity(monkeypatch: Any) -> None:
    def start_span(name: str, **kwargs: Any) -> _Span:
        return _Span(name)

    monkeypatch.setattr(
        spans_mod.trace,
        "get_tracer",
        lambda name: SimpleNamespace(start_span=start_span),
    )
    model = start_model_span(CONFIG, parent=MagicMock())
    tool = start_tool_span("lookup", "call-1", parent=MagicMock())
    assert model.name == "chat gemini-2.5-flash"
    assert tool.name == "execute_tool lookup"
    assert "launchdarkly.config.key" not in model.attributes
    assert "launchdarkly.config.key" not in tool.attributes


def test_abandon_does_not_fail_the_tool_span(monkeypatch: Any) -> None:
    span = _Span("execute_tool lookup")
    fail = MagicMock()
    monkeypatch.setattr(spans_mod, "fail_span", fail)
    abandon_open_spans([span], ended=set())
    assert span.ended is True
    fail.assert_not_called()


class TestFinishReason:
    def test_gemini_enum_maps_through_the_shared_table(self) -> None:
        reason = SimpleNamespace(value="STOP")
        assert (
            spans_mod.finish_reason_of(SimpleNamespace(finish_reason=reason)) == "stop"
        )

    def test_max_tokens_is_length(self) -> None:
        response = SimpleNamespace(finish_reason="MAX_TOKENS")
        assert spans_mod.finish_reason_of(response) == "length"

    def test_safety_is_content_filter(self) -> None:
        response = SimpleNamespace(finish_reason="SAFETY")
        assert spans_mod.finish_reason_of(response) == "content_filter"

    def test_missing_reason_writes_nothing(self) -> None:
        assert spans_mod.finish_reason_of(SimpleNamespace()) is None


def test_usage_counts_include_thinking_tokens_in_output() -> None:
    metadata = {
        "prompt_token_count": 10,
        "candidates_token_count": 5,
        "thoughts_token_count": 20,
        "total_token_count": 35,
    }
    assert spans_mod.usage_counts(metadata) == (10, 25, 35)


def test_usage_counts_total_fallback_includes_thinking_tokens() -> None:
    metadata = {
        "promptTokenCount": 10,
        "candidatesTokenCount": 5,
        "thoughtsTokenCount": 20,
    }
    assert spans_mod.usage_counts(metadata) == (10, 25, 35)


def test_usage_counts_fold_tool_use_prompt_tokens_into_input() -> None:
    metadata = {
        "prompt_token_count": 10,
        "tool_use_prompt_token_count": 7,
        "candidates_token_count": 5,
        "thoughts_token_count": 20,
        "total_token_count": 42,
    }
    assert spans_mod.usage_counts(metadata) == (17, 25, 42)


def test_usage_counts_total_is_input_plus_output() -> None:
    metadata = {
        "promptTokenCount": 10,
        "toolUsePromptTokenCount": 7,
        "candidatesTokenCount": 5,
        "totalTokenCount": 99,
    }
    assert spans_mod.usage_counts(metadata) == (17, 5, 22)


@pytest.mark.parametrize(
    ("code", "message", "aborted", "expected"),
    [
        ("CANCELLED", None, False, True),
        ("canceled", None, False, True),
        ("UNKNOWN", "Request was Aborted", False, True),
        ("UNKNOWN", "ABORT", False, True),
        ("SAFETY", "blocked", True, True),
        ("SAFETY", "blocked", False, False),
        ("cancelled", "stopped", False, False),
        ("CANCELED", "stopped", False, False),
        (None, None, False, False),
    ],
)
def test_is_cancelled_response_follows_the_shared_rule(
    code: str | None, message: str | None, aborted: bool, expected: bool
) -> None:
    event = SimpleNamespace(error_code=code, error_message=message)
    assert spans_mod.is_cancelled_response(event, aborted) is expected
