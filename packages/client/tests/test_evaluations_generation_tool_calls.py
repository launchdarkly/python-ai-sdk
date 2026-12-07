"""Each generation event carries the tool calls its row made, by name and error."""

from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import MagicMock

from launchdarkly_ai_server.canonical_json import canonical_json
from launchdarkly_ai_server.evaluations.api import LDApiClient
from launchdarkly_ai_server.evaluations.runner import EvaluationsRunner
from launchdarkly_ai_server.evaluations.tools import return_tool_errors
from launchdarkly_ai_server.evaluations.types import (
    DatasetRef,
    EvaluationRef,
    EvaluationRunRef,
)
from launchdarkly_ai_server.trajectory import TrajectoryRecorder, row_fields


def _weather(args: dict[str, Any]) -> str:
    return f"sunny in {args['city']}"


def _alerts(args: dict[str, Any]) -> str:
    raise ValueError(f"no region {args['region']!r}")


def _generated_row(
    *calls: tuple[str, dict[str, Any]],
    status: str = "COMPLETE",
    tools: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A generated-row record whose handler made *calls* through the run's tools."""
    recorder = TrajectoryRecorder()
    wrapped = return_tool_errors(
        recorder.wrap(
            {"get_weather": _weather, "get_alerts": _alerts} if tools is None else tools
        )
    )
    for name, arguments in calls:
        wrapped[name](arguments)  # type: ignore[operator]
    record: dict[str, Any] = {
        "row_index": 3,
        "input": "Weather in Denver?",
        "expected_output": None,
        "variables": {},
        "metadata": {"suite": "weather"},
        "started_at": "2026-12-07T00:00:00Z",
        "generated_at": "2026-12-07T00:00:01Z",
        "latency_ms": 1000,
        "status": status,
        **row_fields(recorder),
    }
    if status == "COMPLETE":
        record["output"] = "It is sunny."
    else:
        record["error"] = {"code": 5001, "message": "handler raised: boom"}
    return record


def _emit(*records: dict[str, Any]) -> list[dict[str, Any]]:
    client = MagicMock()
    runner = EvaluationsRunner(LDApiClient(api_key="unused"))
    runner._emit_generation_events(
        client,
        project_key="proj",
        evaluation=EvaluationRef(id="evaluation-id", key="support-qa", version=1),
        evaluation_run=EvaluationRunRef(
            id="run-id", evaluation_id="evaluation-id", state="PENDING"
        ),
        dataset=DatasetRef(id="dataset-id", key="golden"),
        results=list(records),
    )
    return [call.args[2] for call in client.track.call_args_list]


def test_a_complete_row_sends_its_calls_in_order_with_their_errors() -> None:
    (event,) = _emit(
        _generated_row(
            ("get_weather", {"city": "Denver"}),
            ("get_alerts", {"region": "ZZ"}),
        )
    )

    calls = event["toolCalls"]
    assert [call["name"] for call in calls] == ["get_weather", "get_alerts"]
    assert calls[0]["error"] is None
    assert "no region" in calls[1]["error"]
    # Names and errors only: arguments and results stay out of the event, as
    # capture_content governs them on the spans.
    assert all(set(call) == {"name", "error"} for call in calls)
    assert "Denver" not in str(event["toolCalls"])
    assert "sunny" not in str(event["toolCalls"])


def test_an_error_row_sends_the_calls_that_ran_before_it_raised() -> None:
    (event,) = _emit(
        _generated_row(("get_weather", {"city": "Denver"}), status="ERROR")
    )

    assert event["status"] == "ERROR"
    assert event["toolCalls"] == [{"name": "get_weather", "error": None}]


def test_a_row_with_tools_that_called_nothing_sends_an_empty_list() -> None:
    (event,) = _emit(_generated_row())

    assert event["toolCalls"] == []


def test_a_run_without_tools_leaves_the_field_out() -> None:
    (event,) = _emit(_generated_row(tools={}))

    assert "toolCalls" not in event


def test_the_calls_are_part_of_the_content_hash() -> None:
    (event,) = _emit(_generated_row(("get_weather", {"city": "Denver"})))

    generated = {
        "status": "COMPLETE",
        "output": "It is sunny.",
        "error": None,
        "toolCalls": [{"name": "get_weather", "error": None}],
    }
    assert (
        event["contentHash"]
        == hashlib.sha256(canonical_json(generated).encode()).hexdigest()
    )


def test_the_judges_trajectory_is_unchanged() -> None:
    record = _generated_row(("get_weather", {"city": "Denver"}))
    before = list(record["tool_calls"])

    _emit(record)

    assert record["tool_calls"] == before
    assert record["tool_calls"][0].result == "sunny in Denver"
