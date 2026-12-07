"""Each generation event carries the tool calls its row made, by name and error."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

from launchdarkly_ai_server.canonical_json import canonical_json
from launchdarkly_ai_server.evaluations.api import LDApiClient
from launchdarkly_ai_server.evaluations.runner import EvaluationsRunner
from launchdarkly_ai_server.evaluations.tools import return_tool_errors
from launchdarkly_ai_server.evaluations.types import (
    DatasetRef,
    DatasetRow,
    EvaluationRef,
    EvaluationRunRef,
)
from launchdarkly_ai_server.trajectory import TrajectoryRecorder, row_fields


def _weather(args: dict[str, Any]) -> str:
    return f"sunny in {args['city']}"


def _alerts(args: dict[str, Any]) -> str:
    raise ValueError(f"no region {args['region']!r}")


def _silent(args: dict[str, Any]) -> str:
    raise KeyError()  # str(KeyError()) is ""


def _generated_row(
    *calls: tuple[str, dict[str, Any]],
    status: str = "COMPLETE",
    tools: dict[str, Any] | None = None,
    capture: bool = True,
) -> dict[str, Any]:
    """A generated-row record whose handler made *calls* through the run's tools."""
    recorder = TrajectoryRecorder()
    wrapped = return_tool_errors(
        recorder.wrap(
            {"get_weather": _weather, "get_alerts": _alerts, "silent": _silent}
            if tools is None
            else tools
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
        **row_fields(recorder, capture_content=capture),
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


def test_with_capture_off_an_error_is_sent_as_its_exception_type() -> None:
    (event,) = _emit(_generated_row(("get_alerts", {"region": "ZZ"}), capture=False))

    # The message can echo arguments ("no region 'ZZ'"), so it is content.
    assert event["toolCalls"] == [{"name": "get_alerts", "error": "ValueError"}]


def test_with_capture_on_an_error_keeps_its_bounded_message() -> None:
    def long_failure(args: dict[str, Any]) -> str:
        raise ValueError("x" * 5000)

    (event,) = _emit(
        _generated_row(
            ("long_failure", {}), tools={"long_failure": long_failure}, capture=True
        )
    )

    (call,) = event["toolCalls"]
    assert call["error"].startswith("xxx")
    assert len(call["error"]) == 2000
    assert call["error"].endswith("(truncated)")


def test_an_empty_error_message_falls_back_to_the_exception_type() -> None:
    (event,) = _emit(_generated_row(("silent", {}), capture=True))

    assert event["toolCalls"] == [{"name": "silent", "error": "KeyError"}]


def test_a_record_without_a_capture_decision_does_not_send_messages() -> None:
    record = _generated_row(("get_alerts", {"region": "ZZ"}))
    del record["capture_content"]

    (event,) = _emit(record)

    assert event["toolCalls"] == [{"name": "get_alerts", "error": "ValueError"}]


async def _run_and_emit(
    handler: Callable[..., Any], tools: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runner = EvaluationsRunner(LDApiClient(api_key="unused"))
    results = await runner._run_rows(
        [DatasetRow(row_index=0, input="Question")],
        handler,
        {"provider": {"name": "OpenAI"}, "model": {"name": "gpt-4o"}},
        tools,
        1,
        evaluation_run_id="run-id",
    )
    return results, _emit(*results)


async def test_a_cancelled_tool_call_is_sent_as_did_not_complete() -> None:
    async def slow_lookup(args: dict[str, Any]) -> str:
        await asyncio.sleep(10)
        return "shipped"

    async def handler(
        config: dict[str, Any],
        user_input: str | None,
        tool_handlers: dict[str, Callable[..., Any]],
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            await asyncio.wait_for(tool_handlers["lookup_order"]({"id": "A1"}), 0.01)
        except TimeoutError:
            pass
        return {"output": "gave up"}

    _, (event,) = await _run_and_emit(handler, {"lookup_order": slow_lookup})

    assert event["status"] == "COMPLETE"
    assert event["toolCalls"] == [{"name": "lookup_order", "error": "did not complete"}]


async def test_an_error_row_event_carries_the_calls_made_before_it_raised() -> None:
    async def handler(
        config: dict[str, Any],
        user_input: str | None,
        tool_handlers: dict[str, Callable[..., Any]],
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        tool_handlers["lookup_order"]({"id": "A1"})
        raise RuntimeError("model refused")

    _, (event,) = await _run_and_emit(handler, {"lookup_order": lambda args: "ok"})

    assert event["status"] == "ERROR"
    assert event["toolCalls"] == [{"name": "lookup_order", "error": None}]


async def test_a_run_follows_the_handlers_capture_setting() -> None:
    def failing_lookup(args: dict[str, Any]) -> str:
        raise ValueError(f"no order {args['id']}")

    def make_handler(capture: bool) -> Callable[..., Any]:
        async def handler(
            config: dict[str, Any],
            user_input: str | None,
            tool_handlers: dict[str, Callable[..., Any]],
            variables: dict[str, Any],
        ) -> dict[str, Any]:
            tool_handlers["lookup_order"]({"id": "A1"})
            return {"output": "done"}

        handler.capture_content = capture  # type: ignore[attr-defined]
        return handler

    _, (on,) = await _run_and_emit(make_handler(True), {"lookup_order": failing_lookup})
    _, (off,) = await _run_and_emit(
        make_handler(False), {"lookup_order": failing_lookup}
    )

    assert on["toolCalls"] == [{"name": "lookup_order", "error": "no order A1"}]
    assert off["toolCalls"] == [{"name": "lookup_order", "error": "ValueError"}]
