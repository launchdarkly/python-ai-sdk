"""A scorer with a third parameter reads the tool calls its row made."""

from __future__ import annotations

import functools
from typing import Any

import pytest

from launchdarkly_ai_server.evaluations import DatasetRow, Scorer
from launchdarkly_ai_server.evaluations.api import LDApiClient
from launchdarkly_ai_server.evaluations.criteria import accepts_tool_calls
from launchdarkly_ai_server.evaluations.runner import EvaluationsRunner
from launchdarkly_ai_server.evaluations.tools import return_tool_errors
from launchdarkly_ai_server.trajectory import (
    ToolInvocation,
    TrajectoryRecorder,
    row_fields,
)


def _weather(args: dict[str, Any]) -> str:
    return f"sunny in {args['city']}"


def _alerts(args: dict[str, Any]) -> str:
    raise ValueError(f"no region {args['region']!r}")


def _generated_row(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """A generated-row record whose handler made *calls* through the run's tools."""
    recorder = TrajectoryRecorder()
    tools = return_tool_errors(
        recorder.wrap({"get_weather": _weather, "get_alerts": _alerts})
    )
    for name, arguments in calls:
        tools[name](arguments)  # type: ignore[operator]
    return {
        "row_index": 3,
        "input": "Weather in Denver?",
        "expected_output": "get_weather",
        "variables": {},
        "metadata": {"also_allowed": []},
        "output": "It is sunny.",
        "status": "COMPLETE",
        **row_fields(recorder),
    }


async def _score(row: dict[str, Any], scorer: Scorer) -> dict[str, Any]:
    runner = EvaluationsRunner(LDApiClient(api_key="unused"))
    return await runner._run_scorer_for_result(row, scorer, set())


async def test_three_parameter_scorer_receives_the_row_tool_calls() -> None:
    seen: list[list[ToolInvocation]] = []

    def scorer(row: DatasetRow, output: Any, tool_calls: list[ToolInvocation]) -> float:
        seen.append(tool_calls)
        return 1.0 if [c.name for c in tool_calls] == [row.expected_output] else 0.0

    row = _generated_row(("get_weather", {"city": "Denver"}))
    result = await _score(row, Scorer(name="right-tool", fn=scorer))

    assert result["status"] == "COMPLETE"
    assert result["score"] == 1.0
    (calls,) = seen
    assert [(c.name, c.result, c.error) for c in calls] == [
        ("get_weather", "sunny in Denver", None)
    ]
    assert calls[0].arguments == '{"city":"Denver"}'


async def test_a_raising_tool_reaches_the_scorer_as_an_error() -> None:
    seen: list[list[ToolInvocation]] = []

    async def scorer(
        row: DatasetRow, output: Any, tool_calls: list[ToolInvocation]
    ) -> float:
        seen.append(tool_calls)
        return 0.0

    row = _generated_row(("get_alerts", {"region": "ZZ"}))
    await _score(row, Scorer(name="right-tool", fn=scorer))

    (calls,) = seen
    assert calls[0].name == "get_alerts"
    assert calls[0].result is None
    assert calls[0].error is not None and "no region" in calls[0].error


async def test_a_row_that_called_nothing_gives_an_empty_list() -> None:
    seen: list[list[ToolInvocation]] = []

    def scorer(row: DatasetRow, output: Any, tool_calls: list[ToolInvocation]) -> float:
        seen.append(tool_calls)
        return 1.0

    await _score(_generated_row(), Scorer(name="no-tool", fn=scorer))
    assert seen == [[]]


async def test_the_scorer_gets_a_copy_of_the_calls() -> None:
    row = _generated_row(("get_weather", {"city": "Denver"}))

    def scorer(row: DatasetRow, output: Any, tool_calls: list[ToolInvocation]) -> float:
        tool_calls.clear()
        return 1.0

    await _score(row, Scorer(name="mutating", fn=scorer))
    assert len(row["tool_calls"]) == 1


async def test_two_parameter_scorer_is_called_as_before() -> None:
    seen: list[tuple[Any, ...]] = []

    def scorer(*args: Any) -> float:
        seen.append(args)
        return 1.0

    row = _generated_row(("get_weather", {"city": "Denver"}))
    await _score(row, Scorer(name="varargs", fn=scorer))
    await _score(row, Scorer(name="lambda", fn=lambda row, output: 1.0))
    # A *args scorer keeps getting exactly (row, output).
    (args,) = seen
    assert len(args) == 2


def _two(row: Any, output: Any) -> float:
    return 1.0


def _three(row: Any, output: Any, tool_calls: Any) -> float:
    return 1.0


def _three_with_default(row: Any, output: Any, threshold: float = 0.5) -> float:
    return 1.0


def _tool_calls_with_default(row: Any, output: Any, tool_calls: Any = None) -> float:
    return 1.0


class _Scorers:
    def two(self, row: Any, output: Any) -> float:
        return 1.0

    def three(self, row: Any, output: Any, tool_calls: Any) -> float:
        return 1.0


class _CallableThree:
    def __call__(self, row: Any, output: Any, tool_calls: Any) -> float:
        return 1.0


@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        (_two, False),
        (_three, True),
        (_three_with_default, False),
        (_tool_calls_with_default, True),
        (_CallableThree(), True),
        (_Scorers().two, False),
        (_Scorers().three, True),
        (functools.partial(_three, "row"), False),
        (lambda *args: 1.0, False),
        (lambda row, output, *rest: 1.0, False),
        (lambda row, output, *, tool_calls: 1.0, False),
        (len, False),
    ],
    ids=[
        "two",
        "three",
        "third-with-default",
        "tool-calls-with-default",
        "callable-object",
        "bound-method-two",
        "bound-method-three",
        "partial-leaves-two",
        "varargs",
        "two-plus-varargs",
        "keyword-only",
        "builtin",
    ],
)
def test_accepts_tool_calls(fn: Any, expected: bool) -> None:
    assert accepts_tool_calls(fn) is expected
