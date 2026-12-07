"""A row lost to an unavailable provider is tagged, and kept out of the verdict."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest

from launchdarkly_ai_server.evaluations import EvalRunResult, RunSummary
from launchdarkly_ai_server.evaluations.api import LDApiClient
from launchdarkly_ai_server.evaluations.cost import (
    PricedModel,
    _is_acceptable,
    _measure,
)
from launchdarkly_ai_server.evaluations.runner import (
    PROVIDER_UNAVAILABLE_ERROR_CODE,
    EvaluationsRunner,
)
from launchdarkly_ai_server.evaluations.types import (
    CriterionSummary,
    DatasetRef,
    DatasetRow,
    EvaluationRef,
    EvaluationRunRef,
)


class ServiceUnavailableError(Exception):
    """Named like LiteLLM's; the core package never imports LiteLLM."""

    status_code = 503


def _raising(error: BaseException) -> Callable[..., Any]:
    async def handler(*args: Any) -> dict[str, Any]:
        raise error

    return handler


async def _generate(*handlers: Callable[..., Any]) -> list[dict[str, Any]]:
    runner = EvaluationsRunner(LDApiClient(api_key="unused"))
    results: list[dict[str, Any]] = []
    for index, handler in enumerate(handlers):
        results.extend(
            await runner._run_rows(
                [DatasetRow(row_index=index, input="Question")],
                handler,
                {"provider": {"name": "Bedrock"}, "model": {"name": "haiku"}},
                {},
                1,
                evaluation_run_id="run-id",
            )
        )
    return results


def _emit(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    client = MagicMock()
    EvaluationsRunner(LDApiClient(api_key="unused"))._emit_generation_events(
        client,
        project_key="proj",
        evaluation=EvaluationRef(id="evaluation-id", key="support-qa", version=1),
        evaluation_run=EvaluationRunRef(
            id="run-id", evaluation_id="evaluation-id", state="PENDING"
        ),
        dataset=DatasetRef(id="dataset-id", key="golden"),
        results=results,
    )
    return [call.args[2] for call in client.track.call_args_list]


async def test_a_row_lost_to_an_unavailable_provider_is_tagged() -> None:
    results = await _generate(
        _raising(ServiceUnavailableError("Bedrock is unable to process your request"))
    )

    (event,) = _emit(results)

    assert event["status"] == "ERROR"
    # ai-evaluator stores errorCode as an integer and rejects any other type.
    assert event["errorCode"] == PROVIDER_UNAVAILABLE_ERROR_CODE
    assert isinstance(event["errorCode"], int)
    assert event["error"]["code"] == PROVIDER_UNAVAILABLE_ERROR_CODE
    assert "unable to process" in event["errorMessage"]


async def test_other_handler_errors_keep_todays_shape() -> None:
    results = await _generate(_raising(RuntimeError("Max turns (10) exceeded")))

    (event,) = _emit(results)

    assert event["status"] == "ERROR"
    assert "errorCode" not in event
    assert event["error"] == {
        "code": 5001,
        "message": "handler raised: Max turns (10) exceeded",
    }


async def test_provider_errors_are_counted_per_run() -> None:
    async def ok(*args: Any) -> dict[str, Any]:
        return {"output": "fine"}

    results = await _generate(
        _raising(ServiceUnavailableError("503")),
        _raising(RuntimeError("Max turns (10) exceeded")),
        ok,
        _raising(TimeoutError()),
    )

    assert EvaluationsRunner._count_provider_errors(results) == 2


# ---------------------------------------------------------------------------
# optimize_cost: a run's pass rate, verdict and acceptability
# ---------------------------------------------------------------------------

_MODEL = PricedModel("Bedrock.haiku", "haiku", "Bedrock", 1e-6, 5e-6)


def _run(
    *,
    total: int,
    passed: int,
    provider_errors: int,
    verdict: str | None,
    criteria: list[CriterionSummary] | None = None,
) -> EvalRunResult:
    return EvalRunResult(
        passed=verdict == "pass",
        url="https://ld.example/run",
        run_id="run-id",
        summary=RunSummary(
            total_rows=total,
            passed_rows=passed,
            failed_rows=total - passed - provider_errors,
            error_rows=provider_errors,
            criteria=criteria or [],
        ),
        verdict=verdict,  # type: ignore[arg-type]
        provider_errors=provider_errors,
    )


def _accuracy(passed: int, threshold: float = 0.8) -> CriterionSummary:
    return CriterionSummary(
        criterion_type="accuracy", pass_rate_threshold=threshold, passed_rows=passed
    )


def test_a_run_without_provider_errors_is_measured_as_before() -> None:
    result = _measure(
        _MODEL,
        _run(total=20, passed=17, provider_errors=0, verdict="pass"),
        (100, 10),
    )

    assert result.pass_rate == pytest.approx(17 / 20)
    assert result.verdict == "pass"
    assert result.provider_errors == 0
    assert result.error is None


def test_provider_error_rows_leave_the_pass_rate_and_the_verdict() -> None:
    # The server counted the 2 lost rows as not passing: 16/20 = 0.80 misses
    # the 0.85 threshold. Left out, 16/18 = 0.89 meets it.
    result = _measure(
        _MODEL,
        _run(
            total=20,
            passed=16,
            provider_errors=2,
            verdict="fail",
            criteria=[_accuracy(16, threshold=0.85)],
        ),
        (100, 10),
    )

    assert result.pass_rate == pytest.approx(16 / 18)
    assert result.verdict == "pass"
    assert result.provider_errors == 2
    assert result.error is None


def test_a_criterion_still_failing_without_provider_errors_fails() -> None:
    result = _measure(
        _MODEL,
        _run(
            total=20,
            passed=10,
            provider_errors=1,
            verdict="fail",
            criteria=[_accuracy(10)],
        ),
        (100, 10),
    )

    assert result.verdict == "fail"


def test_without_criterion_counts_the_servers_verdict_stands() -> None:
    result = _measure(
        _MODEL,
        _run(total=20, passed=16, provider_errors=1, verdict="fail"),
        (100, 10),
    )

    assert result.verdict == "fail"
    assert result.pass_rate == pytest.approx(16 / 19)


def test_exactly_ten_percent_provider_errors_still_get_a_verdict() -> None:
    result = _measure(
        _MODEL,
        _run(
            total=20,
            passed=17,
            provider_errors=2,
            verdict="pass",
            criteria=[_accuracy(17)],
        ),
        (100, 10),
    )

    assert result.verdict == "pass"
    assert result.error is None


def test_over_ten_percent_provider_errors_give_no_verdict_and_an_error() -> None:
    result = _measure(
        _MODEL,
        _run(
            total=20,
            passed=17,
            provider_errors=3,
            verdict="fail",
            criteria=[_accuracy(17)],
        ),
        (100, 10),
    )

    assert result.verdict is None
    assert result.provider_errors == 3
    assert result.error is not None
    assert "provider was unavailable for 3 of 20 rows" in result.error
    assert result.acceptable is False


def test_a_run_with_an_error_is_never_acceptable() -> None:
    assert (
        _is_acceptable(
            None,
            0.95,
            baseline_pass_rate=0.90,
            quality_tolerance=0.02,
            error="The provider was unavailable for 3 of 20 rows",
        )
        is False
    )
