from __future__ import annotations

import json
import os
from typing import Any

import pytest

from launchdarkly_ai_server import EvaluationsError
from launchdarkly_ai_server.evaluations.api import HttpResponse, LDApiClient
from launchdarkly_ai_server.evaluations.cost import priced_model_from_api
from launchdarkly_ai_server.evaluations.runner import EvaluationsRunner

live = pytest.mark.skipif(
    os.environ.get("LD_COST_IT") != "1", reason="needs the local cost stack"
)

NOVA = "Bedrock.amazon.nova-micro-v1:0"


def response(status: int, body: Any = None) -> HttpResponse:
    return HttpResponse(status=status, body=json.dumps(body))


class SequencedTransport:
    """Records requests and returns one canned response per request."""

    def __init__(self, responses: list[HttpResponse]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        self.requests.append({"method": method, "url": url})
        return self.responses[len(self.requests) - 1]


def runner_for(transport: SequencedTransport) -> EvaluationsRunner:
    return EvaluationsRunner(LDApiClient(api_key="token", transport=transport))


def live_runner() -> EvaluationsRunner:
    return EvaluationsRunner(
        LDApiClient(
            api_key=os.environ["LD_API_TOKEN"], base_uri=os.environ["LD_API_BASE_URI"]
        )
    )


def model(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "key": NOVA,
        "id": "amazon.nova-micro-v1:0",
        "provider": "Bedrock",
        "costPerInputToken": 3.5e-08,
        "costPerOutputToken": 1.4e-07,
    }
    data.update(overrides)
    return data


@live
def test_lists_priced_bedrock_models() -> None:
    models = live_runner()._list_model_configs(os.environ["LD_PROJECT_KEY"])
    priced = [priced_model_from_api(m) for m in models if m.get("key") == NOVA]
    assert len(priced) == 1 and priced[0] is not None
    assert priced[0].model_id == "amazon.nova-micro-v1:0"
    assert priced[0].provider == "Bedrock"
    assert priced[0].cost_per_input_token > 0
    assert priced[0].cost_per_output_token > 0


@live
def test_features_route_reports_flag() -> None:
    assert live_runner()._cost_optimization_enabled(os.environ["LD_PROJECT_KEY"])


def test_priced_model_from_api_reads_fields() -> None:
    priced = priced_model_from_api(model())
    assert priced is not None
    assert (priced.key, priced.model_id, priced.provider) == (
        NOVA,
        "amazon.nova-micro-v1:0",
        "Bedrock",
    )
    assert priced.cost_per_input_token == 3.5e-08
    assert priced.cost_per_output_token == 1.4e-07


@pytest.mark.parametrize(
    "overrides",
    [
        {"costPerInputToken": None},
        {"costPerOutputToken": 0},
        {"costPerInputToken": 0},
        {"costPerOutputToken": None},
    ],
)
def test_priced_model_from_api_missing_price_is_none(
    overrides: dict[str, Any],
) -> None:
    assert priced_model_from_api(model(**overrides)) is None


def test_priced_model_from_api_missing_identity_is_none() -> None:
    assert (
        priced_model_from_api({"costPerInputToken": 1, "costPerOutputToken": 1}) is None
    )


def test_list_model_configs_requests_unrestricted_list() -> None:
    transport = SequencedTransport([response(200, [{"key": "a"}, 3])])
    assert runner_for(transport)._list_model_configs("proj") == [{"key": "a"}]
    url = transport.requests[0]["url"]
    assert "/api/v2/projects/proj/ai-configs/model-configs" in url
    assert "restricted=false" in url


def test_cost_optimization_enabled_reads_flag() -> None:
    transport = SequencedTransport([response(200, {"costOptimization": False})])
    assert runner_for(transport)._cost_optimization_enabled("proj") is False


def test_cost_optimization_404_means_unsupported() -> None:
    transport = SequencedTransport([response(404, {"message": "nope"})])
    with pytest.raises(EvaluationsError, match="does not support cost optimization"):
        runner_for(transport)._cost_optimization_enabled("proj")


def test_evaluation_id_for_key() -> None:
    transport = SequencedTransport([response(200, {"id": "eval-1", "key": "k"})])
    assert runner_for(transport)._evaluation_id_for_key("proj", "k") == "eval-1"
    assert transport.requests[0]["url"].endswith("/projects/proj/offline-evaluations/k")


def test_evaluation_id_for_key_404() -> None:
    transport = SequencedTransport([response(404, {"message": "nope"})])
    with pytest.raises(EvaluationsError, match="not found"):
        runner_for(transport)._evaluation_id_for_key("proj", "k")


def test_run_generation_tokens_reads_totals() -> None:
    transport = SequencedTransport(
        [
            response(
                200,
                {
                    "generationTokens": {
                        "input": {"total": 1200, "avg": 12},
                        "output": {"total": 340},
                    }
                },
            )
        ]
    )
    assert runner_for(transport)._run_generation_tokens("proj", "e1", "r1") == (
        1200,
        340,
    )
    # The public /api/v2 summary has row counts only; token stats are served
    # by the internal summary route.
    assert transport.requests[0]["url"] == (
        "https://app.launchdarkly.com/internal/projects/proj/evaluations/e1/runs/r1/summary"
    )


def test_run_generation_tokens_missing_is_zero() -> None:
    transport = SequencedTransport([response(200, {})])
    assert runner_for(transport)._run_generation_tokens("proj", "e1", "r1") == (0, 0)
