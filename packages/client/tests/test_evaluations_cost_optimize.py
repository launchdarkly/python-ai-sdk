from __future__ import annotations

import asyncio
import inspect
import json
import os
import secrets
import time
import urllib.parse
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import pytest

from launchdarkly_ai_server import create_handler
from launchdarkly_ai_server.evaluations import (
    AIConfig,
    CostOptimizationError,
    CostOptimizationNotEnabledError,
    CostOptimizationResult,
    DatasetRow,
    EvalTool,
    EvaluationsModule,
    Judge,
    LDApiError,
    ModelCostResult,
    Scorer,
    init_evaluations,
)
from launchdarkly_ai_server.evaluations.api import (
    HttpResponse,
    LDApiClient,
    urllib_transport,
)
from launchdarkly_ai_server.evaluations.cost import (
    CostCandidate,
    PricedModel,
    _cost_tab_url,
    _is_acceptable,
    _is_daily_limit_error,
    _priced_bedrock_models,
    _recommend,
    _smoke_with_fallback,
    _validate_explicit_models,
    approved_bedrock_models,
    select_cost_candidates,
    smoke_call,
)
from launchdarkly_ai_server.trajectory import ToolInvocation

live = pytest.mark.skipif(
    os.environ.get("LD_COST_IT") != "1", reason="needs the local cost stack"
)

HAIKU_KEY = "Bedrock.anthropic.claude-haiku-4-5-20251001-v1:0"
HAIKU_ID = "anthropic.claude-haiku-4-5-20251001-v1:0"
LITE_KEY = "Bedrock.amazon.nova-lite-v1:0"
LITE_ID = "amazon.nova-lite-v1:0"
MICRO_KEY = "Bedrock.amazon.nova-micro-v1:0"
MICRO_ID = "amazon.nova-micro-v1:0"

# (input, output) generation tokens the stand-in reports per row, by model id.
# Cheaper models report fewer tokens, so cost falls on both price and volume.
# They are kept tiny: ai-evaluator enforces a daily token limit per member.
MODEL_TOKENS = {HAIKU_ID: (20, 10), LITE_ID: (15, 6), MICRO_ID: (10, 3)}
# The stand-in answers badly for this model, so the judge scores it 0.
BAD_MODEL_ID = MICRO_ID


# ---------------------------------------------------------------------------
# The LLM stand-in: a real Bedrock call cannot run in tests and costs money.
# ---------------------------------------------------------------------------


class StandIn:
    """Deterministic ``("Bedrock", "messages")`` handler that records its calls."""

    def __init__(
        self,
        failing_models: frozenset[str] = frozenset(),
        generation_failures: frozenset[str] = frozenset(),
    ) -> None:
        # Fails every call (smoke and generation) for these model ids.
        self.failing_models = failing_models
        # Passes the smoke call but fails generation for these model ids.
        self.generation_failures = generation_failures
        self.smoked: list[str] = []
        self.generated_by: list[str] = []
        self.handler = create_handler(("Bedrock", "messages"), self._call)

    async def _call(
        self,
        config: Mapping[str, Any],
        user_input: Any = None,
        tool_handlers: Any = None,
        variables: Mapping[str, Any] | None = None,
        history: Any = None,
    ) -> dict[str, Any]:
        model_id = str(config["model"]["name"])
        if user_input is None:  # the smoke call, recorded even when it fails
            self.smoked.append(model_id)
        if model_id in self.failing_models:
            raise RuntimeError(f"AccessDeniedException: no access to {model_id}\nx")
        if variables and "formatting_instructions" in variables:
            score = 0 if "BAD" in str(user_input) else 1
            return {
                "output": json.dumps({"score": score, "reasoning": "ok"}),
                "usage": {"input_tokens": 5, "output_tokens": 1},
            }
        if user_input is None:
            return {"output": "ok", "usage": {"input_tokens": 3, "output_tokens": 1}}
        if model_id in self.generation_failures:
            raise RuntimeError(f"ThrottlingException: {model_id} is overloaded")
        self.generated_by.append(model_id)
        tokens_in, tokens_out = MODEL_TOKENS.get(model_id, (8, 2))
        text = "BAD answer" if model_id == BAD_MODEL_ID else "good answer"
        return {
            "output": text,
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out},
        }


# ---------------------------------------------------------------------------
# Fixture helpers: real resources in the local stack, created over its REST API.
# ---------------------------------------------------------------------------


def _rest(method: str, path: str, body: Any = None) -> Any:
    base = os.environ["LD_API_BASE_URI"].rstrip("/")
    headers = {
        "Authorization": os.environ["LD_API_TOKEN"],
        "Accept": "application/json",
    }
    payload = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        payload = json.dumps(body).encode()
    response = urllib_transport(method, f"{base}{path}", headers, payload, 30.0)
    if response.status >= 300:
        raise AssertionError(f"{method} {path} -> {response.status}: {response.body}")
    return json.loads(response.body) if response.body else None


def _create_judge(project: str, key: str, model_config_key: str) -> None:
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-configs",
        {
            "key": key,
            "name": key,
            "mode": "judge",
            "isInverted": False,
            "evaluationMetricKey": f"$ld:ai:judge:{key}",
            "defaultVariation": {
                "key": "v1",
                "name": "v1",
                "modelConfigKey": model_config_key,
                "messages": [{"role": "system", "content": "Judge the answer."}],
            },
        },
    )


def _create_completion_config(project: str, key: str, judge_key: str) -> None:
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-configs",
        {"key": key, "name": key, "mode": "completion"},
    )
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-configs/{key}/variations",
        {
            "key": "base",
            "name": "base",
            "modelConfigKey": HAIKU_KEY,
            "messages": [{"role": "system", "content": "Answer briefly."}],
            "judgeConfiguration": {
                "judges": [{"judgeConfigKey": judge_key, "samplingRate": 1}]
            },
        },
    )


QA_ROWS: list[dict[str, Any]] = [
    {"input": "What is 2+2?", "expected_output": "4"},
    {"input": "Capital of France?", "expected_output": "Paris"},
    {"input": "Color of the sky?", "expected_output": "blue"},
]


def _create_dataset(
    project: str, key: str, rows: list[dict[str, Any]] = QA_ROWS
) -> str:
    created = _rest(
        "POST",
        f"/internal/projects/{project}/datasets",
        {"name": key, "key": key, "format": "jsonl", "filename": "rows.jsonl"},
    )
    upload = created["upload"]
    response = urllib_transport(
        upload["uploadMethod"],
        upload["uploadUrl"],
        dict(upload["uploadHeaders"]),
        "\n".join(json.dumps(row) for row in rows).encode(),
        30.0,
    )
    assert response.status < 300
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        # The dataset is not readable by key until its file has been imported.
        try:
            dataset = _rest("GET", f"/api/v2/projects/{project}/datasets/{key}")
        except AssertionError:
            dataset = {}
        if dataset.get("status") == "ready" and dataset.get("rowCount") == len(rows):
            return str(dataset["id"])
        time.sleep(1)
    raise AssertionError(f"dataset {key} never became ready")


@dataclass
class Stack:
    project: str
    config_key: str
    variation_key: str
    dataset_key: str
    dataset_id: str
    judge_key: str
    other_judge_key: str
    other_config_key: str
    evals: EvaluationsModule


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    if os.environ.get("LD_COST_IT") != "1":
        pytest.skip("needs the local cost stack")
    project = os.environ["LD_PROJECT_KEY"]
    suffix = secrets.token_hex(3)
    judge_key = f"cost-judge-{suffix}"
    other_judge_key = f"cost-oai-judge-{suffix}"
    config_key = f"cost-cfg-{suffix}"
    other_config_key = f"cost-oai-cfg-{suffix}"
    dataset_key = f"cost-ds-{suffix}"
    _create_judge(project, judge_key, HAIKU_KEY)
    _create_judge(project, other_judge_key, "OpenAI.gpt-4o-mini")
    _create_completion_config(project, config_key, judge_key)
    _create_completion_config(project, other_config_key, other_judge_key)
    dataset_id = _create_dataset(project, dataset_key)
    yield Stack(
        project=project,
        config_key=config_key,
        variation_key="base",
        dataset_key=dataset_key,
        dataset_id=dataset_id,
        judge_key=judge_key,
        other_judge_key=other_judge_key,
        other_config_key=other_config_key,
        evals=init_evaluations(),
    )


@pytest.fixture(scope="module")
def sweep(stack: Stack) -> Iterator[tuple[CostOptimizationResult, StandIn]]:
    stand_in = StandIn()
    result = asyncio.run(
        stack.evals.optimize_cost(
            ai_config=AIConfig(stack.config_key, stack.variation_key),
            dataset=stack.dataset_key,
            handlers=[stand_in.handler],
            models=[LITE_KEY, MICRO_KEY],
        )
    )
    yield result, stand_in


def _list_runs(stack: Stack, evaluation_id: str) -> list[dict[str, Any]]:
    """The runs of one evaluation, as the Cost tab reads them (internal route)."""
    page = _rest(
        "GET",
        f"/internal/projects/{stack.project}/evaluations/runs"
        f"?datasetId={stack.dataset_id}&limit=100",
    )
    return [
        item
        for item in page["items"]
        if isinstance(item, dict) and item["evaluation"]["id"] == evaluation_id
    ]


# ---------------------------------------------------------------------------
# Integration tests against the local stack
# ---------------------------------------------------------------------------


@live
def test_sweep_runs_baseline_and_candidates_under_one_key(
    stack: Stack, sweep: tuple[CostOptimizationResult, StandIn]
) -> None:
    result, stand_in = sweep
    runs = [result.baseline, *result.candidates]
    assert [run.model_config_key for run in runs] == [HAIKU_KEY, LITE_KEY, MICRO_KEY]
    assert [run.is_baseline for run in runs] == [True, False, False]
    run_ids = [run.run_id for run in runs]
    assert all(run_ids) and len(set(run_ids)) == 3
    assert result.evaluation_key == f"{stack.config_key}.base.cost"

    evaluation = stack.evals._runner._get_offline_evaluation(
        stack.project, result.evaluation_key
    )
    assert evaluation is not None
    evaluation_id = str(evaluation["id"])
    listed = {run["id"]: run for run in _list_runs(stack, evaluation_id)}
    assert set(run_ids) <= set(listed)
    expected_models = [HAIKU_ID, LITE_ID, MICRO_ID]
    for run_id, model_id in zip(run_ids, expected_models, strict=True):
        assert listed[str(run_id)]["evaluation"]["generationModel"] == model_id
    assert set(stand_in.generated_by) == set(expected_models)


@live
def test_recommends_cheapest_acceptable_model(
    sweep: tuple[CostOptimizationResult, StandIn],
) -> None:
    result, _ = sweep
    baseline = result.baseline
    lite, micro = result.candidates
    assert baseline.pass_rate == 1.0
    assert baseline.input_tokens == 3 * MODEL_TOKENS[HAIKU_ID][0]
    assert baseline.output_tokens == 3 * MODEL_TOKENS[HAIKU_ID][1]
    # 60 in * 1e-6 + 30 out * 5e-6 = 0.00021 (Haiku 4.5 list price)
    assert baseline.cost_usd == pytest.approx(0.00021)
    assert lite.input_tokens == 3 * MODEL_TOKENS[LITE_ID][0]
    assert lite.cost_usd is not None and lite.cost_usd < baseline.cost_usd
    assert lite.cost_change is not None and lite.cost_change < 0
    assert lite.pass_rate == 1.0 and lite.pass_rate_change == 0.0
    assert lite.acceptable
    # The stand-in answers badly for Nova Micro, so the judge fails every row.
    assert micro.pass_rate == 0.0
    assert micro.verdict == "fail"
    assert not micro.acceptable
    assert result.recommended is not None
    assert result.recommended.model_config_key == LITE_KEY
    assert result.stopped_early is None


@live
def test_url_opens_cost_tab(
    stack: Stack, sweep: tuple[CostOptimizationResult, StandIn]
) -> None:
    result, _ = sweep
    ui = os.environ["LD_UI_BASE_URI"].rstrip("/")
    query = urllib.parse.urlencode(
        {
            "view": "cost",
            "configKey": stack.config_key,
            "variationKey": stack.variation_key,
            "datasetId": stack.dataset_id,
            "evaluationId": str(
                stack.evals._runner._get_offline_evaluation(
                    stack.project, result.evaluation_key
                )["id"]
            ),
        },
        quote_via=urllib.parse.quote,
    )
    assert result.url == f"{ui}/projects/{stack.project}/ai/evaluations?{query}"


@live
def test_non_bedrock_judge_fails_preflight(stack: Stack) -> None:
    stand_in = StandIn()
    with pytest.raises(CostOptimizationError) as raised:
        asyncio.run(
            stack.evals.optimize_cost(
                ai_config=AIConfig(stack.other_config_key, "base"),
                dataset=stack.dataset_key,
                handlers=[stand_in.handler],
            )
        )
    assert stack.other_judge_key in str(raised.value)
    assert "Bedrock" in str(raised.value)
    assert stand_in.generated_by == []


@live
def test_failed_smoke_call_names_model_and_region(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    stand_in = StandIn(failing_models=frozenset({HAIKU_ID}))
    evaluation_key = f"cost-smoke-{secrets.token_hex(3)}"
    with pytest.raises(CostOptimizationError) as raised:
        asyncio.run(
            stack.evals.optimize_cost(
                ai_config=AIConfig(stack.config_key, stack.variation_key),
                dataset=stack.dataset_key,
                handlers=[stand_in.handler],
                key=evaluation_key,
            )
        )
    message = str(raised.value)
    assert HAIKU_ID in message
    assert "eu-west-1" in message
    assert "AccessDeniedException" in message
    assert "Traceback" not in message
    # No run was created: the evaluation was never reconciled.
    assert (
        stack.evals._runner._get_offline_evaluation(stack.project, evaluation_key)
        is None
    )


FLAG_KEY = "enable-ai-config-cost-optimization"
DEV_FLAG_URL = f"http://localhost:8765/dev/projects/default/overrides/{FLAG_KEY}"


def _set_local_flag(value: bool) -> None:
    response = urllib_transport(
        "PUT",
        DEV_FLAG_URL,
        {"Content-Type": "application/json"},
        json.dumps(value).encode(),
        10.0,
    )
    assert response.status < 300, f"flag override PUT failed: {response.status}"


def _wait_for_features_flag(stack: Stack, expected: bool) -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if stack.evals._runner._cost_optimization_enabled(stack.project) is expected:
            return
        time.sleep(1)
    raise AssertionError(f"features route never reported costOptimization={expected}")


@live
def test_flag_off_raises_not_enabled_before_any_run(stack: Stack) -> None:
    stand_in = StandIn()
    evaluation_key = f"cost-flag-off-{secrets.token_hex(3)}"
    _set_local_flag(False)
    try:
        _wait_for_features_flag(stack, False)
        with pytest.raises(CostOptimizationNotEnabledError):
            asyncio.run(
                stack.evals.optimize_cost(
                    ai_config=AIConfig(stack.config_key, stack.variation_key),
                    dataset=stack.dataset_key,
                    handlers=[stand_in.handler],
                    key=evaluation_key,
                )
            )
    finally:
        _set_local_flag(True)
        _wait_for_features_flag(stack, True)
    assert issubclass(CostOptimizationNotEnabledError, CostOptimizationError)
    assert stand_in.smoked == [] and stand_in.generated_by == []
    assert (
        stack.evals._runner._get_offline_evaluation(stack.project, evaluation_key)
        is None
    )


@live
@pytest.mark.parametrize(
    "models",
    [[HAIKU_KEY], ["Bedrock.not-an-approved-model"], [LITE_KEY, HAIKU_KEY]],
    ids=["baseline", "unapproved", "baseline-among-valid"],
)
def test_invalid_models_fail_before_any_run(stack: Stack, models: list[str]) -> None:
    stand_in = StandIn()
    evaluation_key = f"cost-bad-models-{secrets.token_hex(3)}"
    with pytest.raises(CostOptimizationError):
        asyncio.run(
            stack.evals.optimize_cost(
                ai_config=AIConfig(stack.config_key, stack.variation_key),
                dataset=stack.dataset_key,
                handlers=[stand_in.handler],
                key=evaluation_key,
                models=models,
            )
        )
    # Not even the baseline ran: no generation, and no evaluation was created.
    assert stand_in.generated_by == []
    assert (
        stack.evals._runner._get_offline_evaluation(stack.project, evaluation_key)
        is None
    )


@live
def test_default_sweep_replaces_a_candidate_that_fails_its_smoke_call(
    stack: Stack,
) -> None:
    runner = stack.evals._runner
    priced = _priced_bedrock_models(runner._list_model_configs(stack.project))
    baseline = next(m for m in priced if m.key == HAIKU_KEY)
    # The stand-in reports 20 input and 10 output tokens per baseline row.
    picked = select_cost_candidates(
        baseline, priced, approved_bedrock_models(), 20, 10, limit=5
    )
    assert len(picked) == 5
    doomed = picked[2].model
    stand_in = StandIn(failing_models=frozenset({doomed.model_id}))

    result = asyncio.run(
        stack.evals.optimize_cost(
            ai_config=AIConfig(stack.config_key, stack.variation_key),
            dataset=stack.dataset_key,
            handlers=[stand_in.handler],
        )
    )

    keys = [candidate.model_config_key for candidate in result.candidates]
    assert len(keys) == 5 and len(set(keys)) == 5
    assert doomed.key not in keys
    assert doomed.model_id not in stand_in.generated_by
    assert doomed.model_id in stand_in.smoked  # it was tried, and failed
    approved = set(approved_bedrock_models())
    assert set(keys) <= approved and HAIKU_KEY not in keys
    # The replacement is a model that was not among the original picks.
    replacements = set(keys) - {c.model.key for c in picked}
    assert len(replacements) == 1
    assert all(
        candidate.run_id and not candidate.error for candidate in result.candidates
    )
    assert result.stopped_early is None


@live
def test_a_candidate_run_that_raises_is_reported_and_the_sweep_goes_on(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = stack.evals.run

    async def run(**kwargs: Any) -> Any:
        if kwargs.get("generation", {}).get("model") == LITE_ID:
            raise RuntimeError("the run blew up")
        return await real_run(**kwargs)

    monkeypatch.setattr(stack.evals, "run", run)
    stand_in = StandIn()
    result = asyncio.run(
        stack.evals.optimize_cost(
            ai_config=AIConfig(stack.config_key, stack.variation_key),
            dataset=stack.dataset_key,
            handlers=[stand_in.handler],
            models=[LITE_KEY, MICRO_KEY],
        )
    )
    lite, micro = result.candidates
    assert lite.model_config_key == LITE_KEY
    assert lite.error is not None and "the run blew up" in lite.error
    assert lite.run_id is None and not lite.acceptable
    assert micro.model_config_key == MICRO_KEY and micro.run_id and micro.error is None
    assert result.stopped_early is None
    assert result.recommended is None  # Micro fails its verdict, Lite never ran


@live
def test_a_candidate_run_with_no_generated_rows_is_an_error_result(
    stack: Stack,
) -> None:
    stand_in = StandIn(generation_failures=frozenset({LITE_ID}))
    result = asyncio.run(
        stack.evals.optimize_cost(
            ai_config=AIConfig(stack.config_key, stack.variation_key),
            dataset=stack.dataset_key,
            handlers=[stand_in.handler],
            models=[LITE_KEY],
        )
    )
    (lite,) = result.candidates
    # Every row errored, so no usage was reported and it cannot be priced.
    assert lite.error is not None and "no generation tokens" in lite.error
    assert not lite.acceptable
    assert result.recommended is None


@live
def test_daily_token_limit_stops_the_sweep(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = stack.evals.run
    attempted: list[str] = []

    async def run(**kwargs: Any) -> Any:
        model = kwargs.get("generation", {}).get("model")
        if model is None:
            return await real_run(**kwargs)
        attempted.append(str(model))
        raise LDApiError(
            429,
            "POST",
            "/runs",
            '{"code":"token_limit_exceeded","message":"You\'ve reached your daily '
            'token limit. Please wait until the limit resets."}',
        )

    monkeypatch.setattr(stack.evals, "run", run)
    result = asyncio.run(
        stack.evals.optimize_cost(
            ai_config=AIConfig(stack.config_key, stack.variation_key),
            dataset=stack.dataset_key,
            handlers=[StandIn().handler],
            models=[LITE_KEY, MICRO_KEY],
        )
    )
    assert result.stopped_early == "daily_token_limit"
    assert attempted == [LITE_ID]  # Micro was never tried
    (lite,) = result.candidates
    assert lite.error is not None and "daily token limit" in lite.error
    assert result.baseline.run_id  # the baseline result survives


# ---------------------------------------------------------------------------
# Agent mode with tools
# ---------------------------------------------------------------------------

AGENT_ROWS: list[dict[str, Any]] = [
    {"input": "What is the weather in Denver?", "expected_output": "get_weather"},
    {
        "input": "Any weather alerts in Colorado?",
        "expected_output": "get_alerts",
        "metadata": {"also_allowed": ["get_weather"]},
    },
    {"input": "What causes a rainbow?", "expected_output": "none"},
]
# Calls get_alerts for every row, so it passes only the alerts row.
WRONG_TOOL_MODEL_ID = MICRO_ID


class AgentStandIn:
    """Deterministic ``("Bedrock", "agent")`` handler that calls the run's tools.

    It picks a tool from the question, as a model would, and calls it through
    the ``tool_handlers`` it is given, so the run records the call.
    """

    def __init__(self, no_tool_use: frozenset[str] = frozenset()) -> None:
        # Models that reject any request offering tools, as Bedrock does for a
        # model without tool use.
        self.no_tool_use = no_tool_use
        self.smoke_configs: list[Mapping[str, Any]] = []
        self.smoke_tool_results: list[Any] = []
        self.generation_configs: list[Mapping[str, Any]] = []
        self.generated_by: list[str] = []
        self.handler = create_handler(("Bedrock", "agent"), self._call)

    async def _call(
        self,
        config: Mapping[str, Any],
        user_input: Any = None,
        tool_handlers: Any = None,
        variables: Any = None,
        history: Any = None,
    ) -> dict[str, Any]:
        model_id = str(config["model"]["name"])
        smoke = not str(user_input).endswith("?")
        if smoke:
            self.smoke_configs.append(config)
        if config.get("tools") and model_id in self.no_tool_use:
            raise RuntimeError(
                f"ValidationException: {model_id} does not support tool use\nx"
            )
        if smoke:
            for name in config.get("tools") or {}:
                self.smoke_tool_results.append(
                    await _maybe_await(tool_handlers[name]({}))
                )
            return {"output": "ok", "usage": {"input_tokens": 3, "output_tokens": 1}}
        self.generation_configs.append(config)
        self.generated_by.append(model_id)
        question = str(user_input).lower()
        if model_id == WRONG_TOOL_MODEL_ID or "alert" in question:
            await _maybe_await(tool_handlers["get_alerts"]({"region": "CO"}))
        elif "weather" in question:
            await _maybe_await(tool_handlers["get_weather"]({"city": "Denver"}))
        tokens_in, tokens_out = MODEL_TOKENS.get(model_id, (8, 2))
        return {
            "output": "an answer",
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out},
        }


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _weather_tools() -> list[EvalTool]:
    def get_weather(args: dict[str, Any]) -> str:
        return f"sunny in {args['city']}"

    def get_alerts(args: dict[str, Any]) -> str:
        return f"no alerts in {args['region']}"

    return [
        EvalTool(
            key="get_weather",
            implementation=get_weather,
            schema={"type": "object", "properties": {"city": {"type": "string"}}},
            description="Current weather in a city.",
        ),
        EvalTool(
            key="get_alerts",
            implementation=get_alerts,
            schema={"type": "object", "properties": {"region": {"type": "string"}}},
            description="Severe weather alerts for a US state.",
        ),
    ]


def called_expected_tools(
    row: DatasetRow, output: Any, tool_calls: list[ToolInvocation]
) -> float:
    """``tool_eval.py``'s rule: ``expected`` is a comma-separated list of tools
    or ``none``. Every listed tool answered (no error) at least as often as it
    is listed, and no tool outside it and ``metadata.also_allowed`` was called.
    """
    expected = str(row.expected_output)
    if expected == "none":
        return 0.0 if tool_calls else 1.0
    wanted = Counter(expected.split(","))
    answered = Counter(
        call.name
        for call in tool_calls
        if call.error is None
        and call.result
        and not str(call.result).startswith("Error:")
    )
    allowed = set((row.metadata or {}).get("also_allowed", []))
    unexpected = {call.name for call in tool_calls} - wanted.keys() - allowed
    passed = not unexpected and all(answered[t] >= n for t, n in wanted.items())
    return 1.0 if passed else 0.0


TOOL_SCORER = Scorer(name="called-expected-tools", fn=called_expected_tools)


def _create_agent_config(
    project: str,
    key: str,
    *,
    judge_key: str | None = None,
    tool_key: str | None = None,
) -> None:
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-configs",
        {"key": key, "name": key, "mode": "agent"},
    )
    variation: dict[str, Any] = {
        "key": "base",
        "name": "base",
        "modelConfigKey": HAIKU_KEY,
        "instructions": "You are a weather assistant. Use the tools for live data.",
    }
    if judge_key is not None:
        variation["judgeConfiguration"] = {
            "judges": [{"judgeConfigKey": judge_key, "samplingRate": 1}]
        }
    if tool_key is not None:
        variation["tools"] = [{"key": tool_key, "version": 1}]
    _rest("POST", f"/api/v2/projects/{project}/ai-configs/{key}/variations", variation)


def _create_library_tool(project: str, key: str) -> None:
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-tools",
        {
            "key": key,
            "description": "Current weather in a city.",
            "schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    )


@dataclass
class AgentStack:
    project: str
    config_key: str
    dataset_key: str
    judge_key: str
    judged_config_key: str
    tool_config_key: str
    evals: EvaluationsModule


@pytest.fixture(scope="module")
def agent_stack() -> Iterator[AgentStack]:
    if os.environ.get("LD_COST_IT") != "1":
        pytest.skip("needs the local cost stack")
    project = os.environ["LD_PROJECT_KEY"]
    suffix = secrets.token_hex(3)
    config_key = f"cost-agent-cfg-{suffix}"
    dataset_key = f"cost-agent-ds-{suffix}"
    judge_key = f"cost-agent-judge-{suffix}"
    judged_config_key = f"cost-agent-judged-{suffix}"
    tool_key = f"cost_agent_tool_{suffix}"
    tool_config_key = f"cost-agent-tooled-{suffix}"
    _create_agent_config(project, config_key)
    _create_judge(project, judge_key, HAIKU_KEY)
    _create_agent_config(project, judged_config_key, judge_key=judge_key)
    _create_library_tool(project, tool_key)
    _create_agent_config(project, tool_config_key, tool_key=tool_key)
    _create_dataset(project, dataset_key, AGENT_ROWS)
    yield AgentStack(
        project,
        config_key,
        dataset_key,
        judge_key,
        judged_config_key,
        tool_config_key,
        init_evaluations(),
    )


@pytest.fixture(scope="module")
def agent_sweep(
    agent_stack: AgentStack,
) -> Iterator[tuple[CostOptimizationResult, AgentStandIn]]:
    stand_in = AgentStandIn()
    result = asyncio.run(
        agent_stack.evals.optimize_cost(
            ai_config=AIConfig(agent_stack.config_key, "base"),
            dataset=agent_stack.dataset_key,
            handlers=[stand_in.handler],
            tools=_weather_tools(),
            criteria=[TOOL_SCORER],
            models=[LITE_KEY, MICRO_KEY],
        )
    )
    yield result, stand_in


@live
def test_agent_sweep_scores_tool_calls_and_recommends(
    agent_sweep: tuple[CostOptimizationResult, AgentStandIn],
) -> None:
    result, stand_in = agent_sweep
    baseline = result.baseline
    lite, micro = result.candidates
    assert [
        baseline.model_config_key,
        lite.model_config_key,
        micro.model_config_key,
    ] == [
        HAIKU_KEY,
        LITE_KEY,
        MICRO_KEY,
    ]
    assert baseline.pass_rate == 1.0 and baseline.verdict == "pass"
    assert baseline.input_tokens == 3 * MODEL_TOKENS[HAIKU_ID][0]
    assert lite.pass_rate == 1.0 and lite.acceptable
    # Micro calls get_alerts for every row: only the alerts row passes.
    assert micro.pass_rate == pytest.approx(1 / 3)
    assert micro.verdict == "fail" and not micro.acceptable
    assert result.recommended is not None
    assert result.recommended.model_config_key == LITE_KEY
    assert set(stand_in.generated_by) == {HAIKU_ID, LITE_ID, MICRO_ID}


@live
def test_agent_sweep_gives_every_run_the_tools_and_instructions(
    agent_sweep: tuple[CostOptimizationResult, AgentStandIn],
) -> None:
    _, stand_in = agent_sweep
    assert len(stand_in.generation_configs) == 9
    for config in stand_in.generation_configs:
        assert set(config["tools"]) == {"get_weather", "get_alerts"}
        assert config["instructions"].startswith("You are a weather assistant.")


@live
def test_agent_smoke_calls_offer_one_trivial_tool(
    agent_sweep: tuple[CostOptimizationResult, AgentStandIn],
) -> None:
    _, stand_in = agent_sweep
    smoked = [config["model"]["name"] for config in stand_in.smoke_configs]
    assert smoked == [HAIKU_ID, LITE_ID, MICRO_ID]
    for config in stand_in.smoke_configs:
        assert config["provider"] == {"name": "Bedrock"}
        assert list(config["tools"]) == ["ping"]
        assert config["instructions"]
    assert stand_in.smoke_tool_results == ["ok", "ok", "ok"]


@live
def test_agent_mode_without_an_agent_handler_fails_preflight(
    agent_stack: AgentStack,
) -> None:
    messages_only = StandIn()
    evaluation_key = f"cost-agent-nohandler-{secrets.token_hex(3)}"
    with pytest.raises(CostOptimizationError, match=r"\('Bedrock', 'agent'\)"):
        asyncio.run(
            agent_stack.evals.optimize_cost(
                ai_config=AIConfig(agent_stack.config_key, "base"),
                dataset=agent_stack.dataset_key,
                handlers=[messages_only.handler],
                tools=_weather_tools(),
                criteria=[TOOL_SCORER],
                key=evaluation_key,
            )
        )
    assert messages_only.smoked == [] and messages_only.generated_by == []
    assert (
        agent_stack.evals._runner._get_offline_evaluation(
            agent_stack.project, evaluation_key
        )
        is None
    )


@live
@pytest.mark.parametrize("judges_from", ["criteria", "variation"])
def test_agent_mode_judges_need_a_messages_handler_before_the_smoke_call(
    agent_stack: AgentStack, judges_from: str
) -> None:
    stand_in = AgentStandIn()
    evaluation_key = f"cost-agent-nojudgehandler-{secrets.token_hex(3)}"
    if judges_from == "criteria":
        config_key = agent_stack.config_key
        criteria: list[Any] | None = [TOOL_SCORER, Judge(key=agent_stack.judge_key)]
    else:
        config_key = agent_stack.judged_config_key
        criteria = None
    with pytest.raises(CostOptimizationError, match=r"\('Bedrock', 'messages'\)"):
        asyncio.run(
            agent_stack.evals.optimize_cost(
                ai_config=AIConfig(config_key, "base"),
                dataset=agent_stack.dataset_key,
                handlers=[stand_in.handler],
                tools=_weather_tools(),
                criteria=criteria,
                key=evaluation_key,
            )
        )
    assert stand_in.smoke_configs == [] and stand_in.generated_by == []
    assert (
        agent_stack.evals._runner._get_offline_evaluation(
            agent_stack.project, evaluation_key
        )
        is None
    )


@live
def test_variation_tools_without_tools_fail_before_the_smoke_call(
    agent_stack: AgentStack,
) -> None:
    stand_in = AgentStandIn()
    evaluation_key = f"cost-agent-notoolimpl-{secrets.token_hex(3)}"
    with pytest.raises(CostOptimizationError, match="Pass tools="):
        asyncio.run(
            agent_stack.evals.optimize_cost(
                ai_config=AIConfig(agent_stack.tool_config_key, "base"),
                dataset=agent_stack.dataset_key,
                handlers=[stand_in.handler],
                criteria=[TOOL_SCORER],
                key=evaluation_key,
            )
        )
    assert stand_in.smoke_configs == [] and stand_in.generated_by == []
    assert (
        agent_stack.evals._runner._get_offline_evaluation(
            agent_stack.project, evaluation_key
        )
        is None
    )


@live
def test_a_candidate_without_tool_use_fails_its_smoke_call(
    agent_stack: AgentStack,
) -> None:
    stand_in = AgentStandIn(no_tool_use=frozenset({MICRO_ID}))
    result = asyncio.run(
        agent_stack.evals.optimize_cost(
            ai_config=AIConfig(agent_stack.config_key, "base"),
            dataset=agent_stack.dataset_key,
            handlers=[stand_in.handler],
            tools=_weather_tools(),
            criteria=[TOOL_SCORER],
            models=[MICRO_KEY],
        )
    )
    (micro,) = result.candidates
    assert micro.run_id is None and not micro.acceptable
    assert micro.error is not None and "does not support tool use" in micro.error
    assert MICRO_ID not in stand_in.generated_by
    assert result.recommended is None


@live
def test_a_baseline_without_tool_use_fails_preflight(
    agent_stack: AgentStack,
) -> None:
    stand_in = AgentStandIn(no_tool_use=frozenset({HAIKU_ID}))
    evaluation_key = f"cost-agent-notools-{secrets.token_hex(3)}"
    with pytest.raises(CostOptimizationError, match="does not support tool use"):
        asyncio.run(
            agent_stack.evals.optimize_cost(
                ai_config=AIConfig(agent_stack.config_key, "base"),
                dataset=agent_stack.dataset_key,
                handlers=[stand_in.handler],
                tools=_weather_tools(),
                criteria=[TOOL_SCORER],
                key=evaluation_key,
            )
        )
    assert stand_in.generated_by == []
    assert (
        agent_stack.evals._runner._get_offline_evaluation(
            agent_stack.project, evaluation_key
        )
        is None
    )


@live
def test_a_non_bedrock_judge_in_criteria_fails_preflight(stack: Stack) -> None:
    stand_in = StandIn()
    with pytest.raises(CostOptimizationError) as raised:
        asyncio.run(
            stack.evals.optimize_cost(
                ai_config=AIConfig(stack.config_key, stack.variation_key),
                dataset=stack.dataset_key,
                handlers=[stand_in.handler],
                criteria=[Judge(key=stack.other_judge_key)],
            )
        )
    assert stack.other_judge_key in str(raised.value)
    assert stand_in.smoked == [] and stand_in.generated_by == []


# ---------------------------------------------------------------------------
# Unit tests: no stack needed
# ---------------------------------------------------------------------------


class FakeTransport:
    def __init__(self, status: int, body: Any) -> None:
        self.status, self.body = status, body
        self.requests: list[tuple[str, str]] = []

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        self.requests.append((method, url))
        return HttpResponse(status=self.status, body=json.dumps(self.body))


async def test_features_route_404_raises_not_enabled_before_any_run() -> None:
    transport = FakeTransport(404, {"message": "nope"})
    evals = EvaluationsModule(
        LDApiClient(api_key="token", transport=transport), "proj", "sdk-key"
    )
    with pytest.raises(
        CostOptimizationNotEnabledError,
        match="does not support cost optimization yet",
    ):
        await evals.optimize_cost(
            ai_config=AIConfig("cfg", "var"),
            dataset="ds",
            handlers=[StandIn().handler],
        )
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_candidates": 0},
        {"quality_tolerance": -0.1},
        {"quality_tolerance": float("nan")},
        {"concurrency": 0},
        {"key": "Not A Key"},
        {"dataset": " "},
    ],
)
async def test_invalid_arguments_fail_before_any_request(
    kwargs: dict[str, Any],
) -> None:
    transport = FakeTransport(200, {"costOptimization": True})
    evals = EvaluationsModule(
        LDApiClient(api_key="token", transport=transport), "proj", "sdk-key"
    )
    args: dict[str, Any] = {
        "ai_config": AIConfig("cfg", "var"),
        "dataset": "ds",
        "handlers": [StandIn().handler],
        **kwargs,
    }
    with pytest.raises(CostOptimizationError):
        await evals.optimize_cost(**args)
    assert transport.requests == []


async def test_smoke_call_succeeds() -> None:
    stand_in = StandIn()
    assert await smoke_call(stand_in.handler, MICRO_ID) is None


async def test_smoke_call_sends_one_small_completion_request() -> None:
    seen: list[Mapping[str, Any]] = []

    async def handler(config: Mapping[str, Any], *_: Any) -> dict[str, Any]:
        seen.append(config)
        return {"output": "ok", "usage": {}}

    assert await smoke_call(handler, MICRO_ID) is None  # type: ignore[arg-type]
    assert seen == [
        {
            "provider": {"name": "Bedrock"},
            "model": {"name": MICRO_ID, "parameters": {"max_tokens": 5}},
            "messages": [{"role": "user", "content": "Reply with ok"}],
        }
    ]


async def test_agent_smoke_call_sends_instructions_and_a_question() -> None:
    seen: list[tuple[Mapping[str, Any], Any, Any]] = []

    async def handler(
        config: Mapping[str, Any], user_input: Any = None, tool_handlers: Any = None
    ) -> dict[str, Any]:
        seen.append((config, user_input, tool_handlers))
        return {"output": "ok", "usage": {}}

    assert await smoke_call(handler, MICRO_ID, mode="agent") is None  # type: ignore[arg-type]
    ((config, user_input, tool_handlers),) = seen
    assert config["provider"] == {"name": "Bedrock"}
    assert config["model"]["name"] == MICRO_ID
    assert config["instructions"]
    assert "messages" not in config and "tools" not in config
    assert user_input == "Reply with ok"
    assert not tool_handlers


async def test_smoke_call_with_tools_offers_one_trivial_tool() -> None:
    seen: list[tuple[Mapping[str, Any], Any]] = []

    async def handler(
        config: Mapping[str, Any], user_input: Any = None, tool_handlers: Any = None
    ) -> dict[str, Any]:
        seen.append((config, tool_handlers))
        return {"output": "ok", "usage": {}}

    for mode in ("agent", "messages"):
        assert (
            await smoke_call(handler, MICRO_ID, mode=mode, with_tool=True)  # type: ignore[arg-type]
            is None
        )
    for config, tool_handlers in seen:
        assert list(config["tools"]) == ["ping"]
        assert config["tools"]["ping"]["parameters"]["type"] == "object"
        assert list(tool_handlers) == ["ping"]
        assert tool_handlers["ping"]({}) == "ok"
    # The messages smoke call is the completion one, plus the tool.
    messages_config = seen[1][0]
    assert messages_config["messages"] == [{"role": "user", "content": "Reply with ok"}]


async def test_smoke_call_reports_a_model_without_tool_use() -> None:
    async def no_tools(config: Mapping[str, Any], *_: Any) -> Any:
        if config.get("tools"):
            raise RuntimeError(
                "ValidationException: This model doesn't support tool use."
            )
        return {"output": "ok", "usage": {}}

    assert await smoke_call(no_tools, MICRO_ID, mode="agent") is None  # type: ignore[arg-type]
    reason = await smoke_call(no_tools, MICRO_ID, mode="agent", with_tool=True)  # type: ignore[arg-type]
    assert reason is not None and "doesn't support tool use" in reason


async def test_smoke_call_reports_failure_reason() -> None:
    async def failing(*_: Any) -> Any:
        raise RuntimeError("AccessDeniedException: no access\nsecret line")

    reason = await smoke_call(failing, MICRO_ID)  # type: ignore[arg-type]
    assert reason is not None
    assert "AccessDeniedException" in reason
    assert "RuntimeError" in reason
    assert "\n" not in reason
    assert "secret line" not in reason


def _result(
    key: str,
    *,
    cost: float | None,
    pass_rate: float | None = 1.0,
    verdict: str | None = "pass",
    baseline: bool = False,
    error: str | None = None,
    acceptable: bool = True,
) -> ModelCostResult:
    return ModelCostResult(
        model_config_key=key,
        is_baseline=baseline,
        run_id=None if error else f"run-{key}",
        url=None,
        input_tokens=0,
        output_tokens=0,
        cost_usd=cost,
        cost_per_row=None if cost is None else cost / 3,
        pass_rate=pass_rate,
        verdict=verdict,  # type: ignore[arg-type]
        cost_change=None,
        pass_rate_change=None,
        acceptable=acceptable,
        error=error,
    )


@pytest.mark.parametrize(
    ("verdict", "pass_rate", "expected"),
    [
        ("pass", 0.90, True),
        (None, 0.89, True),
        ("fail", 0.99, False),
        ("pass", 0.87, False),
        ("pass", 0.88, True),  # exactly baseline minus tolerance
        ("pass", None, False),
    ],
)
def test_acceptable_rule(
    verdict: str | None, pass_rate: float | None, expected: bool
) -> None:
    assert (
        _is_acceptable(
            verdict,  # type: ignore[arg-type]
            pass_rate,
            baseline_pass_rate=0.90,
            quality_tolerance=0.02,
        )
        is expected
    )


def test_recommend_picks_cheapest_acceptable_cheaper_than_baseline() -> None:
    baseline = _result("base", cost=10.0, baseline=True)
    cheap_bad = _result("cheap-bad", cost=1.0, acceptable=False, verdict="fail")
    mid = _result("mid", cost=4.0)
    cheap = _result("cheap", cost=2.0)
    errored = _result("errored", cost=None, error="boom", acceptable=False)
    pricey = _result("pricey", cost=12.0)
    assert _recommend(baseline, [cheap_bad, mid, cheap, errored, pricey]) is cheap
    assert _recommend(baseline, [cheap_bad, errored, pricey]) is None
    assert _recommend(baseline, []) is None


def test_daily_limit_error_detection() -> None:
    limit = LDApiError(
        429,
        "POST",
        "/runs",
        '{"message": "You\'ve reached your daily token limit. Please wait"}',
    )
    assert _is_daily_limit_error(limit)
    assert not _is_daily_limit_error(LDApiError(429, "POST", "/runs", "slow down"))
    assert not _is_daily_limit_error(
        LDApiError(500, "POST", "/runs", "daily token limit")
    )
    assert not _is_daily_limit_error(RuntimeError("daily token limit"))


def _priced(key: str, price: float) -> CostCandidate:
    model = PricedModel(key, key.removeprefix("Bedrock."), "Bedrock", price, price)
    return CostCandidate(model, price)


async def test_failed_smoke_call_falls_back_to_nearest_unused_model() -> None:
    pool = [_priced(f"Bedrock.m{i}", p) for i, p in enumerate([8e-6, 4e-6, 2e-6, 1e-6])]
    chosen = pool[1]  # 4e-6 fails
    spare = [pool[0], pool[2], pool[3]]
    attempted: list[str] = []

    async def smoke(model: PricedModel) -> str | None:
        attempted.append(model.key)
        return "AccessDenied" if model.key == chosen.model.key else None

    picked, reasons = await _smoke_with_fallback(chosen, spare, smoke)
    # 2e-6 and 8e-6 are equally near in log price; ties go to the cheaper.
    assert picked is not None and picked.model.key == "Bedrock.m2"
    assert attempted == ["Bedrock.m1", "Bedrock.m2"]
    assert reasons == {"Bedrock.m1": "AccessDenied"}
    assert [c.model.key for c in spare] == ["Bedrock.m0", "Bedrock.m3"]  # m2 consumed


async def test_smoke_fallback_gives_up_when_no_model_works() -> None:
    chosen = _priced("Bedrock.a", 2e-6)
    spare = [_priced("Bedrock.b", 1e-6)]

    async def smoke(model: PricedModel) -> str | None:
        return f"nope {model.key}"

    picked, reasons = await _smoke_with_fallback(chosen, spare, smoke)
    assert picked is None
    assert set(reasons) == {"Bedrock.a", "Bedrock.b"}
    assert spare == []


def test_validate_explicit_models_rejects_bad_keys_before_any_run() -> None:
    approved = approved_bedrock_models()
    by_key = {key: _model_for(key) for key in approved[:3]}
    baseline = by_key[approved[0]]
    priced = list(by_key.values())
    assert [
        m.key for m in _validate_explicit_models([approved[1]], baseline, priced)
    ] == [approved[1]]
    with pytest.raises(CostOptimizationError, match="not an approved"):
        _validate_explicit_models(["Bedrock.nope"], baseline, priced)
    with pytest.raises(CostOptimizationError, match="no price"):
        _validate_explicit_models([approved[5]], baseline, priced)
    with pytest.raises(CostOptimizationError, match="baseline"):
        _validate_explicit_models([baseline.key], baseline, priced)
    with pytest.raises(CostOptimizationError, match="at least one"):
        _validate_explicit_models([], baseline, priced)
    # A repeated key is one model.
    assert (
        len(_validate_explicit_models([approved[1], approved[1]], baseline, priced))
        == 1
    )


def _model_for(key: str) -> PricedModel:
    return PricedModel(key, key.removeprefix("Bedrock."), "Bedrock", 1e-6, 5e-6)


def test_cost_tab_url_encodes_keys() -> None:
    url = _cost_tab_url(
        "https://ld.example", "my proj", "a/b c", "v&1=x", "ds-id", "ev/1"
    )
    assert url == (
        "https://ld.example/projects/my%20proj/ai/evaluations"
        "?view=cost&configKey=a%2Fb%20c&variationKey=v%261%3Dx&datasetId=ds-id&evaluationId=ev%2F1"
    )
