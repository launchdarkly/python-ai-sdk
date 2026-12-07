"""AI Config cost optimization: pricing, candidate selection and the sweep."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import TYPE_CHECKING, Any, Literal

from launchdarkly_ai_server.evaluations.api import (
    CostOptimizationError,
    CostOptimizationNotEnabledError,
    EvaluationsError,
    LDApiError,
    segment,
)
from launchdarkly_ai_server.evaluations.criteria import Criterion, Judge
from launchdarkly_ai_server.evaluations.runner import (
    EvalHandler,
    describe_handlers,
    select_eval_handler,
)
from launchdarkly_ai_server.evaluations.tools import EvalTool, validate_tools
from launchdarkly_ai_server.evaluations.types import (
    AIConfig,
    AIConfigVariation,
    EvalRunResult,
    EvalVerdict,
)
from launchdarkly_ai_server.lifecycle import extract_variation

if TYPE_CHECKING:
    from launchdarkly_ai_server.evaluations.module import EvaluationsModule

logger = logging.getLogger(__name__)

BEDROCK = "Bedrock"
DAILY_TOKEN_LIMIT = "daily_token_limit"
_DAILY_LIMIT_PHRASE = "daily token limit"
_PASS_RATE_EPSILON = 1e-9
#: A run with more than this share of its rows lost to an unavailable
#: provider is too incomplete to judge, so it gets no verdict.
_MAX_PROVIDER_ERROR_SHARE = 0.10
_MAX_REASON_LENGTH = 300


@dataclass(frozen=True)
class PricedModel:
    key: str
    model_id: str
    provider: str
    cost_per_input_token: float
    cost_per_output_token: float


@dataclass(frozen=True)
class CostCandidate:
    model: PricedModel
    price_per_row: float


def priced_model_from_api(data: Mapping[str, Any]) -> PricedModel | None:
    """Build a ``PricedModel`` from a model-config payload.

    Returns ``None`` when the identity is missing or either per-token price is
    missing or not a positive number.
    """
    key, model_id, provider = data.get("key"), data.get("id"), data.get("provider")
    if not (
        isinstance(key, str) and isinstance(model_id, str) and isinstance(provider, str)
    ):
        return None
    prices: list[float] = []
    for price_field in ("costPerInputToken", "costPerOutputToken"):
        value = data.get(price_field)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            return None
        prices.append(float(value))
    return PricedModel(key, model_id, provider, prices[0], prices[1])


def approved_bedrock_models() -> list[str]:
    """Return the approved Bedrock model config keys, most expensive first."""
    text = (
        resources.files(__package__)
        .joinpath("approved_bedrock_models.json")
        .read_text(encoding="utf-8")
    )
    models = json.loads(text)["models"]
    return [str(key) for key in models]


def price_per_row(
    model: PricedModel, avg_input_tokens: float, avg_output_tokens: float
) -> float:
    return (
        avg_input_tokens * model.cost_per_input_token
        + avg_output_tokens * model.cost_per_output_token
    )


def select_cost_candidates(
    baseline: PricedModel,
    priced: Sequence[PricedModel],
    approved: Sequence[str],
    avg_input_tokens: float,
    avg_output_tokens: float,
    limit: int = 5,
) -> list[CostCandidate]:
    """Pick up to ``limit`` approved models cheaper than the baseline.

    If more than ``limit`` are cheaper, choose models nearest (in log price)
    to ``limit`` log-spaced targets between the baseline and the cheapest
    approved model. Returns most expensive first.
    """
    approved_keys = set(approved)

    def priced_row(model: PricedModel) -> float:
        return price_per_row(model, avg_input_tokens, avg_output_tokens)

    approved_priced = [
        CostCandidate(m, priced_row(m))
        for m in priced
        if m.key in approved_keys and priced_row(m) > 0
    ]
    p_base = priced_row(baseline)
    cheaper = sorted(
        (
            c
            for c in approved_priced
            if c.model.key != baseline.key and c.price_per_row < p_base
        ),
        key=lambda c: c.price_per_row,
        reverse=True,
    )
    if len(cheaper) <= limit:
        return cheaper

    p_min = min(c.price_per_row for c in approved_priced)
    targets = [p_base * (p_min / p_base) ** (k / limit) for k in range(1, limit + 1)]
    remaining = list(cheaper)
    chosen: list[CostCandidate] = []
    for target in targets:
        best = min(
            remaining,
            key=lambda c: (
                abs(math.log(c.price_per_row) - math.log(target)),
                c.price_per_row,
            ),
        )
        remaining.remove(best)
        chosen.append(best)
    return sorted(chosen, key=lambda c: c.price_per_row, reverse=True)


def inference_profile_prefix(aws_region: str | None) -> str | None:
    if not aws_region:
        return None
    if aws_region.startswith("us-gov-"):
        return "us-gov"
    if aws_region.startswith("us-"):
        return "us"
    if aws_region.startswith("eu-"):
        return "eu"
    if aws_region.startswith("ap-"):
        return "apac"
    if aws_region.startswith("ca-"):
        return "ca"
    return None


_MAX_KEY_LENGTH = 128
_SUFFIX = ".cost"


def evaluation_key_for(config_key: str, variation_key: str) -> str:
    def clean(name: str, value: str) -> str:
        cleaned = re.sub(r"[^a-z0-9._-]+", "-", value.lower()).strip("-._")
        if not cleaned:
            raise EvaluationsError(
                f"cannot build an evaluation key: {name} {value!r} has no "
                "letters or digits"
            )
        return cleaned

    base = f"{clean('config_key', config_key)}.{clean('variation_key', variation_key)}"
    base = base[: _MAX_KEY_LENGTH - len(_SUFFIX)].rstrip("-._")
    return f"{base}{_SUFFIX}"


@dataclass
class ModelCostResult:
    """One model's run in a cost optimization sweep.

    ``cost_usd`` is the measured total. ``cost_per_row`` divides it by the rows
    the provider answered, so a run that lost rows does not look cheaper.
    ``cost_change`` is the fractional change in cost per row against the
    baseline (``-0.9`` is 90% cheaper) and ``pass_rate_change`` the difference
    in pass rate (``-0.05`` is five points lower). Both are ``None`` for the
    baseline and for a model whose run did not produce a result. ``error`` is
    set, ``run_id`` is ``None`` and ``acceptable`` is ``False`` for a model
    that never ran or whose run failed.

    ``provider_errors`` counts the rows lost to an unavailable provider after
    their retries. They are left out of ``pass_rate`` and ``verdict``. When
    they are more than 10% of the rows, ``verdict`` is ``None``, ``error``
    says the provider was unavailable, and ``acceptable`` is ``False``, while
    ``run_id`` stays set.
    """

    model_config_key: str
    is_baseline: bool
    run_id: str | None
    url: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    cost_per_row: float | None
    pass_rate: float | None
    verdict: EvalVerdict | None
    cost_change: float | None
    pass_rate_change: float | None
    acceptable: bool
    error: str | None = None
    provider_errors: int = 0


@dataclass
class CostOptimizationResult:
    """The outcome of ``EvaluationsModule.optimize_cost()``.

    ``candidates`` lists the models tried, most expensive first. ``recommended``
    is the cheapest acceptable candidate that costs less than the baseline, or
    ``None``. ``stopped_early`` names why the sweep ended before every
    candidate ran (``"daily_token_limit"``). ``url`` opens this sweep's cost
    comparison page: its evaluation and dataset, with its baseline run.
    """

    evaluation_key: str
    dataset: str
    quality_tolerance: float
    baseline: ModelCostResult
    candidates: list[ModelCostResult] = field(default_factory=list)
    recommended: ModelCostResult | None = None
    stopped_early: str | None = None
    url: str | None = None


def _aws_region() -> str:
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    return region or "unknown (AWS_REGION is not set)"


_SMOKE_PROMPT = "Reply with ok"
_SMOKE_INSTRUCTIONS = "This is a connectivity check. Reply with ok."
_SMOKE_TOOL = "ping"
# Room for a tool call, should the model make one, so it is not cut short.
_SMOKE_TOOL_MAX_TOKENS = 64


def _smoke_tool(_arguments: Any = None) -> str:
    return "ok"


async def smoke_call(
    handler: EvalHandler,
    model_id: str,
    provider: str = BEDROCK,
    *,
    mode: Literal["agent", "messages"] = "messages",
    with_tool: bool = False,
) -> str | None:
    """Send one tiny request through *handler*.

    In ``"messages"`` mode the request is one user message; in ``"agent"``
    mode it is instructions plus a user input, as an agent handler expects.
    ``with_tool`` also offers one trivial tool, so a model without tool use
    fails here instead of on every row of its run.

    Returns ``None`` on success, otherwise ``"ExceptionClass: first line of the
    message"``. It never raises and never returns more than that one line, so a
    caller can show the reason without leaking anything else.
    """
    max_tokens = _SMOKE_TOOL_MAX_TOKENS if with_tool else 5
    config: dict[str, Any] = {
        "provider": {"name": provider},
        "model": {"name": model_id, "parameters": {"max_tokens": max_tokens}},
    }
    user_input: str | None = None
    if mode == "agent":
        config["instructions"] = _SMOKE_INSTRUCTIONS
        user_input = _SMOKE_PROMPT
    else:
        config["messages"] = [{"role": "user", "content": _SMOKE_PROMPT}]
    tool_handlers: dict[str, Any] | None = None
    if with_tool:
        config["tools"] = {
            _SMOKE_TOOL: {
                "description": "Returns ok. Only call it when asked to.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Any text."}
                    },
                },
            }
        }
        tool_handlers = {_SMOKE_TOOL: _smoke_tool}
    try:
        await handler(config, user_input, tool_handlers)
    except Exception as exc:  # any failure is reported, never raised
        lines = str(exc).splitlines()
        first = lines[0].strip()[:_MAX_REASON_LENGTH] if lines else ""
        return f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return None


def _is_acceptable(
    verdict: EvalVerdict | None,
    pass_rate: float | None,
    *,
    baseline_pass_rate: float,
    quality_tolerance: float,
    error: str | None = None,
) -> bool:
    """A model is acceptable unless its run errored, it failed its verdict, or
    it lost too much quality."""
    if error is not None or verdict == "fail" or pass_rate is None:
        return False
    return pass_rate >= baseline_pass_rate - quality_tolerance - _PASS_RATE_EPSILON


def _recommend(
    baseline: ModelCostResult, candidates: Sequence[ModelCostResult]
) -> ModelCostResult | None:
    """The acceptable candidate cheapest per answered row, if cheaper than the
    baseline per row. Per row, so a run that lost rows cannot win on its total."""
    baseline_per_row = baseline.cost_per_row
    if baseline_per_row is None:
        return None
    eligible = [
        candidate
        for candidate in candidates
        if candidate.acceptable
        and not candidate.is_baseline
        and candidate.cost_per_row is not None
        and candidate.cost_per_row < baseline_per_row
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda candidate: candidate.cost_per_row or math.inf)


def _cost_change(result: ModelCostResult, baseline: ModelCostResult) -> float | None:
    """The fractional change in cost per answered row against the baseline."""
    if result.cost_per_row is None or not baseline.cost_per_row:
        return None
    return (result.cost_per_row - baseline.cost_per_row) / baseline.cost_per_row


def _is_daily_limit_error(error: BaseException) -> bool:
    return (
        isinstance(error, LDApiError)
        and error.status == 429
        and _DAILY_LIMIT_PHRASE in error.body.lower()
    )


async def _smoke_with_fallback(
    chosen: CostCandidate,
    spare: list[CostCandidate],
    smoke: Callable[[PricedModel], Awaitable[str | None]],
) -> tuple[CostCandidate | None, dict[str, str]]:
    """Smoke-call *chosen*; on failure try the nearest unused spare model.

    "Nearest" is by log price per row, ties to the cheaper. Each model tried
    after *chosen* is removed from *spare*, so no model runs for two steps.
    Returns the first model whose smoke call succeeds (or ``None``) and the
    failure reason of every model that failed.
    """
    failures: dict[str, str] = {}
    current: CostCandidate | None = chosen
    while current is not None:
        reason = await smoke(current.model)
        if reason is None:
            return current, failures
        failures[current.model.key] = reason
        if not spare:
            return None, failures
        target = math.log(chosen.price_per_row)
        current = min(
            spare,
            key=lambda c: (
                round(abs(math.log(c.price_per_row) - target), 9),
                c.price_per_row,
            ),
        )
        spare.remove(current)
    return None, failures


def _cost_tab_url(
    ui_base_uri: str,
    project_key: str,
    *,
    evaluation_id: str,
    dataset_id: str,
    baseline_run_id: str,
) -> str:
    """The comparison page for one sweep.

    SDK-created offline evaluations are not linked to the AI Config, so the
    page is scoped by evaluation and dataset, and the baseline run tells this
    sweep apart from others on the same dataset.
    """
    query = urllib.parse.urlencode(
        {"datasetId": dataset_id, "baselineRunId": baseline_run_id},
        quote_via=urllib.parse.quote,
    )
    return (
        f"{ui_base_uri}/projects/{segment(project_key)}/ai/evaluations/"
        f"{segment(evaluation_id)}/cost?{query}"
    )


def _validate_sweep_arguments(
    module: EvaluationsModule,
    *,
    ai_config: AIConfig,
    dataset: str,
    handlers: Sequence[EvalHandler],
    tools: Sequence[EvalTool] | None,
    criteria: Sequence[Criterion] | None,
    key: str | None,
    max_candidates: int,
    quality_tolerance: float,
    concurrency: int,
) -> tuple[str, list[EvalHandler]]:
    """Check every argument before any request. Returns the key and handler pool."""
    if not isinstance(dataset, str) or not dataset.strip():
        raise CostOptimizationError("dataset must be the key of a hosted dataset")
    if max_candidates < 1:
        raise CostOptimizationError("max_candidates must be at least 1")
    if not math.isfinite(quality_tolerance) or quality_tolerance < 0:
        raise CostOptimizationError(
            "quality_tolerance must be a number that is not negative"
        )
    try:
        evaluation_key = key or evaluation_key_for(ai_config.key, ai_config.variation)
        module._validate_run_args(
            key=evaluation_key,
            concurrency=concurrency,
            poll_interval_seconds=0,
            poll_timeout_seconds=0,
        )
        pool = module._validate_handlers(None, handlers)
        validate_tools(list(tools or []), module.project_key)
        if criteria is not None:
            module._validate_criteria(list(criteria))
    except CostOptimizationError:
        raise
    except EvaluationsError as error:
        raise CostOptimizationError(str(error)) from error
    return evaluation_key, pool


async def _check_judges(
    module: EvaluationsModule, project_key: str, judge_keys: Sequence[str]
) -> None:
    """Every judge of the variation must run on Bedrock, like the models."""
    await module._resolve_client()
    context = {"kind": "evaluation", "key": project_key}
    for judge_key in judge_keys:
        try:
            variation = await extract_variation(judge_key, context)
        except Exception as error:
            raise CostOptimizationError(
                f"Failed to resolve LaunchDarkly judge {judge_key!r}: {error}"
            ) from error
        config = variation.get("config")
        provider = config.get("provider") if isinstance(config, Mapping) else None
        name = provider.get("name") if isinstance(provider, Mapping) else None
        if name != BEDROCK:
            raise CostOptimizationError(
                f"Judge {judge_key!r} runs on provider {name!r}. Cost "
                f"optimization needs every judge on {BEDROCK}, so that one "
                "handler serves the whole sweep."
            )


def _smoke_failure(model_id: str, reason: str) -> CostOptimizationError:
    return CostOptimizationError(
        f"Bedrock model {model_id!r} failed its smoke call in region "
        f"{_aws_region()}: {reason}. Check that the model is enabled in that "
        "region and that your AWS credentials can invoke it."
    )


def _failed_result(model: PricedModel, error: str) -> ModelCostResult:
    return ModelCostResult(
        model_config_key=model.key,
        is_baseline=False,
        run_id=None,
        url=None,
        input_tokens=0,
        output_tokens=0,
        cost_usd=None,
        cost_per_row=None,
        pass_rate=None,
        verdict=None,
        cost_change=None,
        pass_rate_change=None,
        acceptable=False,
        error=error,
    )


def _generation_tokens(run: EvalRunResult) -> tuple[int, int]:
    """The run's generation (input, output) tokens, as its handlers reported them."""
    usage = run.generation_usage
    return (usage.input_tokens, usage.output_tokens) if usage else (0, 0)


def _pass_rate(run: EvalRunResult) -> float | None:
    """Passed rows over the rows the provider answered."""
    judged = run.summary.total_rows - run.provider_errors
    return run.summary.passed_rows / judged if judged > 0 else None


def _verdict(run: EvalRunResult) -> EvalVerdict | None:
    """The run's verdict with its provider-error rows left out.

    LaunchDarkly counts every errored row as not passing. A row the provider
    never answered says nothing about the model, so each criterion with a
    pass rate threshold is judged again over the answered rows, by
    LaunchDarkly's rule: the run fails when any criterion's share of passing
    rows is below its threshold. Without per-criterion counts the reported
    verdict stands.
    """
    if run.provider_errors == 0:
        return run.verdict
    judged_rows = run.summary.total_rows - run.provider_errors
    judged = [
        criterion
        for criterion in run.summary.criteria
        if criterion.pass_rate_threshold is not None
    ]
    if not judged or judged_rows <= 0:
        return run.verdict
    for criterion in judged:
        threshold = criterion.pass_rate_threshold or 0.0
        if criterion.passed_rows / judged_rows < threshold - _PASS_RATE_EPSILON:
            return "fail"
    return "pass"


def _provider_error(run: EvalRunResult) -> str | None:
    """Why the run gets no verdict, when too many rows lost their provider."""
    total = run.summary.total_rows
    if total <= 0 or run.provider_errors / total <= _MAX_PROVIDER_ERROR_SHARE:
        return None
    return (
        f"The provider was unavailable for {run.provider_errors} of {total} rows "
        f"of run {run.run_id} after retries, more than "
        f"{_MAX_PROVIDER_ERROR_SHARE:.0%}, so the run was not judged. Run it again."
    )


def _measure(
    model: PricedModel, run: EvalRunResult, tokens: tuple[int, int]
) -> ModelCostResult:
    """*model*'s result from *run*; acceptability and the changes are set later."""
    cost = tokens[0] * model.cost_per_input_token + (
        tokens[1] * model.cost_per_output_token
    )
    error = _provider_error(run)
    answered = run.summary.total_rows - run.provider_errors
    return ModelCostResult(
        model_config_key=model.key,
        is_baseline=False,
        run_id=run.run_id,
        url=run.url,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        cost_usd=cost,
        cost_per_row=cost / answered if answered > 0 else None,
        pass_rate=_pass_rate(run),
        verdict=None if error is not None else _verdict(run),
        cost_change=None,
        pass_rate_change=None,
        acceptable=False,
        error=error,
        provider_errors=run.provider_errors,
    )


def _priced_bedrock_models(
    configs: Sequence[Mapping[str, Any]],
) -> list[PricedModel]:
    priced = (priced_model_from_api(config) for config in configs)
    return [
        model for model in priced if model is not None and model.provider == BEDROCK
    ]


def _validate_explicit_models(
    models: Sequence[str],
    baseline: PricedModel,
    priced: Sequence[PricedModel],
) -> list[PricedModel]:
    """Check a caller's ``models`` before anything runs. Repeats count once."""
    approved = set(approved_bedrock_models())
    by_key = {model.key: model for model in priced}
    chosen: list[PricedModel] = []
    for key in dict.fromkeys(models):
        if key not in approved:
            raise CostOptimizationError(f"{key!r} is not an approved Bedrock model")
        if key == baseline.key:
            raise CostOptimizationError(
                f"{key!r} is the baseline model, so it is not a candidate"
            )
        model = by_key.get(key)
        if model is None:
            raise CostOptimizationError(f"{key!r} has no price in this project")
        chosen.append(model)
    if not chosen:
        raise CostOptimizationError("models must name at least one model")
    return chosen


def _explicit_candidates(
    models: Sequence[PricedModel],
    baseline: PricedModel,
    avg_input_tokens: float,
    avg_output_tokens: float,
) -> tuple[list[CostCandidate], list[ModelCostResult]]:
    """Split validated models into those cheaper than the baseline and the rest.

    How a model compares needs the baseline's token averages, so it is judged
    after the baseline run. The rest become error results and never run.
    """
    baseline_price = price_per_row(baseline, avg_input_tokens, avg_output_tokens)
    candidates: list[CostCandidate] = []
    rejected: list[ModelCostResult] = []
    for model in models:
        price = price_per_row(model, avg_input_tokens, avg_output_tokens)
        if price < baseline_price:
            candidates.append(CostCandidate(model, price))
        else:
            rejected.append(
                _failed_result(
                    model,
                    f"does not cost less than the baseline {baseline.key!r} at "
                    "this dataset's token volume, so it was not run",
                )
            )
    candidates.sort(key=lambda c: c.price_per_row, reverse=True)
    return candidates, rejected


async def run_cost_optimization(
    module: EvaluationsModule,
    *,
    ai_config: AIConfig,
    dataset: str,
    handlers: Sequence[EvalHandler],
    tools: Sequence[EvalTool] | None,
    criteria: Sequence[Criterion] | None,
    key: str | None,
    max_candidates: int,
    models: Sequence[str] | None,
    quality_tolerance: float,
    concurrency: int,
) -> CostOptimizationResult:
    """Run the baseline and cheaper Bedrock models and recommend one.

    See ``EvaluationsModule.optimize_cost`` for the contract.
    """
    evaluation_key, pool = _validate_sweep_arguments(
        module,
        ai_config=ai_config,
        dataset=dataset,
        handlers=handlers,
        tools=tools,
        criteria=criteria,
        key=key,
        max_candidates=max_candidates,
        quality_tolerance=quality_tolerance,
        concurrency=concurrency,
    )
    run_criteria = list(criteria) if criteria is not None else None
    project = module.project_key
    runner = module._runner

    # Preflight: nothing below creates a run until every check has passed.
    if not await asyncio.to_thread(runner._cost_optimization_enabled, project):
        raise CostOptimizationNotEnabledError(
            "Cost optimization is not enabled for this LaunchDarkly project"
        )
    mode = await asyncio.to_thread(runner._fetch_ai_config_mode, project, ai_config.key)
    if mode not in ("completion", "agent"):
        raise CostOptimizationError(
            f"AI Config {ai_config.key!r} is in {mode!r} mode. Cost "
            "optimization supports completion-mode and agent-mode variations only."
        )
    handler_mode: Literal["agent", "messages"] = (
        "agent" if mode == "agent" else "messages"
    )
    latest = await asyncio.to_thread(
        runner._fetch_config_variation, project, ai_config.key, ai_config.variation
    )
    model_config = await asyncio.to_thread(
        runner._fetch_linked_model_config, project, latest
    )
    if model_config is None:
        raise CostOptimizationError(
            f"Variation {ai_config.variation!r} of {ai_config.key!r} links no "
            "model config, so its model cannot be priced."
        )
    configs = await asyncio.to_thread(runner._list_model_configs, project)
    priced = _priced_bedrock_models(configs)
    baseline_key = str(latest.get("modelConfigKey"))
    baseline_model = next((m for m in priced if m.key == baseline_key), None)
    if baseline_model is None:
        raise CostOptimizationError(
            f"The variation's model config {baseline_key!r} is not a priced "
            f"{BEDROCK} model. Cost optimization compares {BEDROCK} models only."
        )
    explicit_models = (
        _validate_explicit_models(models, baseline_model, priced)
        if models is not None
        else None
    )
    dataset_ref = await asyncio.to_thread(runner._fetch_dataset, project, dataset)
    if not dataset_ref.id:
        raise CostOptimizationError(f"Dataset {dataset!r} has no id in LaunchDarkly")
    variation = AIConfigVariation.from_api(latest, model_config)
    if tools is None and variation.tool_versions:
        raise CostOptimizationError(
            f"AI Config variation {ai_config.key!r}/{ai_config.variation!r} uses "
            "tools with no implementation: "
            + ", ".join(repr(name) for name in variation.tool_versions)
            + ". Pass tools= with an EvalTool for each."
        )
    # The judges that run: those in criteria when given, else the variation's.
    judge_keys = (
        [c.key for c in run_criteria if isinstance(c, Judge)]
        if run_criteria is not None
        else variation.judge_keys
    )
    handler = select_eval_handler(pool, BEDROCK, handler_mode)
    if handler is None:
        raise CostOptimizationError(
            f"No handler provides for ({BEDROCK!r}, {handler_mode!r}). The "
            f"handlers provide for: {describe_handlers(pool)}."
        )
    # Judges run in messages mode, so an agent-mode sweep that runs judges
    # needs a messages handler too. Checked here, before any billed call.
    if judge_keys and select_eval_handler(pool, BEDROCK, "messages") is None:
        raise CostOptimizationError(
            f"No handler provides for ({BEDROCK!r}, 'messages'), which the "
            "judges "
            + ", ".join(repr(key) for key in judge_keys)
            + f" need. The handlers provide for: {describe_handlers(pool)}."
        )
    await _check_judges(module, project, judge_keys)
    with_tool = bool(tools)

    async def smoke(model: PricedModel) -> str | None:
        return await smoke_call(
            handler, model.model_id, mode=handler_mode, with_tool=with_tool
        )

    reason = await smoke(baseline_model)
    if reason is not None:
        raise _smoke_failure(baseline_model.model_id, reason)

    # Baseline: the variation as it is served today.
    try:
        baseline_run = await module.run(
            key=evaluation_key,
            dataset=dataset,
            ai_config=ai_config,
            handlers=pool,
            tools=tools,
            criteria=run_criteria,
            concurrency=concurrency,
        )
    except Exception as error:
        raise CostOptimizationError(
            f"The baseline run on {baseline_model.model_id!r} failed: {error}"
        ) from error
    baseline_pass_rate = _pass_rate(baseline_run)
    # Rows the provider answered: the others used no tokens.
    answered_rows = baseline_run.summary.total_rows - baseline_run.provider_errors
    base_in, base_out = _generation_tokens(baseline_run)
    if baseline_pass_rate is None or base_in + base_out == 0:
        raise CostOptimizationError(
            f"The baseline run {baseline_run.run_id} reported no rows or no "
            "generation tokens, so there is nothing to compare against."
        )

    baseline = _measure(baseline_model, baseline_run, (base_in, base_out))
    if baseline.error is not None:
        # Every candidate is compared with the baseline's pass rate.
        raise CostOptimizationError(baseline.error)
    baseline.is_baseline = True
    baseline.acceptable = _is_acceptable(
        baseline.verdict,
        baseline.pass_rate,
        baseline_pass_rate=baseline_pass_rate,
        quality_tolerance=quality_tolerance,
    )
    if baseline.cost_per_row is None:
        raise CostOptimizationError(
            f"The baseline run {baseline_run.run_id} could not be priced"
        )

    avg_input = base_in / answered_rows
    avg_output = base_out / answered_rows
    spare: list[CostCandidate] = []
    results: list[ModelCostResult] = []
    if explicit_models is not None:
        chosen, rejected = _explicit_candidates(
            explicit_models, baseline_model, avg_input, avg_output
        )
        results.extend(rejected)
    else:
        approved = approved_bedrock_models()
        chosen = select_cost_candidates(
            baseline_model, priced, approved, avg_input, avg_output, max_candidates
        )
        chosen_keys = {candidate.model.key for candidate in chosen}
        spare = [
            candidate
            for candidate in select_cost_candidates(
                baseline_model, priced, approved, avg_input, avg_output, len(priced)
            )
            if candidate.model.key not in chosen_keys
        ]

    stopped_early: str | None = None
    for candidate in chosen:
        picked, failures = await _smoke_with_fallback(candidate, spare, smoke)
        for failed_key, failed_reason in failures.items():
            logger.warning(
                "Bedrock model %s failed its smoke call in region %s: %s",
                failed_key,
                _aws_region(),
                failed_reason,
            )
        if picked is None:
            results.append(
                _failed_result(
                    candidate.model,
                    "smoke call failed in region "
                    f"{_aws_region()}: {failures[candidate.model.key]}",
                )
            )
            continue
        model = picked.model
        try:
            run = await module.run(
                key=evaluation_key,
                dataset=dataset,
                ai_config=ai_config,
                generation={"provider": BEDROCK, "model": model.model_id},
                handlers=pool,
                tools=tools,
                criteria=run_criteria,
                concurrency=concurrency,
            )
        except Exception as error:
            results.append(_failed_result(model, f"{type(error).__name__}: {error}"))
            if _is_daily_limit_error(error):
                stopped_early = DAILY_TOKEN_LIMIT
                break
            continue
        tokens = _generation_tokens(run)
        if sum(tokens) == 0:
            # Zero tokens would price at zero and win the recommendation.
            results.append(
                _failed_result(
                    model,
                    f"Run {run.run_id} reported no generation tokens, so it "
                    "cannot be priced.",
                )
            )
            continue
        result = _measure(model, run, tokens)
        result.cost_change = _cost_change(result, baseline)
        if result.pass_rate is not None:
            result.pass_rate_change = result.pass_rate - baseline_pass_rate
        result.acceptable = _is_acceptable(
            result.verdict,
            result.pass_rate,
            baseline_pass_rate=baseline_pass_rate,
            quality_tolerance=quality_tolerance,
            error=result.error,
        )
        results.append(result)

    evaluation = await asyncio.to_thread(
        runner._get_offline_evaluation, project, evaluation_key
    )
    evaluation_id = str(evaluation["id"]) if evaluation else None
    return CostOptimizationResult(
        evaluation_key=evaluation_key,
        dataset=dataset,
        quality_tolerance=quality_tolerance,
        baseline=baseline,
        candidates=results,
        recommended=_recommend(baseline, results),
        stopped_early=stopped_early,
        url=(
            _cost_tab_url(
                module.ui_base_uri,
                project,
                evaluation_id=evaluation_id,
                dataset_id=dataset_ref.id,
                baseline_run_id=baseline_run.run_id,
            )
            if evaluation_id
            else None
        ),
    )
