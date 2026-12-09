"""Run one offline evaluation per model-selector candidate.

A sweep takes a short-list of ``(provider, model)`` pairs and calls
:meth:`EvaluationsModule.run` once per candidate with a
:func:`make_run_key` evaluation key. Failures are isolated so one model
aborting does not cancel the others, and candidate concurrency is bounded.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Required, TypedDict

from .api import EvaluationsError
from .criteria import Criterion
from .run_key import make_run_key
from .runner import EvalHandler
from .tools import EvalTool
from .types import (
    AIConfig,
    EvalRunResult,
    InlineDatasetRow,
)

if TYPE_CHECKING:
    from .module import EvaluationsModule

logger = logging.getLogger(__name__)


class SweepCandidate(TypedDict, total=False):
    """One model to evaluate in a selector sweep.

    ``provider`` is the AI Config provider name (for example ``"OpenAI"``).
    ``model`` is the Library model id passed as ``generation.model``.
    """

    provider: Required[str]
    model: Required[str]


@dataclass(frozen=True)
class SweepCandidateResult:
    """Outcome of one candidate in a :func:`run_sweep` call.

    ``result`` is set when ``evals.run`` returned; ``error`` is set when it
    raised. Exactly one of the two is set.
    """

    provider: str
    model: str
    key: str
    result: EvalRunResult | None = None
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        """True when this candidate completed without raising."""
        return self.error is None and self.result is not None


def _validate_candidates(candidates: Sequence[SweepCandidate]) -> list[SweepCandidate]:
    if not isinstance(candidates, Sequence) or isinstance(candidates, str | bytes):
        raise EvaluationsError("candidates must be a sequence of provider/model maps")
    if not candidates:
        raise EvaluationsError("candidates must not be empty")
    normalized: list[SweepCandidate] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise EvaluationsError(
                f"candidates[{index}] must be a mapping with provider and model"
            )
        provider = candidate.get("provider")
        model = candidate.get("model")
        if not isinstance(provider, str) or not provider.strip():
            raise EvaluationsError(
                f"candidates[{index}].provider must be a non-empty string"
            )
        if not isinstance(model, str) or not model.strip():
            raise EvaluationsError(
                f"candidates[{index}].model must be a non-empty string"
            )
        normalized.append({"provider": provider, "model": model})
    return normalized


def _validate_sweep_id(sweep_id: str) -> None:
    if not isinstance(sweep_id, str) or not sweep_id.strip():
        raise EvaluationsError("sweep_id must be a non-empty string")
    # Reject ids that are non-blank but slugify to empty (for example ``"!!!"``),
    # so callers see EvaluationsError before any candidate work starts.
    try:
        make_run_key(sweep_id, "provider", "model")
    except ValueError as error:
        raise EvaluationsError(
            f"sweep_id must produce a non-empty run key segment, got {sweep_id!r}"
        ) from error


def _assert_unique_run_keys(
    sweep_id: str, candidates: Sequence[SweepCandidate]
) -> None:
    """Fail before any run when two candidates share a ``make_run_key`` value.

    Case, spacing, and ``:`` / ``/`` folding can merge distinct provider/model
    strings onto one key; concurrent ``_ensure_evaluation`` calls would then
    race. Candidates that cannot slugify are skipped here and fail later as
    isolated per-candidate errors.
    """
    first_index_for_key: dict[str, int] = {}
    for index, candidate in enumerate(candidates):
        try:
            key = make_run_key(sweep_id, candidate["provider"], candidate["model"])
        except ValueError:
            continue
        prior = first_index_for_key.get(key)
        if prior is not None:
            other = candidates[prior]
            raise EvaluationsError(
                "candidates produce the same run key "
                f"{key!r}: candidates[{prior}] "
                f"({other['provider']!r}/{other['model']!r}) and "
                f"candidates[{index}] "
                f"({candidate['provider']!r}/{candidate['model']!r})"
            )
        first_index_for_key[key] = index


def _run_key_error(provider: str, model: str, error: ValueError) -> EvaluationsError:
    return EvaluationsError(
        f"cannot build run key for provider={provider!r} model={model!r}: {error}"
    )


async def run_sweep(
    evals: EvaluationsModule,
    *,
    sweep_id: str,
    candidates: Sequence[SweepCandidate],
    dataset: str | Sequence[InlineDatasetRow],
    ai_config: AIConfig,
    handler: EvalHandler | None = None,
    handlers: Sequence[EvalHandler] | None = None,
    tools: Sequence[EvalTool] | None = None,
    criteria: list[Criterion] | None = None,
    concurrency: int = 10,
    max_concurrency: int = 3,
    poll_interval_seconds: float | None = None,
    poll_timeout_seconds: float | None = None,
) -> list[SweepCandidateResult]:
    """Run ``evals.run`` once per candidate model in a selector sweep.

    Each candidate gets evaluation key ``make_run_key(sweep_id, provider,
    model)`` and ``generation={"provider", "model"}`` over ``ai_config``.
    At most ``max_concurrency`` candidates run at once (default 3). An
    exception from one candidate is captured on that candidate's result and
    does not cancel the others. Results are returned in candidate order.

    Before any run starts, keys are checked for uniqueness after slugify
    (case, spacing, ``:`` / ``/``). Colliding candidates raise
    :class:`EvaluationsError`. A provider or model that slugifies to empty
    becomes that candidate's error rather than aborting the sweep.
    """
    _validate_sweep_id(sweep_id)
    if max_concurrency < 1:
        raise EvaluationsError("max_concurrency must be at least 1")
    run_candidates = _validate_candidates(candidates)
    _assert_unique_run_keys(sweep_id, run_candidates)
    # Validate handlers once up front so a bad pool fails before any run starts.
    evals._validate_handlers(handler, handlers)

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _run_one(candidate: SweepCandidate) -> SweepCandidateResult:
        provider = candidate["provider"]
        model = candidate["model"]
        key = ""
        try:
            key = make_run_key(sweep_id, provider, model)
        except ValueError as error:
            wrapped = _run_key_error(provider, model, error)
            logger.warning(
                "model-selector sweep %s candidate %s/%s failed: %s",
                sweep_id,
                provider,
                model,
                wrapped,
            )
            return SweepCandidateResult(
                provider=provider,
                model=model,
                key=key,
                error=wrapped,
            )
        async with semaphore:
            try:
                result = await evals.run(
                    key=key,
                    dataset=dataset,
                    handler=handler,
                    handlers=handlers,
                    ai_config=ai_config,
                    generation={"provider": provider, "model": model},
                    tools=tools,
                    criteria=criteria,
                    concurrency=concurrency,
                    poll_interval_seconds=poll_interval_seconds,
                    poll_timeout_seconds=poll_timeout_seconds,
                )
            except Exception as error:
                logger.warning(
                    "model-selector sweep %s candidate %s/%s failed: %s",
                    sweep_id,
                    provider,
                    model,
                    error,
                )
                return SweepCandidateResult(
                    provider=provider,
                    model=model,
                    key=key,
                    error=error,
                )
            return SweepCandidateResult(
                provider=provider,
                model=model,
                key=key,
                result=result,
            )

    return list(await asyncio.gather(*(_run_one(item) for item in run_candidates)))
