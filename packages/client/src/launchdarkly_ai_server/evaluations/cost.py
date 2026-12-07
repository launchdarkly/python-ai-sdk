"""Pure, network-free logic for AI Config cost optimization."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

from launchdarkly_ai_server.evaluations.api import EvaluationsError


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
    for field in ("costPerInputToken", "costPerOutputToken"):
        value = data.get(field)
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
