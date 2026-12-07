from __future__ import annotations

import re

import pytest

from launchdarkly_ai_server.evaluations.api import EvaluationsError
from launchdarkly_ai_server.evaluations.cost import (
    CostCandidate,
    PricedModel,
    approved_bedrock_models,
    evaluation_key_for,
    inference_profile_prefix,
    price_per_row,
    select_cost_candidates,
)

# (key, input $/1M, output $/1M), in approved-list order.
_TABLE: list[tuple[str, float, float]] = [
    ("Bedrock.anthropic.claude-fable-5-1", 10.00, 50.00),
    ("Bedrock.anthropic.claude-opus-5-5", 4.00, 20.00),
    ("Bedrock.anthropic.claude-sonnet-4-6", 3.00, 15.00),
    ("Bedrock.mistral.mistral-large-2407-v1:0", 4.00, 12.00),
    ("Bedrock.cohere.command-r-plus-v1:0", 3.00, 15.00),
    ("Bedrock.anthropic.claude-sonnet-5", 2.00, 10.00),
    ("Bedrock.ai21.jamba-1-5-large-v1:0", 2.00, 8.00),
    ("Bedrock.amazon.nova-2-pro-v1:0", 1.25, 10.00),
    ("Bedrock.meta.llama3-1-405b-instruct-v1:0", 2.40, 2.40),
    ("Bedrock.anthropic.claude-haiku-4-5-20251001-v1:0", 1.00, 5.00),
    ("Bedrock.amazon.nova-pro-v1:0", 0.80, 3.20),
    ("Bedrock.amazon.nova-2-lite-v1:0", 0.30, 2.50),
    ("Bedrock.cohere.command-r-v1:0", 0.50, 1.50),
    ("Bedrock.meta.llama3-3-70b-instruct-v1:0", 0.72, 0.72),
    ("Bedrock.ai21.jamba-1-5-mini-v1:0", 0.20, 0.40),
    ("Bedrock.meta.llama3-1-8b-instruct-v1:0", 0.22, 0.22),
    ("Bedrock.meta.llama3-2-11b-instruct-v1:0", 0.16, 0.16),
    ("Bedrock.meta.llama3-2-3b-instruct-v1:0", 0.15, 0.15),
    ("Bedrock.amazon.nova-lite-v1:0", 0.06, 0.24),
    ("Bedrock.meta.llama3-2-1b-instruct-v1:0", 0.10, 0.10),
    ("Bedrock.amazon.nova-micro-v1:0", 0.035, 0.14),
]


def _model(key: str, in_per_m: float, out_per_m: float) -> PricedModel:
    return PricedModel(
        key=key,
        model_id=key.removeprefix("Bedrock."),
        provider="bedrock",
        cost_per_input_token=in_per_m / 1_000_000,
        cost_per_output_token=out_per_m / 1_000_000,
    )


_MODELS = {key: _model(key, i, o) for key, i, o in _TABLE}
_PRICED = list(_MODELS.values())
_APPROVED = approved_bedrock_models()


def _keys(candidates: list[CostCandidate]) -> list[str]:
    return [c.model.key for c in candidates]


def test_approved_list_matches_spec_order() -> None:
    assert _APPROVED == [key for key, _, _ in _TABLE]
    assert len(_APPROVED) == 21
    assert not any("pixtral" in key.lower() for key in _APPROVED)


def test_price_per_row() -> None:
    model = _model("Bedrock.x", 3.0, 15.0)
    assert price_per_row(model, 3000, 1000) == pytest.approx(0.024)


def test_spec_example_picks_five_log_spaced_models() -> None:
    baseline = _MODELS["Bedrock.anthropic.claude-sonnet-4-6"]
    result = select_cost_candidates(baseline, _PRICED, _APPROVED, 3, 1)
    assert _keys(result) == [
        "Bedrock.meta.llama3-1-405b-instruct-v1:0",
        "Bedrock.amazon.nova-2-lite-v1:0",
        "Bedrock.ai21.jamba-1-5-mini-v1:0",
        "Bedrock.meta.llama3-2-3b-instruct-v1:0",
        "Bedrock.amazon.nova-micro-v1:0",
    ]
    assert result[0].price_per_row == pytest.approx(
        price_per_row(_MODELS["Bedrock.meta.llama3-1-405b-instruct-v1:0"], 3, 1)
    )


def test_takes_all_when_five_or_fewer_are_cheaper() -> None:
    # Llama 3.2 3B: only Nova Lite, Llama 3.2 1B and Nova Micro are cheaper.
    baseline = _MODELS["Bedrock.meta.llama3-2-3b-instruct-v1:0"]
    result = select_cost_candidates(baseline, _PRICED, _APPROVED, 3, 1)
    assert _keys(result) == [
        "Bedrock.amazon.nova-lite-v1:0",
        "Bedrock.meta.llama3-2-1b-instruct-v1:0",
        "Bedrock.amazon.nova-micro-v1:0",
    ]


def test_nothing_cheaper_returns_empty() -> None:
    baseline = _MODELS["Bedrock.amazon.nova-micro-v1:0"]
    assert select_cost_candidates(baseline, _PRICED, _APPROVED, 3, 1) == []


def test_excludes_unapproved_and_unpriced_models() -> None:
    baseline = _MODELS["Bedrock.anthropic.claude-sonnet-4-6"]
    unapproved = _model("Bedrock.other.cheap-unapproved", 0.01, 0.01)
    priced = [*_PRICED, unapproved]
    approved = [*_APPROVED, "Bedrock.other.never-priced"]
    result = select_cost_candidates(baseline, priced, approved, 3, 1)
    assert "Bedrock.other.cheap-unapproved" not in _keys(result)
    assert "Bedrock.other.never-priced" not in _keys(result)
    assert len(result) == 5


def test_baseline_not_on_list_still_gets_candidates() -> None:
    baseline = _model("OpenAI.gpt-expensive", 30.0, 60.0)
    result = select_cost_candidates(baseline, [*_PRICED, baseline], _APPROVED, 3, 1)
    assert len(result) == 5
    assert "OpenAI.gpt-expensive" not in _keys(result)
    assert result[0].price_per_row > result[-1].price_per_row


def test_tie_goes_to_cheaper_model() -> None:
    # limit=2, baseline 4, cheapest 0.25: targets are exactly 1.0 and 0.25.
    # 2.0 and 0.5 are at exactly equal log distance from 1.0, so only the
    # price tie-break decides.
    base = _model("T.base", 4.0, 0.0)
    two = _model("T.two", 2.0, 0.0)
    half = _model("T.half", 0.5, 0.0)
    cheapest = _model("T.cheapest", 0.25, 0.0)
    pool = [base, two, half, cheapest]
    result = select_cost_candidates(base, pool, [m.key for m in pool], 1, 0, limit=2)
    assert _keys(result) == ["T.half", "T.cheapest"]


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("us-east-1", "us"),
        ("us-gov-west-1", "us-gov"),
        ("eu-west-1", "eu"),
        ("ap-southeast-2", "apac"),
        ("ca-central-1", "ca"),
        ("sa-east-1", None),
        (None, None),
    ],
)
def test_inference_profile_prefix(region: str | None, expected: str | None) -> None:
    assert inference_profile_prefix(region) == expected


def test_evaluation_key_for_sanitizes() -> None:
    key = evaluation_key_for("Support Bot", "v2/beta")
    assert key == "support-bot.v2-beta.cost"
    assert re.match(r"^[a-z0-9][a-z0-9._-]*$", key)


def test_evaluation_key_for_caps_length() -> None:
    key = evaluation_key_for("c" * 200, "v" * 200)
    assert len(key) <= 128
    assert key.endswith(".cost")
    assert re.match(r"^[a-z0-9][a-z0-9._-]*$", key)


def test_evaluation_key_for_cap_strips_trailing_separators() -> None:
    key = evaluation_key_for("c" * 126, "v")
    assert key == "c" * 123 + ".cost"


@pytest.mark.parametrize(
    ("config_key", "variation_key", "bad"),
    [
        ("", "v1", "config_key"),
        ("!!!", "v1", "config_key"),
        ("c", "//", "variation_key"),
    ],
)
def test_evaluation_key_for_rejects_empty_after_sanitizing(
    config_key: str, variation_key: str, bad: str
) -> None:
    with pytest.raises(EvaluationsError, match=bad):
        evaluation_key_for(config_key, variation_key)
