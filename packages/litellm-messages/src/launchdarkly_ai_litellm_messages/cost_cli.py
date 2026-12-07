"""``ld-ai cost-optimize``: find a cheaper Bedrock model for an AI Config variation."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import sys
import webbrowser
from collections.abc import Mapping, Sequence

from launchdarkly_ai_server import shutdown
from launchdarkly_ai_server.evaluations import (
    AIConfig,
    CostOptimizationResult,
    EvaluationsError,
    ModelCostResult,
    init_evaluations,
)
from launchdarkly_ai_server.evaluations.cost import inference_profile_prefix

from .cost_optimize import create_bedrock_cost_handler

# Tests replace this to inject a deterministic stand-in for LiteLLM.
_handler_factory = create_bedrock_cost_handler

_NO_CREDENTIAL = (
    "No Bedrock credential found: set AWS_BEARER_TOKEN_BEDROCK, "
    "or AWS_PROFILE and AWS_REGION."
)
_CREDENTIAL_VARS = ("AWS_BEARER_TOKEN_BEDROCK", "AWS_PROFILE", "AWS_ACCESS_KEY_ID")
_HEADER = (
    "Model",
    "Cost",
    "Per row",
    "vs base",
    "Pass rate",
    "vs base",
    "Verdict",
    "Run link",
)


def _stdin_isatty() -> bool:
    return sys.stdin.isatty()


def _stdout_isatty() -> bool:
    return sys.stdout.isatty()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ld-ai")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser(
        "cost-optimize",
        help="Run an AI Config variation on cheaper Bedrock models and recommend one.",
    )
    cmd.add_argument("--config", required=True, help="AI Config key")
    cmd.add_argument("--variation", required=True, help="variation key")
    cmd.add_argument("--dataset", required=True, help="hosted dataset key")
    cmd.add_argument(
        "--models",
        type=lambda value: [m.strip() for m in value.split(",") if m.strip()],
        help="comma-separated model config keys to try instead of choosing automatically",
    )
    cmd.add_argument("--max-candidates", type=int, default=5)
    cmd.add_argument(
        "--tolerance", type=float, default=0.02, help="allowed pass-rate drop"
    )
    cmd.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION"),
        help="AWS region (default: AWS_REGION)",
    )
    cmd.add_argument(
        "--aws-profile", help="AWS profile; sets AWS_PROFILE for this process"
    )
    cmd.add_argument(
        "--no-browser", action="store_true", help="do not open the Cost tab"
    )
    return parser


def exit_code(result: CostOptimizationResult) -> int:
    return 0 if result.recommended is not None else 1


def should_open_browser(isatty: bool, env: Mapping[str, str], no_browser: bool) -> bool:
    return isatty and not env.get("CI") and not no_browser


def _money(value: float | None) -> str:
    return "-" if value is None else f"${value:.6f}"


def _percent(value: float | None, signed: bool = True) -> str:
    if value is None:
        return "-"
    return f"{value * 100:+.1f}%" if signed else f"{value * 100:.1f}%"


def _row(model: ModelCostResult) -> tuple[str, ...]:
    name = model.model_config_key + (" (baseline)" if model.is_baseline else "")
    verdict: str = model.verdict or "-"
    if model.error:
        verdict = f"error: {' '.join(model.error.split())}"
    return (
        name,
        _money(model.cost_usd),
        _money(model.cost_per_row),
        _percent(model.cost_change),
        _percent(model.pass_rate, signed=False),
        _percent(model.pass_rate_change),
        verdict,
        model.url or "-",
    )


def format_table(result: CostOptimizationResult) -> str:
    rows = [_HEADER, *(_row(m) for m in (result.baseline, *result.candidates))]
    widths = [max(len(row[i]) for row in rows) for i in range(len(_HEADER))]
    lines = [
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]
    return "\n".join(lines)


def _one_line(message: object) -> str:
    return " ".join(str(message).split())


def _ensure_credential() -> str | None:
    """Returns an error message, or ``None`` when a Bedrock credential is available."""
    if any(os.environ.get(name) for name in _CREDENTIAL_VARS):
        return None
    if not _stdin_isatty():
        return _NO_CREDENTIAL
    key = getpass.getpass("Bedrock API key: ").strip()
    if not key:
        return _NO_CREDENTIAL
    os.environ["AWS_BEARER_TOKEN_BEDROCK"] = key
    return None


async def _run(args: argparse.Namespace) -> CostOptimizationResult:
    try:
        evals = init_evaluations()
        handler = _handler_factory(inference_profile_prefix(args.region))
        return await evals.optimize_cost(
            ai_config=AIConfig(key=args.config, variation=args.variation),
            dataset=args.dataset,
            handlers=[handler],
            max_candidates=args.max_candidates,
            models=args.models,
            quality_tolerance=args.tolerance,
        )
    finally:
        await shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.aws_profile:
        os.environ["AWS_PROFILE"] = args.aws_profile
    if args.region:
        os.environ["AWS_REGION"] = args.region
    error = _ensure_credential()
    if error:
        print(error, file=sys.stderr)
        return 2
    try:
        result = asyncio.run(_run(args))
    except EvaluationsError as exc:
        print(_one_line(exc), file=sys.stderr)
        return 2

    print(format_table(result))
    if result.stopped_early:
        print(f"Stopped early: {result.stopped_early}")
    if result.recommended is not None:
        print(f"Recommended: {result.recommended.model_config_key}")
    else:
        print("No cheaper model passed.")
    if result.url:
        print(result.url)
        if should_open_browser(_stdout_isatty(), os.environ, args.no_browser):
            try:
                webbrowser.open(result.url)
            except Exception:
                pass
    return exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
