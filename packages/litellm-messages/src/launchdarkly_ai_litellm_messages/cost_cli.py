"""``ld-ai cost-optimize``: find a cheaper Bedrock model for an AI Config variation."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import sys
import webbrowser
from collections.abc import Mapping, Sequence
from typing import NoReturn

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


class _QuietParser(argparse.ArgumentParser):
    """Never echoes argv values: a mistyped ``--api-key sekret`` must not reach stderr."""

    def error(self, message: str) -> NoReturn:
        if message.startswith("unrecognized arguments"):
            text = (
                "Unrecognized option. Bedrock keys are read from the environment "
                "(AWS_BEARER_TOKEN_BEDROCK) or an AWS profile, never from the "
                "command line."
            )
        else:
            text = "Invalid arguments. Run ld-ai cost-optimize --help for usage."
        print(text, file=sys.stderr)
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = _QuietParser(prog="ld-ai", allow_abbrev=False)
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
        "--no-browser", action="store_true", help="do not open the cost comparison page"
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


def _fail_line(exc: BaseException) -> str:
    first = (str(exc).strip().splitlines() or [""])[0][:300]
    return f"Cost optimization failed: {type(exc).__name__}: {first}"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _main(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        try:
            asyncio.run(shutdown())  # idempotent; covers an interrupt before _run
        except BaseException:
            pass
        return 130
    except Exception as exc:
        print(_fail_line(exc), file=sys.stderr)
        return 2


def _main(args: argparse.Namespace) -> int:
    if args.aws_profile:
        os.environ["AWS_PROFILE"] = args.aws_profile
    if args.region and args.region != os.environ.get("AWS_REGION"):
        os.environ["AWS_REGION"] = args.region
    if not args.region:
        args.region = os.environ.get("AWS_REGION")
    if not args.region:
        print("No AWS region: set AWS_REGION or pass --region.", file=sys.stderr)
        return 2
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
    else:
        print(f"No comparison page: {result.stopped_early or 'no runs completed'}")
    return exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
