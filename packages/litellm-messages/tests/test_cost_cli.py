from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from types import SimpleNamespace
from typing import Any

import pytest

from launchdarkly_ai_litellm_messages import cost_cli
from launchdarkly_ai_server import create_handler
from launchdarkly_ai_server.evaluations import (
    CostOptimizationNotEnabledError,
    CostOptimizationResult,
    ModelCostResult,
)
from launchdarkly_ai_server.evaluations.api import urllib_transport

live = pytest.mark.skipif(
    os.environ.get("LD_COST_IT") != "1", reason="needs the local cost stack"
)

CRED_VARS = ("AWS_BEARER_TOKEN_BEDROCK", "AWS_PROFILE", "AWS_ACCESS_KEY_ID")
URL = "https://app.example.test/projects/p/cost?x=1"


def _model(key: str, **kw: Any) -> ModelCostResult:
    base: dict[str, Any] = {
        "model_config_key": key,
        "is_baseline": False,
        "run_id": "run-1",
        "url": "https://app.example.test/run/1",
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.0001,
        "cost_per_row": 0.00003,
        "pass_rate": 1.0,
        "verdict": "pass",
        "cost_change": -0.5,
        "pass_rate_change": 0.0,
        "acceptable": True,
    }
    base.update(kw)
    return ModelCostResult(**base)


def _result(
    recommended: bool = True, candidates: bool = True
) -> CostOptimizationResult:
    baseline = _model(
        "Bedrock.base",
        is_baseline=True,
        cost_usd=0.0002,
        cost_per_row=0.00006,
        cost_change=None,
        pass_rate_change=None,
    )
    cands = [_model("Bedrock.cheap")] if candidates else []
    return CostOptimizationResult(
        evaluation_key="cfg.var.cost",
        dataset="ds",
        quality_tolerance=0.02,
        baseline=baseline,
        candidates=cands,
        recommended=cands[0] if (recommended and cands) else None,
        url=URL,
    )


# --- pure helpers ----------------------------------------------------------


def test_exit_code() -> None:
    assert cost_cli.exit_code(_result(recommended=True)) == 0
    assert cost_cli.exit_code(_result(recommended=False)) == 1
    assert cost_cli.exit_code(_result(candidates=False)) == 1


def test_format_table_columns_and_rows() -> None:
    text = cost_cli.format_table(_result())
    header = text.splitlines()[0]
    for column in (
        "Model",
        "Cost",
        "Per row",
        "vs base",
        "Pass rate",
        "Verdict",
        "Run link",
    ):
        assert column in header
    assert header.count("vs base") == 2
    assert "Bedrock.base" in text and "Bedrock.cheap" in text
    assert "-50.0%" in text
    assert "https://app.example.test/run/1" in text


def test_format_table_shows_error_and_missing_values() -> None:
    result = _result()
    result.candidates.append(
        _model(
            "Bedrock.broken",
            run_id=None,
            url=None,
            cost_usd=None,
            cost_per_row=None,
            pass_rate=None,
            verdict=None,
            cost_change=None,
            pass_rate_change=None,
            acceptable=False,
            error="AccessDenied",
        )
    )
    text = cost_cli.format_table(result)
    broken = next(line for line in text.splitlines() if "Bedrock.broken" in line)
    assert "AccessDenied" in broken


@pytest.mark.parametrize(
    ("isatty", "env", "no_browser", "expected"),
    [
        (True, {}, False, True),
        (False, {}, False, False),
        (True, {"CI": "true"}, False, False),
        (True, {}, True, False),
    ],
)
def test_should_open_browser(
    isatty: bool, env: Mapping[str, str], no_browser: bool, expected: bool
) -> None:
    assert cost_cli.should_open_browser(isatty, env, no_browser) is expected


# --- argparse --------------------------------------------------------------


@pytest.mark.parametrize("flag", ["--api-key", "--bedrock-api-key"])
def test_no_credential_flag_exists(flag: str) -> None:
    with pytest.raises(SystemExit) as exc:
        cost_cli.build_parser().parse_args(
            [
                "cost-optimize",
                "--config",
                "c",
                "--variation",
                "v",
                "--dataset",
                "d",
                flag,
                "x",
            ]
        )
    assert exc.value.code == 2


def test_parser_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    args = cost_cli.build_parser().parse_args(
        [
            "cost-optimize",
            "--config",
            "c",
            "--variation",
            "v",
            "--dataset",
            "d",
            "--models",
            "a,b",
        ]
    )
    assert args.max_candidates == 5
    assert args.tolerance == 0.02
    assert args.region == "eu-west-1"
    assert args.models == ["a", "b"]
    assert args.variation == "v"
    assert args.no_browser is False


# --- main() with a canned evaluations module -------------------------------


class FakeEvals:
    def __init__(self, result: CostOptimizationResult | BaseException) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    async def optimize_cost(self, **kwargs: Any) -> CostOptimizationResult:
        self.kwargs = kwargs
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (*CRED_VARS, "CI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    return monkeypatch


def _install(monkeypatch: pytest.MonkeyPatch, evals: FakeEvals) -> list[str]:
    opened: list[str] = []
    monkeypatch.setattr(cost_cli, "init_evaluations", lambda: evals)

    async def _noop() -> None:
        return None

    monkeypatch.setattr(cost_cli, "shutdown", _noop)
    monkeypatch.setattr(cost_cli.webbrowser, "open", lambda url: opened.append(url))
    return opened


ARGV = ["cost-optimize", "--config", "cfg", "--variation", "var", "--dataset", "ds"]


def test_last_line_is_cost_tab_url(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    evals = FakeEvals(_result())
    opened = _install(clean_env, evals)
    assert cost_cli.main([*ARGV, "--models", "Bedrock.cheap"]) == 0
    out = capsys.readouterr().out
    assert out.rstrip("\n").splitlines()[-1] == URL
    assert "Recommended: Bedrock.cheap" in out
    assert evals.kwargs["models"] == ["Bedrock.cheap"]
    assert evals.kwargs["ai_config"].key == "cfg"
    assert evals.kwargs["ai_config"].variation == "var"
    assert evals.kwargs["quality_tolerance"] == 0.02
    assert opened == []  # stdout is not a TTY under capture


def test_no_recommendation_exits_1(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(clean_env, FakeEvals(_result(recommended=False)))
    assert cost_cli.main(ARGV) == 1
    out = capsys.readouterr().out
    assert "No cheaper model passed." in out
    assert out.rstrip("\n").splitlines()[-1] == URL


def test_preflight_error_exits_2_with_one_line(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(
        clean_env, FakeEvals(CostOptimizationNotEnabledError("not enabled\nsecond"))
    )
    assert cost_cli.main(ARGV) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == "not enabled second"


def test_browser_opens_only_on_tty(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    opened = _install(clean_env, FakeEvals(_result()))
    clean_env.setattr(cost_cli, "_stdout_isatty", lambda: True)
    assert cost_cli.main(ARGV) == 0
    assert opened == [URL]
    opened.clear()
    assert cost_cli.main([*ARGV, "--no-browser"]) == 0
    assert opened == []


def test_failed_browser_open_is_ignored(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(clean_env, FakeEvals(_result()))

    def boom(url: str) -> None:
        raise RuntimeError("no browser")

    clean_env.setattr(cost_cli.webbrowser, "open", boom)
    clean_env.setattr(cost_cli, "_stdout_isatty", lambda: True)
    assert cost_cli.main(ARGV) == 0


def test_no_credential_without_tty_exits_2(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(clean_env, FakeEvals(_result()))
    clean_env.setattr(cost_cli, "_stdin_isatty", lambda: False)
    assert cost_cli.main(ARGV) == 2
    assert capsys.readouterr().err.strip() == (
        "No Bedrock credential found: set AWS_BEARER_TOKEN_BEDROCK, "
        "or AWS_PROFILE and AWS_REGION."
    )


def test_credential_prompt_sets_only_process_env(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str | None] = []
    evals = FakeEvals(_result())
    _install(clean_env, evals)
    clean_env.setattr(cost_cli, "_stdin_isatty", lambda: True)
    clean_env.setattr(cost_cli.getpass, "getpass", lambda prompt="": "typed-secret-9")

    async def check(**kwargs: Any) -> CostOptimizationResult:
        seen.append(os.environ.get("AWS_BEARER_TOKEN_BEDROCK"))
        return _result()

    evals.optimize_cost = check  # type: ignore[method-assign]
    try:
        assert cost_cli.main(ARGV) == 0
        assert seen == ["typed-secret-9"]
    finally:
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
    captured = capsys.readouterr()
    assert "typed-secret-9" not in captured.out + captured.err


def test_aws_profile_flag_counts_as_credential(clean_env: pytest.MonkeyPatch) -> None:
    _install(clean_env, FakeEvals(_result()))
    clean_env.setattr(cost_cli, "_stdin_isatty", lambda: False)
    try:
        assert cost_cli.main([*ARGV, "--aws-profile", "dev"]) == 0
        assert os.environ["AWS_PROFILE"] == "dev"
    finally:
        os.environ.pop("AWS_PROFILE", None)


def test_credential_value_never_printed(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "sekret-123")
    clean_env.setenv("LD_API_TOKEN", "api-sekret-456")
    for fake in (
        FakeEvals(_result()),
        FakeEvals(CostOptimizationNotEnabledError("off")),
    ):
        _install(clean_env, fake)
        cost_cli.main(ARGV)
    captured = capsys.readouterr()
    for secret in ("sekret-123", "api-sekret-456"):
        assert secret not in captured.out + captured.err


def test_missing_ld_credentials_exit_2(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    for name in ("LD_PROJECT_KEY", "LD_API_TOKEN", "LD_SDK_KEY"):
        clean_env.delenv(name, raising=False)

    async def _noop() -> None:
        return None

    clean_env.setattr(cost_cli, "shutdown", _noop)
    assert cost_cli.main(ARGV) == 2
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and "LD_PROJECT_KEY" in err


# --- end to end against the local stack ------------------------------------

HAIKU_KEY = "Bedrock.anthropic.claude-haiku-4-5-20251001-v1:0"
LITE_KEY = "Bedrock.amazon.nova-lite-v1:0"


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


def _stand_in_handler(prefix: str | None) -> Any:
    async def call(
        config: Mapping[str, Any],
        user_input: Any = None,
        tool_handlers: Any = None,
        variables: Mapping[str, Any] | None = None,
        history: Any = None,
    ) -> dict[str, Any]:
        if variables and "formatting_instructions" in variables:
            return {
                "output": json.dumps({"score": 1, "reasoning": "ok"}),
                "usage": {"input_tokens": 5, "output_tokens": 1},
            }
        if user_input is None:
            return {"output": "ok", "usage": {"input_tokens": 3, "output_tokens": 1}}
        tokens = (20, 10) if "haiku" in str(config["model"]["name"]) else (10, 3)
        return {
            "output": "good answer",
            "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]},
        }

    return create_handler(("Bedrock", "messages"), call)


@pytest.fixture
def local_stack() -> Iterator[SimpleNamespace]:
    if os.environ.get("LD_COST_IT") != "1":
        pytest.skip("needs the local cost stack")
    project = os.environ["LD_PROJECT_KEY"]
    suffix = secrets.token_hex(3)
    judge, config, dataset = (
        f"cli-judge-{suffix}",
        f"cli-cfg-{suffix}",
        f"cli-ds-{suffix}",
    )
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-configs",
        {
            "key": judge,
            "name": judge,
            "mode": "judge",
            "isInverted": False,
            "evaluationMetricKey": f"$ld:ai:judge:{judge}",
            "defaultVariation": {
                "key": "v1",
                "name": "v1",
                "modelConfigKey": HAIKU_KEY,
                "messages": [{"role": "system", "content": "Judge the answer."}],
            },
        },
    )
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-configs",
        {"key": config, "name": config, "mode": "completion"},
    )
    _rest(
        "POST",
        f"/api/v2/projects/{project}/ai-configs/{config}/variations",
        {
            "key": "base",
            "name": "base",
            "modelConfigKey": HAIKU_KEY,
            "messages": [{"role": "system", "content": "Answer briefly."}],
            "judgeConfiguration": {
                "judges": [{"judgeConfigKey": judge, "samplingRate": 1}]
            },
        },
    )
    created = _rest(
        "POST",
        f"/internal/projects/{project}/datasets",
        {"name": dataset, "key": dataset, "format": "jsonl", "filename": "rows.jsonl"},
    )
    rows = [{"input": "What is 2+2?", "expected_output": "4"}]
    upload = created["upload"]
    response = urllib_transport(
        upload["uploadMethod"],
        upload["uploadUrl"],
        dict(upload["uploadHeaders"]),
        "\n".join(json.dumps(r) for r in rows).encode(),
        30.0,
    )
    assert response.status < 300
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            ds = _rest("GET", f"/api/v2/projects/{project}/datasets/{dataset}")
        except AssertionError:
            ds = {}
        if ds.get("status") == "ready" and ds.get("rowCount") == len(rows):
            break
        time.sleep(1)
    else:
        raise AssertionError("dataset never became ready")
    yield SimpleNamespace(config=config, dataset=dataset)


@live
def test_main_end_to_end(
    local_stack: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "not-used-by-stand-in")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(cost_cli, "_handler_factory", _stand_in_handler)
    code = cost_cli.main(
        [
            "cost-optimize",
            "--config",
            local_stack.config,
            "--variation",
            "base",
            "--dataset",
            local_stack.dataset,
            "--models",
            LITE_KEY,
            "--no-browser",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert LITE_KEY in out and HAIKU_KEY in out
    assert out.rstrip("\n").splitlines()[-1].startswith("http")


_ = (asyncio, sys, Callable)


# --- hardening --------------------------------------------------------------


def test_unknown_flag_never_echoes_value(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(clean_env, FakeEvals(_result()))
    argv = [*ARGV, "--api-key", "sekret-123"]
    with pytest.raises(SystemExit) as exc:
        cost_cli.main(argv)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "sekret-123" not in captured.out + captured.err
    assert "never from the command line" in captured.err


def test_other_parse_errors_are_generic(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cost_cli.main([*ARGV, "--max-candidates", "sekret-456"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "sekret-456" not in captured.out + captured.err


def test_unexpected_exception_exits_2(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(clean_env, FakeEvals(RuntimeError("boom\nsecond line " + "x" * 400)))
    assert cost_cli.main(ARGV) == 2
    err = capsys.readouterr().err.strip()
    assert err == "Cost optimization failed: RuntimeError: boom"


def test_exception_message_is_truncated(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(clean_env, FakeEvals(RuntimeError("y" * 1000)))
    assert cost_cli.main(ARGV) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and len(err) < 400


def test_keyboard_interrupt_in_run_exits_130_and_shuts_down(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(clean_env, FakeEvals(KeyboardInterrupt()))
    calls: list[int] = []

    async def counting() -> None:
        calls.append(1)

    clean_env.setattr(cost_cli, "shutdown", counting)
    assert cost_cli.main(ARGV) == 130
    assert capsys.readouterr().err.strip() == "Interrupted."
    assert calls


def test_keyboard_interrupt_in_getpass_exits_130(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(clean_env, FakeEvals(_result()))
    clean_env.setattr(cost_cli, "_stdin_isatty", lambda: True)

    def interrupt(prompt: str = "") -> str:
        raise KeyboardInterrupt

    clean_env.setattr(cost_cli.getpass, "getpass", interrupt)
    assert cost_cli.main(ARGV) == 130
    assert capsys.readouterr().err.strip() == "Interrupted."


def test_url_none_prints_no_comparison_page(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    result = _result(recommended=False)
    result.url = None
    result.stopped_early = "daily_token_limit"
    opened = _install(clean_env, FakeEvals(result))
    clean_env.setattr(cost_cli, "_stdout_isatty", lambda: True)
    assert cost_cli.main(ARGV) == 1
    last = capsys.readouterr().out.rstrip("\n").splitlines()[-1]
    assert last == "No comparison page: daily_token_limit"
    assert opened == []


def test_url_none_without_reason(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    result = _result(recommended=False)
    result.url = None
    _install(clean_env, FakeEvals(result))
    cost_cli.main(ARGV)
    last = capsys.readouterr().out.rstrip("\n").splitlines()[-1]
    assert last == "No comparison page: no runs completed"


def test_region_not_overwritten_when_matching(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    clean_env.setenv("AWS_REGION", "us-east-1")
    _install(clean_env, FakeEvals(_result()))
    clean_env.setattr(cost_cli.os, "environ", _RecordingEnviron(os.environ))
    assert cost_cli.main([*ARGV, "--region", "us-east-1"]) == 0
    assert "AWS_REGION" not in cost_cli.os.environ.writes  # type: ignore[attr-defined]


class _RecordingEnviron(dict):  # type: ignore[type-arg]
    def __init__(self, source: Mapping[str, str]) -> None:
        super().__init__(source)
        self.writes: list[str] = []

    def __setitem__(self, key: str, value: str) -> None:
        self.writes.append(key)
        super().__setitem__(key, value)


def test_region_flag_overrides_when_different(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    _install(clean_env, FakeEvals(_result()))
    assert cost_cli.main([*ARGV, "--region", "eu-west-1"]) == 0
    assert os.environ["AWS_REGION"] == "eu-west-1"


def test_no_region_exits_2(
    clean_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_env.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    clean_env.delenv("AWS_REGION", raising=False)
    evals = FakeEvals(_result())
    _install(clean_env, evals)
    assert cost_cli.main(ARGV) == 2
    assert capsys.readouterr().err.strip() == (
        "No AWS region: set AWS_REGION or pass --region."
    )
    assert evals.kwargs == {}
