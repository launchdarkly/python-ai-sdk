"""Tests for the model-selector sweep helper."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from launchdarkly_ai_server import (
    AIConfig,
    EvaluationsError,
    SweepCandidateResult,
    init_evaluations,
    make_run_key,
    run_sweep,
)
from launchdarkly_ai_server.evaluations.api import HttpResponse


@pytest.fixture(autouse=True)
def stub_sdk_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setenv("LD_SDK_KEY", "sdk-key")
    client = MagicMock()
    client.flush = AsyncMock()
    monkeypatch.setattr(
        "launchdarkly_ai_server.evaluations.module.get_client",
        MagicMock(side_effect=RuntimeError("client not initialized")),
    )
    monkeypatch.setattr(
        "launchdarkly_ai_server.evaluations.module.init_client",
        AsyncMock(return_value=client),
    )
    return client


def response(status: int, body: dict[str, Any] | None = None) -> HttpResponse:
    return HttpResponse(
        status=status, body=json.dumps(body) if body is not None else ""
    )


AGENT_AI_CONFIG = {"key": "support-agent", "mode": "agent"}

VARIATION_PAGE = {
    "items": [
        {
            "_id": "variation-id",
            "key": "baseline",
            "name": "Baseline",
            "version": 2,
            "createdAt": 2,
            "model": {
                "modelName": "OpenAI.gpt-4o",
                "parameters": {"temperature": 0.7},
            },
            "modelConfigKey": "OpenAI.gpt-4o",
            "modelConfigVersion": 3,
            "instructions": "You are a support agent.",
        }
    ],
    "totalCount": 1,
}

MODEL_CONFIG = {
    "key": "OpenAI.gpt-4o",
    "id": "gpt-4o",
    "name": "GPT-4o",
    "provider": "OpenAI",
    "params": {"max_tokens": 100, "temperature": 1.0},
    "version": 3,
}

INLINE_ROWS = [
    {"input": "Where is order A19?", "expectedOutput": "Found A19"},
]


def tagged(
    fn: Callable[..., Any],
    provides_for: tuple[str, str] = ("OpenAI", "agent"),
) -> Callable[..., Any]:
    async def call(*args: Any, **kwargs: Any) -> Any:
        return await fn(*args, **kwargs)

    call.provides_for = provides_for  # type: ignore[attr-defined]
    return call


class SweepTransport:
    """Concurrent-safe fake that routes by method and path, not call order."""

    def __init__(self, *, fail_models: set[str] | None = None) -> None:
        self.fail_models = fail_models or set()
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._eval_ids: dict[str, str] = {}

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        payload = json.loads(body) if body else None
        with self._lock:
            self.requests.append(
                {
                    "method": method,
                    "url": url,
                    "headers": headers,
                    "body": payload,
                    "timeout": timeout,
                }
            )

        if method == "GET" and "/ai-configs/model-configs/" in url:
            return response(200, MODEL_CONFIG)
        if (
            method == "GET"
            and "/ai-configs/" in url
            and "/variations/" in url
            and "/model-configs/" not in url
        ):
            return response(200, VARIATION_PAGE)
        if (
            method == "GET"
            and "/ai-configs/" in url
            and "/variations/" not in url
            and "/model-configs/" not in url
        ):
            return response(200, AGENT_AI_CONFIG)
        if method == "GET" and "/offline-evaluations/" in url:
            return response(404, {"message": "Evaluation not found"})
        if method == "POST" and url.rstrip("/").endswith("/offline-evaluations"):
            assert isinstance(payload, dict)
            model = str(payload.get("generationModel") or "")
            if model in self.fail_models:
                return response(400, {"message": f"rejected {model}"})
            eval_id = f"eval-{model}"
            key = str(payload.get("key") or "")
            with self._lock:
                self._eval_ids[key] = eval_id
            return response(
                201,
                {"id": eval_id, "name": key, "key": key, "version": 1},
            )
        if method == "POST" and url.rstrip("/").endswith("/runs"):
            evaluation_id = url.rsplit("/evaluations/", 1)[-1].split("/", 1)[0]
            return response(
                201,
                {
                    "id": f"run-{evaluation_id}",
                    "evaluationId": evaluation_id,
                    "state": "PENDING",
                },
            )
        if method == "POST" and url.endswith("/dataset-rows"):
            return response(200, {})
        if method == "GET" and "/summary" in url:
            return response(
                200,
                {
                    "statusCounts": {
                        "total": 1,
                        "passed": 1,
                        "failed": 0,
                        "error": 0,
                        "pending": 0,
                    }
                },
            )
        raise AssertionError(f"unexpected request: {method} {url}")


def evaluation_creates(transport: SweepTransport) -> list[dict[str, Any]]:
    return [
        request["body"]
        for request in transport.requests
        if request["method"] == "POST"
        and str(request["url"]).rstrip("/").endswith("/offline-evaluations")
        and isinstance(request["body"], dict)
    ]


@pytest.mark.asyncio
async def test_sweep_runs_each_candidate_with_make_run_key_and_isolates_failures() -> (
    None
):
    transport = SweepTransport(fail_models={"broken-model"})
    evals = init_evaluations(project_key="proj", api_key="token", transport=transport)
    seen_models: list[str] = []
    seen_lock = threading.Lock()

    async def openai_handler(
        config: dict[str, Any],
        user_input: str | None,
        tool_handlers: dict[str, Callable[..., Any]],
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        with seen_lock:
            seen_models.append(str(config["model"]["name"]))
        return {"output": f"openai:{user_input}", "usage": {"input": 1, "output": 1}}

    async def anthropic_handler(
        config: dict[str, Any],
        user_input: str | None,
        tool_handlers: dict[str, Callable[..., Any]],
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        with seen_lock:
            seen_models.append(str(config["model"]["name"]))
        return {
            "output": f"anthropic:{user_input}",
            "usage": {"input": 1, "output": 1},
        }

    candidates = [
        {"provider": "OpenAI", "model": "gpt-4.1-mini"},
        {"provider": "OpenAI", "model": "broken-model"},
        {"provider": "Anthropic", "model": "claude-sonnet-4-5"},
    ]
    results = await evals.sweep(
        sweep_id="k3f9a2",
        candidates=candidates,
        dataset=INLINE_ROWS,
        handlers=[
            tagged(openai_handler, ("OpenAI", "agent")),
            tagged(anthropic_handler, ("Anthropic", "agent")),
        ],
        ai_config=AIConfig(key="support-agent", variation="baseline"),
        criteria=[],
        max_concurrency=2,
    )

    assert len(results) == 3
    assert [item.provider for item in results] == [
        "OpenAI",
        "OpenAI",
        "Anthropic",
    ]
    assert [item.model for item in results] == [
        "gpt-4.1-mini",
        "broken-model",
        "claude-sonnet-4-5",
    ]
    assert results[0].ok is True
    assert results[1].ok is False
    assert results[2].ok is True
    assert isinstance(results[0].result, type(results[2].result))
    assert results[0].result is not None and results[0].result.passed is True
    assert results[2].result is not None and results[2].result.passed is True
    assert results[1].result is None
    assert isinstance(results[1].error, EvaluationsError)

    for item, candidate in zip(results, candidates, strict=True):
        assert item.key == make_run_key(
            "k3f9a2", candidate["provider"], candidate["model"]
        )

    creates = evaluation_creates(transport)
    by_model = {body["generationModel"]: body for body in creates}
    # The failing candidate still POSTs create (400); the other two complete.
    assert set(by_model) == {
        "gpt-4.1-mini",
        "broken-model",
        "claude-sonnet-4-5",
    }
    assert by_model["gpt-4.1-mini"]["generationProvider"] == "OpenAI"
    assert by_model["claude-sonnet-4-5"]["generationProvider"] == "Anthropic"
    assert by_model["gpt-4.1-mini"]["key"] == make_run_key(
        "k3f9a2", "OpenAI", "gpt-4.1-mini"
    )
    assert by_model["claude-sonnet-4-5"]["key"] == make_run_key(
        "k3f9a2", "Anthropic", "claude-sonnet-4-5"
    )
    assert by_model["broken-model"]["key"] == make_run_key(
        "k3f9a2", "OpenAI", "broken-model"
    )
    assert sorted(seen_models) == ["claude-sonnet-4-5", "gpt-4.1-mini"]


@pytest.mark.asyncio
async def test_run_sweep_bounds_candidate_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evals = init_evaluations(
        project_key="proj",
        api_key="token",
        transport=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("run is mocked")
        ),
    )
    current = 0
    peak = 0
    lock = asyncio.Lock()

    async def fake_run(**kwargs: Any) -> Any:
        nonlocal current, peak
        async with lock:
            current += 1
            peak = max(peak, current)
        await asyncio.sleep(0.05)
        async with lock:
            current -= 1
        return MagicMock(passed=True)

    monkeypatch.setattr(evals, "run", fake_run)

    candidates = [
        {"provider": "OpenAI", "model": f"model-{index}"} for index in range(5)
    ]
    results = await run_sweep(
        evals,
        sweep_id="ab12cd",
        candidates=candidates,
        dataset=INLINE_ROWS,
        handler=tagged(lambda *a, **k: {"output": "x"}, ("OpenAI", "agent")),
        ai_config=AIConfig(key="support-agent", variation="baseline"),
        criteria=[],
        max_concurrency=2,
    )

    assert len(results) == 5
    assert all(isinstance(item, SweepCandidateResult) and item.ok for item in results)
    assert peak == 2


@pytest.mark.asyncio
async def test_sweep_rejects_empty_candidates() -> None:
    evals = init_evaluations(
        project_key="proj",
        api_key="token",
        transport=SweepTransport(),
    )
    with pytest.raises(EvaluationsError, match="candidates must not be empty"):
        await evals.sweep(
            sweep_id="k3f9a2",
            candidates=[],
            dataset=INLINE_ROWS,
            handler=tagged(lambda *a, **k: {"output": "x"}, ("OpenAI", "agent")),
            ai_config=AIConfig(key="support-agent", variation="baseline"),
        )


@pytest.mark.asyncio
async def test_sweep_rejects_blank_sweep_id() -> None:
    evals = init_evaluations(
        project_key="proj",
        api_key="token",
        transport=SweepTransport(),
    )
    with pytest.raises(EvaluationsError, match="sweep_id"):
        await evals.sweep(
            sweep_id="  ",
            candidates=[{"provider": "OpenAI", "model": "gpt-4o"}],
            dataset=INLINE_ROWS,
            handler=tagged(lambda *a, **k: {"output": "x"}, ("OpenAI", "agent")),
            ai_config=AIConfig(key="support-agent", variation="baseline"),
        )


@pytest.mark.asyncio
async def test_sweep_rejects_sweep_id_that_slugifies_empty() -> None:
    evals = init_evaluations(
        project_key="proj",
        api_key="token",
        transport=SweepTransport(),
    )
    with pytest.raises(EvaluationsError, match="sweep_id must produce"):
        await evals.sweep(
            sweep_id="!!!",
            candidates=[{"provider": "OpenAI", "model": "gpt-4o"}],
            dataset=INLINE_ROWS,
            handler=tagged(lambda *a, **k: {"output": "x"}, ("OpenAI", "agent")),
            ai_config=AIConfig(key="support-agent", variation="baseline"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("left", "right"),
    [
        (
            {"provider": "OpenAI", "model": "gpt-4o"},
            {"provider": "openai", "model": "GPT-4O"},
        ),
        (
            {"provider": "OpenAI", "model": "gpt:4o"},
            {"provider": "OpenAI", "model": "gpt-4o"},
        ),
        (
            {"provider": "OpenAI", "model": "gpt 4o"},
            {"provider": "OpenAI", "model": "gpt-4o"},
        ),
    ],
)
async def test_sweep_rejects_colliding_run_keys(
    left: dict[str, str],
    right: dict[str, str],
) -> None:
    transport = SweepTransport()
    evals = init_evaluations(
        project_key="proj",
        api_key="token",
        transport=transport,
    )
    with pytest.raises(EvaluationsError, match="same run key"):
        await evals.sweep(
            sweep_id="k3f9a2",
            candidates=[left, right],
            dataset=INLINE_ROWS,
            handler=tagged(lambda *a, **k: {"output": "x"}, ("OpenAI", "agent")),
            ai_config=AIConfig(key="support-agent", variation="baseline"),
        )
    assert transport.requests == []


@pytest.mark.asyncio
async def test_sweep_isolates_candidate_that_cannot_slugify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = SweepTransport()
    evals = init_evaluations(project_key="proj", api_key="token", transport=transport)
    run_calls: list[str] = []

    async def fake_run(**kwargs: Any) -> Any:
        run_calls.append(str(kwargs["key"]))
        return MagicMock(passed=True)

    monkeypatch.setattr(evals, "run", fake_run)

    results = await evals.sweep(
        sweep_id="k3f9a2",
        candidates=[
            {"provider": "OpenAI", "model": "gpt-4.1-mini"},
            {"provider": "!!!", "model": "nope"},
            {"provider": "Anthropic", "model": "claude-sonnet-4-5"},
        ],
        dataset=INLINE_ROWS,
        handlers=[
            tagged(lambda *a, **k: {"output": "x"}, ("OpenAI", "agent")),
            tagged(lambda *a, **k: {"output": "x"}, ("Anthropic", "agent")),
        ],
        ai_config=AIConfig(key="support-agent", variation="baseline"),
        criteria=[],
        max_concurrency=2,
    )

    assert len(results) == 3
    assert results[0].ok is True
    assert results[0].key == make_run_key("k3f9a2", "OpenAI", "gpt-4.1-mini")
    assert results[1].ok is False
    assert results[1].key == ""
    assert isinstance(results[1].error, EvaluationsError)
    assert "cannot build run key" in str(results[1].error)
    assert results[2].ok is True
    assert results[2].key == make_run_key("k3f9a2", "Anthropic", "claude-sonnet-4-5")
    assert sorted(run_calls) == [
        make_run_key("k3f9a2", "Anthropic", "claude-sonnet-4-5"),
        make_run_key("k3f9a2", "OpenAI", "gpt-4.1-mini"),
    ]
