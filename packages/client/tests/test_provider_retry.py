"""Transient provider errors are retried with backoff; nothing else is."""

from __future__ import annotations

from typing import Any

import pytest

from launchdarkly_ai_server import provider_retry
from launchdarkly_ai_server.provider_retry import (
    is_transient_provider_error,
    retry_transient,
)


class ServiceUnavailableError(Exception):
    """Named like LiteLLM's, which this package must not import."""

    status_code = 503


class RateLimitError(Exception):
    status_code = 429


class ThrottlingException(Exception):
    pass


class APIConnectionError(Exception):
    pass


class BadRequestError(Exception):
    status_code = 400


class AuthenticationError(Exception):
    status_code = 401


class NotFoundError(Exception):
    status_code = 404


class StatusOnly(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize(
    "error",
    [
        ServiceUnavailableError("Bedrock is unable to process your request"),
        RateLimitError("Too many requests"),
        ThrottlingException("Rate exceeded"),
        APIConnectionError("connection reset"),
        TimeoutError(),
        ConnectionResetError(),
        StatusOnly(503),
        StatusOnly(429),
        RuntimeError("BedrockException - ThrottlingException: Too many tokens"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_transient_errors_are_recognised(error: BaseException) -> None:
    assert is_transient_provider_error(error) is True


@pytest.mark.parametrize(
    "error",
    [
        BadRequestError("The provided model identifier is invalid."),
        AuthenticationError("The security token included in the request is invalid"),
        NotFoundError("model not found"),
        StatusOnly(400),
        StatusOnly(500),
        RuntimeError("Max turns (10) exceeded"),
        ValueError("bad output"),
    ],
    ids=lambda error: f"{type(error).__name__}-{error}",
)
def test_other_errors_are_not_transient(error: BaseException) -> None:
    assert is_transient_provider_error(error) is False


def test_a_transient_cause_makes_a_wrapper_transient() -> None:
    try:
        try:
            raise ServiceUnavailableError("503")
        except ServiceUnavailableError as cause:
            raise RuntimeError("the agent run failed") from cause
    except RuntimeError as wrapped:
        assert is_transient_provider_error(wrapped) is True


def test_a_permanent_error_wins_over_a_throttling_message() -> None:
    # A bad request is never retried, whatever its message says.
    assert is_transient_provider_error(BadRequestError("ThrottlingException")) is False


class Recorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def sleep(self, delay: float) -> None:
        self.delays.append(delay)


def _flaky(errors: list[BaseException], value: Any = "ok") -> Any:
    calls: list[int] = []

    async def call() -> Any:
        calls.append(1)
        if errors:
            raise errors.pop(0)
        return value

    call.calls = calls  # type: ignore[attr-defined]
    return call


async def test_a_transient_error_is_retried_until_it_succeeds() -> None:
    recorder = Recorder()
    call = _flaky([ServiceUnavailableError("503"), RateLimitError("429")])

    result = await retry_transient(call, sleep=recorder.sleep, jitter=lambda: 1.0)

    assert result == "ok"
    assert len(call.calls) == 3
    assert recorder.delays == [1.0, 2.0]


async def test_gives_up_after_three_retries_and_raises_the_last_error() -> None:
    recorder = Recorder()
    errors: list[BaseException] = [ServiceUnavailableError(f"{n}") for n in range(5)]
    call = _flaky(errors)

    with pytest.raises(ServiceUnavailableError, match="3"):
        await retry_transient(call, sleep=recorder.sleep, jitter=lambda: 1.0)

    assert len(call.calls) == 4
    assert recorder.delays == [1.0, 2.0, 4.0]


async def test_backoff_is_jittered_between_half_and_the_full_delay() -> None:
    low, high = Recorder(), Recorder()

    await retry_transient(
        _flaky([TimeoutError(), TimeoutError()]), sleep=low.sleep, jitter=lambda: 0.0
    )
    await retry_transient(
        _flaky([TimeoutError(), TimeoutError()]), sleep=high.sleep, jitter=lambda: 1.0
    )

    assert low.delays == [0.5, 1.0]
    assert high.delays == [1.0, 2.0]


async def test_a_permanent_error_is_raised_at_once() -> None:
    recorder = Recorder()
    call = _flaky([AuthenticationError("bad token")])

    with pytest.raises(AuthenticationError):
        await retry_transient(call, sleep=recorder.sleep)

    assert len(call.calls) == 1
    assert recorder.delays == []


async def test_the_default_sleep_is_read_when_a_call_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = Recorder()
    monkeypatch.setattr(provider_retry, "_sleep", recorder.sleep)

    await retry_transient(_flaky([TimeoutError()]))

    assert len(recorder.delays) == 1
