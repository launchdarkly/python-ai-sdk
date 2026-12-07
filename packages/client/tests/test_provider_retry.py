"""Transient provider errors are retried with backoff; nothing else is."""

from __future__ import annotations

import json
import logging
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
    """LiteLLM's catch-all: raised for transport failures and for much else."""


class APITimeoutError(APIConnectionError):
    pass


class ConnectError(Exception):
    """Named like httpx's."""


class ClientConnectorError(OSError):
    """Named like aiohttp's."""


class NoCredentialsError(Exception):
    """Named like botocore's."""


def _wrapped(cause: BaseException, *, suppress: bool = False) -> APIConnectionError:
    """An APIConnectionError raised while handling *cause*, as LiteLLM raises it:
    implicitly chained, with no ``from``."""
    try:
        try:
            raise cause
        except BaseException:
            if suppress:
                raise APIConnectionError("litellm.APIConnectionError") from None
            raise APIConnectionError("litellm.APIConnectionError")  # noqa: B904
    except APIConnectionError as error:
        return error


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
        APITimeoutError("Request timed out"),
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


@pytest.mark.parametrize(
    "cause",
    [
        ConnectError("All connection attempts failed"),
        ClientConnectorError("Cannot connect to host"),
        ConnectionRefusedError(),
        TimeoutError(),
    ],
    ids=lambda cause: type(cause).__name__,
)
def test_a_connection_error_over_a_transport_failure_is_transient(
    cause: BaseException,
) -> None:
    assert is_transient_provider_error(_wrapped(cause)) is True


@pytest.mark.parametrize(
    "error",
    [
        APIConnectionError("litellm.APIConnectionError: unmapped"),
        _wrapped(json.JSONDecodeError("Expecting value", "<html>", 0)),
        _wrapped(NoCredentialsError("Unable to locate credentials")),
        _wrapped(KeyError("content")),
        _wrapped(ConnectionRefusedError(), suppress=True),
    ],
    ids=["no-cause", "parser", "credentials", "key-error", "suppressed"],
)
def test_a_connection_error_over_anything_else_is_not_transient(
    error: BaseException,
) -> None:
    assert is_transient_provider_error(error) is False


def test_a_wrapper_is_judged_by_its_explicit_cause_only() -> None:
    try:
        try:
            raise ServiceUnavailableError("503")
        except ServiceUnavailableError:
            raise RuntimeError("raised while handling, not caused by it")  # noqa: B904
    except RuntimeError as error:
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


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def test_retries_stop_once_ninety_seconds_have_passed() -> None:
    clock = FakeClock()
    attempts: list[float] = []

    async def call() -> Any:
        attempts.append(clock.now)
        clock.now += 50.0  # each attempt takes 50 s before it fails
        raise ServiceUnavailableError("503")

    async def sleep(delay: float) -> None:
        clock.now += delay

    with pytest.raises(ServiceUnavailableError):
        await retry_transient(call, sleep=sleep, jitter=lambda: 1.0, clock=clock)

    # Attempt 2 fails 101 s after the first began, so no third is made.
    assert attempts == [1000.0, 1051.0]


async def test_the_deadline_is_measured_from_the_first_attempt_of_this_call() -> None:
    clock = FakeClock()
    calls = 0

    async def call() -> Any:
        nonlocal calls
        calls += 1
        raise ServiceUnavailableError("503")

    async def sleep(delay: float) -> None:
        clock.now += delay

    with pytest.raises(ServiceUnavailableError):
        await retry_transient(call, sleep=sleep, jitter=lambda: 1.0, clock=clock)

    assert calls == 4  # 1 + 2 + 4 s of waiting is well inside 90 s


async def test_each_retry_logs_the_attempt_class_and_delay_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "prompt text the provider echoed"
    caplog.set_level(logging.INFO, logger="launchdarkly_ai_server.provider_retry")

    await retry_transient(
        _flaky([ServiceUnavailableError(secret), RateLimitError(secret)]),
        sleep=Recorder().sleep,
        jitter=lambda: 1.0,
    )

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "launchdarkly_ai_server.provider_retry"
    ]
    assert len(lines) == 2
    assert "retry 1 of 3" in lines[0]
    assert "ServiceUnavailableError" in lines[0]
    assert "1.00s" in lines[0]
    assert "retry 2 of 3" in lines[1] and "RateLimitError" in lines[1]
    assert all(secret not in line for line in lines)
    assert all(record.levelno == logging.INFO for record in caplog.records)
