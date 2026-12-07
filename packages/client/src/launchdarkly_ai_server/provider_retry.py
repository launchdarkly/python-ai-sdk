"""Retrying a provider call that failed for a reason that may pass.

Shared by the handler packages that wrap one model call each, so the call is
retried and the tools around it are not. Errors are classified by name and
status, never by importing a provider SDK: this is the core package, and the
classes it recognises are spelled the same across LiteLLM, the OpenAI SDK and
botocore.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)

#: Retries after the first attempt, so a call is tried at most four times.
DEFAULT_RETRIES = 3
#: The first retry waits up to this long; each later one up to twice the last.
DEFAULT_BASE_DELAY_SECONDS = 1.0
DEFAULT_MAX_DELAY_SECONDS = 8.0
#: No retry starts once this long has passed since the call's first attempt.
DEFAULT_DEADLINE_SECONDS = 90.0
#: Each provider request's own timeout, for handlers that retry with this
#: module: LiteLLM's default is 600 s, long enough to hang a sweep.
REQUEST_TIMEOUT_SECONDS = 120.0

#: 429 is a rate limit or throttle, 503 an unavailable service.
_TRANSIENT_STATUS_CODES = frozenset({429, 503})

#: Class names, anywhere in an error's MRO, that mean the call may succeed if
#: tried again: LiteLLM's and the OpenAI SDK's, and botocore's error codes.
_TRANSIENT_CLASS_NAMES = frozenset(
    {
        "ServiceUnavailableError",
        "ServiceUnavailableException",
        "RateLimitError",
        "ThrottlingException",
        "TooManyRequestsException",
        "APITimeoutError",
        "Timeout",
    }
)

#: LiteLLM's catch-all. It wraps real transport failures, but also response
#: parsing, credential and other unmapped errors, so it is transient only over
#: a transport error.
_CATCH_ALL_CLASS_NAME = "APIConnectionError"

#: Transport failures, by class name: httpx's and aiohttp's. Python's own
#: ``ConnectionError`` and ``TimeoutError`` are checked by type.
_TRANSPORT_CLASS_NAMES = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "ClientConnectorError",
        "ClientConnectionError",
        "ClientOSError",
        "ServerDisconnectedError",
        "ServerTimeoutError",
    }
)

#: Class names that are never retried, whatever the message or cause says: the
#: request itself is wrong, or the caller may not make it.
_PERMANENT_CLASS_NAMES = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "BadRequestError",
        "UnprocessableEntityError",
        "ContextWindowExceededError",
        "ContentPolicyViolationError",
        "AccessDeniedException",
        "ValidationException",
        "ResourceNotFoundException",
    }
)

#: Bedrock's throttling code, which LiteLLM sometimes passes through only in
#: the message of a generic error.
_THROTTLING_MARKER = "throttlingexception"

#: Read at call time, so a test can replace them without waiting out a backoff.
_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
_clock: Callable[[], float] = time.monotonic


def _class_names(error: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(error).__mro__}


def _cause_chain(error: BaseException) -> list[BaseException]:
    """*error* and its explicit causes (``raise ... from``), outermost first."""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__
    return chain


def _displayed_chain(error: BaseException) -> list[BaseException]:
    """*error* and what Python's traceback shows beneath it.

    The explicit cause, else the exception being handled when it was raised,
    unless ``from None`` suppressed it. LiteLLM raises its errors inside an
    ``except`` without ``from``, so this is the only chain that reaches the
    httpx or aiohttp error under an ``APIConnectionError``.
    """
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            current = None
        else:
            current = current.__context__
    return chain


def _is_transport_error(error: BaseException) -> bool:
    return isinstance(error, ConnectionError | TimeoutError) or bool(
        _class_names(error) & _TRANSPORT_CLASS_NAMES
    )


def _is_transient_link(error: BaseException) -> bool:
    names = _class_names(error)
    if names & _TRANSIENT_CLASS_NAMES:
        return True
    if isinstance(error, ConnectionError | TimeoutError):
        return True
    if getattr(error, "status_code", None) in _TRANSIENT_STATUS_CODES:
        return True
    if _THROTTLING_MARKER in str(error).lower():
        return True
    if _CATCH_ALL_CLASS_NAME in names:
        return any(_is_transport_error(link) for link in _displayed_chain(error)[1:])
    return False


def is_transient_provider_error(error: BaseException) -> bool:
    """Whether *error* is a provider failure that retrying may get past.

    True for an unavailable service (503), a rate limit or throttle (429), a
    timeout, and a connection failure, on *error* or an explicit cause of it.
    LiteLLM's catch-all ``APIConnectionError`` counts only when a transport
    error (httpx, aiohttp, or Python's ``ConnectionError``/``TimeoutError``)
    lies beneath it. False when any of them is an authentication, permission,
    invalid-model or bad-request error, which a retry cannot fix.
    """
    chain = _cause_chain(error)
    if any(_class_names(link) & _PERMANENT_CLASS_NAMES for link in chain):
        return False
    return any(_is_transient_link(link) for link in chain)


async def retry_transient(  # noqa: UP047 - the repo keeps TypeVar generics
    call: Callable[[], Awaitable[T]],
    *,
    retries: int = DEFAULT_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
    deadline: float = DEFAULT_DEADLINE_SECONDS,
    sleep: Callable[[float], Awaitable[None]] | None = None,
    jitter: Callable[[], float] = random.random,
    clock: Callable[[], float] | None = None,
) -> T:
    """Await ``call()``, retrying a transient provider error up to *retries* times.

    Retry *n* (from 0) waits ``min(max_delay, base_delay * 2**n)`` scaled by a
    jittered factor between 0.5 and 1, so concurrent rows that failed together
    do not retry together. No retry starts once *deadline* seconds have passed
    since the first attempt. Any other error, and the last transient one, is
    raised unchanged. *call* must start a new request each time it is called.
    Each retry is logged at INFO with its number, the error's class and the
    wait, never the error's message.
    """
    now = clock or _clock
    started = now()
    attempt = 0
    while True:
        try:
            return await call()
        except Exception as error:
            if (
                attempt >= retries
                or now() - started >= deadline
                or not is_transient_provider_error(error)
            ):
                raise
            failure = type(error).__name__
        delay = min(max_delay, base_delay * 2**attempt) * (0.5 + jitter() / 2)
        attempt += 1
        logger.info(
            "Provider call failed with %s; retry %d of %d in %.2fs",
            failure,
            attempt,
            retries,
            delay,
        )
        await (sleep or _sleep)(delay)
