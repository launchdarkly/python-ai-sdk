"""Retrying a provider call that failed for a reason that may pass.

Shared by the handler packages that wrap one model call each, so the call is
retried and the tools around it are not. Errors are classified by name and
status, never by importing a provider SDK: this is the core package, and the
classes it recognises are spelled the same across LiteLLM, the OpenAI SDK and
botocore.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

#: Retries after the first attempt, so a call is tried at most four times.
DEFAULT_RETRIES = 3
#: The first retry waits up to this long; each later one up to twice the last.
DEFAULT_BASE_DELAY_SECONDS = 1.0
DEFAULT_MAX_DELAY_SECONDS = 8.0

#: 429 is a rate limit or throttle, 503 an unavailable service.
_TRANSIENT_STATUS_CODES = frozenset({429, 503})

#: Class names, anywhere in an error's MRO, that mean the call may succeed if
#: tried again: LiteLLM's and the OpenAI SDK's, botocore's error codes, and
#: Python's own connection and timeout errors.
_TRANSIENT_CLASS_NAMES = frozenset(
    {
        "ServiceUnavailableError",
        "ServiceUnavailableException",
        "RateLimitError",
        "ThrottlingException",
        "TooManyRequestsException",
        "APIConnectionError",
        "APITimeoutError",
        "Timeout",
        "TimeoutError",
        "ConnectionError",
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

#: Read at call time, so a test can replace it without waiting out a backoff.
_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


def _class_names(error: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(error).__mro__}


def _chain(error: BaseException) -> list[BaseException]:
    """*error* and its causes, outermost first, each once."""
    seen: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in seen:
        seen.append(current)
        current = current.__cause__ or current.__context__
    return seen


def is_transient_provider_error(error: BaseException) -> bool:
    """Whether *error* is a provider failure that retrying may get past.

    True for an unavailable service (503), a rate limit or throttle (429), and
    a connection failure or timeout, on *error* or any exception in its cause
    chain. False when any of them is an authentication, permission,
    invalid-model or bad-request error, which a retry cannot fix.
    """
    chain = _chain(error)
    if any(_class_names(link) & _PERMANENT_CLASS_NAMES for link in chain):
        return False
    for link in chain:
        if _class_names(link) & _TRANSIENT_CLASS_NAMES:
            return True
        if getattr(link, "status_code", None) in _TRANSIENT_STATUS_CODES:
            return True
        if _THROTTLING_MARKER in str(link).lower():
            return True
    return False


async def retry_transient[T](
    call: Callable[[], Awaitable[T]],
    *,
    retries: int = DEFAULT_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
    sleep: Callable[[float], Awaitable[None]] | None = None,
    jitter: Callable[[], float] = random.random,
) -> T:
    """Await ``call()``, retrying a transient provider error up to *retries* times.

    Retry *n* (from 0) waits ``min(max_delay, base_delay * 2**n)`` scaled by a
    jittered factor between 0.5 and 1, so concurrent rows that failed together
    do not retry together. Any other error, and the last transient one, is
    raised unchanged. *call* must start a new request each time it is called.
    """
    attempt = 0
    while True:
        try:
            return await call()
        except Exception as error:
            if attempt >= retries or not is_transient_provider_error(error):
                raise
        delay = min(max_delay, base_delay * 2**attempt) * (0.5 + jitter() / 2)
        attempt += 1
        await (sleep or _sleep)(delay)
