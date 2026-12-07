from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

DEFAULT_BASE_URI = "https://app.launchdarkly.com"

# Only these methods are replayed after a 5xx or a transport failure: a POST that
# timed out may still have created a record server-side.
RETRY_SAFE_METHODS = frozenset({"GET", "HEAD"})


class EvaluationsError(Exception):
    """Base error for the evaluations harness."""


class CostOptimizationError(EvaluationsError):
    """The cost optimization sweep cannot run, or cannot finish its baseline."""


class CostOptimizationNotEnabledError(CostOptimizationError):
    """Cost optimization is turned off for this LaunchDarkly project."""


class LDApiError(EvaluationsError):
    """A non-2xx response from the LaunchDarkly API."""

    def __init__(self, status: int, method: str, path: str, body: str) -> None:
        super().__init__(
            f"LaunchDarkly API {method} {path} failed with {status}: {body}"
        )
        self.status = status
        self.method = method
        self.path = path
        self.body = body


@dataclass
class HttpResponse:
    status: int
    body: str
    headers: dict[str, str] = field(default_factory=dict)


class Transport(Protocol):
    """Seam the API client sends requests through; replaced in tests."""

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse: ...


def urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return HttpResponse(
                status=response.status,
                body=response.read().decode("utf-8"),
                headers={k.lower(): v for k, v in response.headers.items()},
            )
    except urllib.error.HTTPError as error:
        return HttpResponse(
            status=error.code,
            body=error.read().decode("utf-8"),
            headers={k.lower(): v for k, v in error.headers.items()},
        )


class LDApiClient:
    """Minimal retrying client for the LaunchDarkly public management API."""

    def __init__(
        self,
        api_key: str,
        base_uri: str = DEFAULT_BASE_URI,
        transport: Transport = urllib_transport,
        timeout: float = 30.0,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        self.api_key = api_key
        self.base_uri = base_uri.rstrip("/")
        self._transport = transport
        self._timeout = timeout
        self._max_retries = max(0, max_retries)
        self._sleep = sleep
        self._random_value = random_value

    def url_for(self, path: str, params: dict[str, Any] | None = None) -> str:
        """Build a URL. A path starting ``internal/`` skips the ``api/v2`` prefix."""
        path = path.lstrip("/")
        root = "" if path.startswith("internal/") else "api/v2/"
        url = f"{self.base_uri}/{root}{path}"
        if params:
            query = {k: str(v) for k, v in params.items() if v is not None}
            if query:
                url = f"{url}?{urllib.parse.urlencode(query)}"
        return url

    def _retry_delay(self, attempt: int, response: HttpResponse | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("retry-after") or response.headers.get(
                "Retry-After"
            )
            if retry_after:
                try:
                    return max(0.0, float(retry_after))
                except ValueError:
                    try:
                        when: datetime = parsedate_to_datetime(retry_after)
                        now = datetime.now(UTC)
                        return max(0.0, (when - now).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        pass
        exponential = float(min(30.0, 0.5 * (2**attempt)))
        jitter = float(self._random_value()) * min(1.0, exponential)
        return exponential + jitter

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        params: dict[str, Any] | None = None,
        *,
        idempotent: bool = False,
    ) -> Any:
        """Send one request, retrying where a replay cannot duplicate work.

        ``idempotent`` marks a non-GET request the server applies at most once
        per payload, so it may be replayed after a 5xx or transport failure.
        """
        retry_safe = idempotent or method.upper() in RETRY_SAFE_METHODS
        headers = {
            "Authorization": self.api_key,
            "Accept": "application/json",
            "LD-API-Version": "20240415",
            "User-Agent": "launchdarkly-ai-evaluations-python",
        }
        payload: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(body).encode("utf-8")

        response: HttpResponse | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._transport(
                    method, self.url_for(path, params), headers, payload, self._timeout
                )
            except (TimeoutError, urllib.error.URLError) as error:
                if not retry_safe or attempt >= self._max_retries:
                    raise EvaluationsError(
                        f"LaunchDarkly API {method} {path} failed after retries: {error}"
                    ) from error
                self._sleep(self._retry_delay(attempt))
                continue

            # A 429 is rejected before the server acts on it, so it is safe to
            # replay for any method.
            retryable = response.status == 429 or (
                response.status >= 500 and retry_safe
            )
            if retryable and attempt < self._max_retries:
                self._sleep(self._retry_delay(attempt, response))
                continue
            break

        if response is None:
            raise EvaluationsError(
                f"LaunchDarkly API {method} {path} returned no response"
            )
        if response.status < 200 or response.status >= 300:
            raise LDApiError(response.status, method, path, response.body)
        if not response.body:
            return None
        try:
            return json.loads(response.body)
        except json.JSONDecodeError as error:
            raise EvaluationsError(
                f"LaunchDarkly API {method} {path} returned invalid JSON"
            ) from error

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self.request("GET", path, params=params)

    def post(self, path: str, body: Any = None, *, idempotent: bool = False) -> Any:
        return self.request("POST", path, body=body, idempotent=idempotent)

    def patch(self, path: str, body: Any = None, *, idempotent: bool = False) -> Any:
        return self.request("PATCH", path, body=body, idempotent=idempotent)


def segment(value: str) -> str:
    """Percent-encode one path segment."""
    return urllib.parse.quote(value, safe="")


def require_mapping(value: Any, *, description: str) -> Mapping[str, Any]:
    """Return ``value`` as a mapping. Raises ``EvaluationsError``."""
    if not isinstance(value, Mapping):
        raise EvaluationsError(
            f"LaunchDarkly returned an invalid {description} response"
        )
    return value


def check_string_keys(value: Any) -> None:
    """Raise ``TypeError`` on a mapping key that is not a ``str``, recursively."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"keys must be str, not {type(key).__name__} (got {key!r})"
                )
            check_string_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_string_keys(item)


def require_string(data: Mapping[str, Any], key: str, description: str) -> str:
    """Return the non-empty string at ``key``. Raises ``EvaluationsError``."""
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise EvaluationsError(
            f"LaunchDarkly {description} response is missing string field {key!r}"
        )
    return value
