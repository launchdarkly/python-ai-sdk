from __future__ import annotations

import json
import socket
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from launchdarkly_ai_litellm_messages.cost_optimize import create_bedrock_cost_handler
from launchdarkly_ai_server import provider_retry


def _response() -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        model="resolved-by-litellm",
    )


class RecordingCompletion:
    def __init__(self) -> None:
        self.models: list[str] = []

    async def __call__(self, **kwargs: Any) -> Any:
        self.models.append(kwargs["model"])
        return _response()


def _config(name: str) -> dict[str, Any]:
    return {
        "provider": {"name": "Bedrock"},
        "model": {"name": name},
        "messages": [{"role": "user", "content": "hi"}],
    }


async def test_handler_sends_rewritten_name_without_mutating_config() -> None:
    completion = RecordingCompletion()
    handler = create_bedrock_cost_handler("us", completion=completion)
    assert handler.provides_for == ("Bedrock", "messages")
    config = _config("Bedrock.amazon.nova-micro-v1:0")
    await handler(config, "question")
    assert completion.models == ["bedrock/us.amazon.nova-micro-v1:0"]
    assert config["model"]["name"] == "Bedrock.amazon.nova-micro-v1:0"


# ---------------------------------------------------------------------------
# Transient Bedrock errors are retried, per model call; nothing else is.
# ---------------------------------------------------------------------------

_BEDROCK = {"llm_provider": "bedrock", "model": "bedrock/us.anthropic.claude-haiku"}


@pytest.fixture(autouse=True)
def no_backoff_wait(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(provider_retry, "_sleep", sleep)
    return delays


class FlakyCompletion:
    """Raises the queued errors, one per call, then answers."""

    def __init__(self, errors: list[BaseException], responses: list[Any] | None = None):
        self.errors = errors
        self.responses = responses or []
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        return self.responses.pop(0) if self.responses else _response()


@pytest.mark.parametrize(
    "error",
    [
        litellm.ServiceUnavailableError(
            message="BedrockException - Bedrock is unable to process your request",
            **_BEDROCK,
        ),
        litellm.RateLimitError(message="ThrottlingException", **_BEDROCK),
        litellm.Timeout(message="timed out", **_BEDROCK),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_a_transient_error_is_retried_and_the_row_succeeds(
    error: BaseException, no_backoff_wait: list[float]
) -> None:
    completion = FlakyCompletion([error, error])
    handler = create_bedrock_cost_handler("us", completion=completion)

    result = await handler(_config("Bedrock.anthropic.claude-haiku"), "question")

    assert result["output"] == "ok"
    assert len(completion.calls) == 3
    assert len(no_backoff_wait) == 2
    # LiteLLM's own retry loop is off, so there is one retry layer, not two.
    assert all(call["num_retries"] == 0 for call in completion.calls)


async def test_retries_stop_after_three_and_the_error_reaches_the_caller() -> None:
    error = litellm.ServiceUnavailableError(message="still down", **_BEDROCK)
    completion = FlakyCompletion([error] * 10)
    handler = create_bedrock_cost_handler("us", completion=completion)

    with pytest.raises(litellm.ServiceUnavailableError):
        await handler(_config("Bedrock.anthropic.claude-haiku"), "question")

    assert len(completion.calls) == 4


@pytest.mark.parametrize(
    "error",
    [
        litellm.AuthenticationError(message="bad token", **_BEDROCK),
        litellm.NotFoundError(message="invalid model identifier", **_BEDROCK),
        litellm.BadRequestError(message="bad request", **_BEDROCK),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_auth_invalid_model_and_bad_request_errors_are_not_retried(
    error: BaseException, no_backoff_wait: list[float]
) -> None:
    completion = FlakyCompletion([error])
    handler = create_bedrock_cost_handler("us", completion=completion)

    with pytest.raises(type(error)):
        await handler(_config("Bedrock.anthropic.claude-haiku"), "question")

    assert len(completion.calls) == 1
    assert no_backoff_wait == []


async def test_a_retry_repeats_the_model_call_not_the_tools_before_it() -> None:
    tool_turn = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            type="function",
                            function=SimpleNamespace(
                                name="get_weather", arguments='{"city": "Denver"}'
                            ),
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        model="resolved-by-litellm",
    )
    unavailable = litellm.ServiceUnavailableError(message="503", **_BEDROCK)

    class ToolThenFlaky(FlakyCompletion):
        async def __call__(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                return tool_turn
            if len(self.calls) == 2:
                raise unavailable
            return _response()

    completion = ToolThenFlaky([])
    ran: list[dict[str, Any]] = []

    def get_weather(arguments: dict[str, Any]) -> str:
        ran.append(arguments)
        return "sunny"

    config = {
        **_config("Bedrock.anthropic.claude-haiku"),
        "tools": {
            "get_weather": {
                "description": "Weather in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            }
        },
    }
    handler = create_bedrock_cost_handler("us", completion=completion)

    result = await handler(config, "Weather?", {"get_weather": get_weather})

    assert result["output"] == "ok"
    assert len(completion.calls) == 3
    assert ran == [{"city": "Denver"}]


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def test_a_real_litellm_connection_failure_is_retried(
    no_backoff_wait: list[float],
) -> None:
    """Through LiteLLM's own Bedrock route, to a port nothing listens on."""
    api_base = f"http://127.0.0.1:{_closed_port()}"
    attempts: list[dict[str, Any]] = []

    async def unreachable_bedrock(**kwargs: Any) -> Any:
        attempts.append(kwargs)
        return await litellm.acompletion(
            **kwargs,
            api_base=api_base,
            aws_access_key_id="test",
            aws_secret_access_key="test",
            aws_region_name="us-east-1",
        )

    handler = create_bedrock_cost_handler("us", completion=unreachable_bedrock)

    # LiteLLM maps a refused connection on this route to ServiceUnavailableError,
    # and on others to an APIConnectionError over httpx's ConnectError. Either
    # is a transport failure and is retried.
    with pytest.raises((litellm.ServiceUnavailableError, litellm.APIConnectionError)):
        await handler(_config("Bedrock.anthropic.claude-haiku"), "question")

    assert len(attempts) == 4
    assert len(no_backoff_wait) == 3


async def test_a_litellm_connection_error_over_a_parser_failure_is_not_retried(
    no_backoff_wait: list[float],
) -> None:
    calls: list[dict[str, Any]] = []

    async def garbled(**kwargs: Any) -> Any:
        calls.append(kwargs)
        try:
            json.loads("<html>Service</html>")
        except json.JSONDecodeError:
            raise litellm.APIConnectionError(  # noqa: B904 - LiteLLM chains implicitly
                message="litellm.APIConnectionError: could not parse", **_BEDROCK
            )

    handler = create_bedrock_cost_handler("us", completion=garbled)

    with pytest.raises(litellm.APIConnectionError):
        await handler(_config("Bedrock.anthropic.claude-haiku"), "question")

    assert len(calls) == 1
    assert no_backoff_wait == []


async def test_every_request_has_a_120_second_timeout() -> None:
    completion = RecordingCompletion()
    calls: list[dict[str, Any]] = []

    async def recording(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return await completion(**kwargs)

    handler = create_bedrock_cost_handler("us", completion=recording)

    await handler(_config("Bedrock.anthropic.claude-haiku"), "question")

    assert [call["timeout"] for call in calls] == [120.0]
