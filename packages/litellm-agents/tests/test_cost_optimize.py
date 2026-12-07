"""The ``("Bedrock", "agent")`` handler that AI Config cost optimization uses."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import litellm
import pytest
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from launchdarkly_ai_litellm_agents.cost_optimize import (
    create_bedrock_agent_cost_handler,
)
from launchdarkly_ai_server import provider_retry


class FakeBedrockModel(Model):
    """Stands in for the LLM: calls the first tool it is given once, then answers."""

    def __init__(self) -> None:
        self.turns = 0
        self.tool_names: list[list[str]] = []

    async def get_response(
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any,
        tools: list[Any],
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        **kwargs: Any,
    ) -> ModelResponse:
        self.turns += 1
        self.tool_names.append([tool.name for tool in tools])
        usage = Usage(requests=1, input_tokens=7, output_tokens=3, total_tokens=10)
        if tools and self.turns == 1:
            call = ResponseFunctionToolCall(
                type="function_call",
                call_id="call-1",
                name=tools[0].name,
                arguments='{"city": "Denver"}',
            )
            return ModelResponse(output=[call], usage=usage, response_id=None)
        text = ResponseOutputText(
            type="output_text", text="It is sunny.", annotations=[]
        )
        message = ResponseOutputMessage(
            id="msg-1",
            type="message",
            role="assistant",
            status="completed",
            content=[text],
        )
        return ModelResponse(output=[message], usage=usage, response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise NotImplementedError


def _config(name: str) -> dict[str, Any]:
    return {
        "provider": {"name": "Bedrock"},
        "model": {"name": name},
        "instructions": "You are a weather assistant.",
        "tools": {
            "get_weather": {
                "description": "Current weather in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        },
    }


async def test_handler_is_tagged_for_bedrock_agent_mode() -> None:
    handler = create_bedrock_agent_cost_handler("us")
    assert tuple(handler.provides_for) == ("Bedrock", "agent")


async def test_handler_rewrites_the_name_and_runs_the_tool_loop() -> None:
    names: list[str] = []
    model = FakeBedrockModel()

    def model_factory(name: str, parameters: dict[str, Any]) -> Any:
        names.append(name)
        return model

    calls: list[dict[str, Any]] = []

    def get_weather(arguments: dict[str, Any]) -> str:
        calls.append(arguments)
        return "sunny"

    handler = create_bedrock_agent_cost_handler("us", model_factory=model_factory)
    config = _config("Bedrock.amazon.nova-micro-v1:0")
    result = await handler(config, "Weather in Denver?", {"get_weather": get_weather})

    assert names == ["bedrock/us.amazon.nova-micro-v1:0"]
    assert calls == [{"city": "Denver"}]
    assert model.tool_names == [["get_weather"], ["get_weather"]]
    assert result["output"] == "It is sunny."
    assert result["usage"]["input_tokens"] == 14
    assert result["usage"]["output_tokens"] == 6
    # The caller's config is not changed.
    assert config["model"]["name"] == "Bedrock.amazon.nova-micro-v1:0"


async def test_a_model_id_already_routed_is_kept() -> None:
    names: list[str] = []

    def model_factory(name: str, parameters: dict[str, Any]) -> Any:
        names.append(name)
        return FakeBedrockModel()

    handler = create_bedrock_agent_cost_handler(None, model_factory=model_factory)
    await handler(
        {**_config("bedrock/amazon.nova-micro-v1:0"), "tools": {}}, "hello", {}
    )
    assert names == ["bedrock/amazon.nova-micro-v1:0"]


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


class FlakyBedrockModel(FakeBedrockModel):
    """Fails the given model calls (1-based) once each with *error*."""

    def __init__(self, error: BaseException, failing_calls: set[int]) -> None:
        super().__init__()
        self.error = error
        self.failing_calls = failing_calls
        self.calls = 0

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        self.calls += 1
        if self.calls in self.failing_calls:
            raise self.error
        return await super().get_response(*args, **kwargs)


async def test_a_transient_error_mid_loop_retries_the_model_call_not_the_tools(
    no_backoff_wait: list[float],
) -> None:
    # Call 1 asks for the tool; call 2 (the answer) hits a 503 and is retried.
    model = FlakyBedrockModel(
        litellm.ServiceUnavailableError(
            message="BedrockException - Bedrock is unable to process your request",
            **_BEDROCK,
        ),
        failing_calls={2},
    )
    ran: list[dict[str, Any]] = []

    def get_weather(arguments: dict[str, Any]) -> str:
        ran.append(arguments)
        return "sunny"

    handler = create_bedrock_agent_cost_handler(
        "us", model_factory=lambda name, parameters: model
    )
    result = await handler(
        _config("Bedrock.anthropic.claude-haiku"),
        "Weather in Denver?",
        {"get_weather": get_weather},
    )

    assert result["output"] == "It is sunny."
    assert model.calls == 3
    assert ran == [{"city": "Denver"}]
    assert len(no_backoff_wait) == 1


async def test_a_rate_limit_on_the_first_call_is_retried() -> None:
    model = FlakyBedrockModel(
        litellm.RateLimitError(message="ThrottlingException", **_BEDROCK),
        failing_calls={1, 2},
    )
    handler = create_bedrock_agent_cost_handler(
        "us", model_factory=lambda name, parameters: model
    )

    result = await handler(
        {**_config("Bedrock.anthropic.claude-haiku"), "tools": {}}, "hello", {}
    )

    assert result["output"] == "It is sunny."
    assert model.calls == 3


@pytest.mark.parametrize(
    "error",
    [
        litellm.AuthenticationError(message="bad token", **_BEDROCK),
        litellm.BadRequestError(message="invalid model identifier", **_BEDROCK),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_auth_and_bad_request_errors_are_not_retried(
    error: BaseException, no_backoff_wait: list[float]
) -> None:
    model = FlakyBedrockModel(error, failing_calls={1})
    handler = create_bedrock_agent_cost_handler(
        "us", model_factory=lambda name, parameters: model
    )

    with pytest.raises(type(error)):
        await handler(
            {**_config("Bedrock.anthropic.claude-haiku"), "tools": {}}, "hello", {}
        )

    assert model.calls == 1
    assert no_backoff_wait == []


async def test_every_model_call_has_a_120_second_timeout() -> None:
    timeouts: list[Any] = []

    class Recording(FakeBedrockModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            settings = kwargs.get("model_settings")
            timeouts.append((settings.extra_args or {}).get("timeout"))
            return await super().get_response(*args, **kwargs)

    model = Recording()
    handler = create_bedrock_agent_cost_handler(
        "us", model_factory=lambda name, parameters: model
    )

    await handler(
        _config("Bedrock.anthropic.claude-haiku"),
        "Weather in Denver?",
        {"get_weather": lambda arguments: "sunny"},
    )

    assert timeouts == [120.0, 120.0]


async def test_a_row_that_runs_out_of_retries_is_tagged_provider_unavailable() -> None:
    from launchdarkly_ai_server.evaluations.api import LDApiClient
    from launchdarkly_ai_server.evaluations.runner import (
        PROVIDER_UNAVAILABLE_ERROR_CODE,
        EvaluationsRunner,
    )
    from launchdarkly_ai_server.evaluations.types import DatasetRow

    model = FlakyBedrockModel(
        litellm.ServiceUnavailableError(
            message="BedrockException - Bedrock is unable to process your request",
            **_BEDROCK,
        ),
        failing_calls={1, 2, 3, 4, 5},
    )
    handler = create_bedrock_agent_cost_handler(
        "us", model_factory=lambda name, parameters: model
    )
    runner = EvaluationsRunner(LDApiClient(api_key="unused"))

    (row,) = await runner._run_rows(
        [DatasetRow(row_index=0, input="Weather in Denver?")],
        handler,
        {**_config("Bedrock.anthropic.claude-haiku"), "tools": {}},
        {},
        1,
        evaluation_run_id="run-id",
    )

    assert model.calls == 4
    assert row["status"] == "ERROR"
    assert row["error"]["code"] == PROVIDER_UNAVAILABLE_ERROR_CODE
