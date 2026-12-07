"""The ``("Bedrock", "agent")`` handler that AI Config cost optimization uses."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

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
