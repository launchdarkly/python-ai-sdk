from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from launchdarkly_ai_litellm_messages.cost_optimize import create_bedrock_cost_handler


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
