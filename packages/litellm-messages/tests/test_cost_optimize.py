from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from launchdarkly_ai_litellm_messages.cost_optimize import (
    bedrock_litellm_name,
    create_bedrock_cost_handler,
    smoke_call,
)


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


@pytest.mark.parametrize(
    ("name", "prefix", "expected"),
    [
        ("amazon.nova-micro-v1:0", "us", "bedrock/us.amazon.nova-micro-v1:0"),
        (
            "Bedrock.anthropic.claude-haiku-4-5-20251001-v1:0",
            "us",
            "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        ),
        ("us.amazon.nova-micro-v1:0", "us", "bedrock/us.amazon.nova-micro-v1:0"),
        ("bedrock/amazon.nova-micro-v1:0", None, "bedrock/amazon.nova-micro-v1:0"),
    ],
)
def test_name_rewrite(name: str, prefix: str | None, expected: str) -> None:
    assert bedrock_litellm_name(name, prefix) == expected


async def test_handler_sends_rewritten_name_without_mutating_config() -> None:
    completion = RecordingCompletion()
    handler = create_bedrock_cost_handler("us", completion=completion)
    assert handler.provides_for == ("Bedrock", "messages")
    config = _config("Bedrock.amazon.nova-micro-v1:0")
    await handler(config, "question")
    assert completion.models == ["bedrock/us.amazon.nova-micro-v1:0"]
    assert config["model"]["name"] == "Bedrock.amazon.nova-micro-v1:0"


async def test_smoke_call_succeeds() -> None:
    completion = RecordingCompletion()
    handler = create_bedrock_cost_handler("us", completion=completion)
    assert await smoke_call(handler, "amazon.nova-micro-v1:0") is None
    assert completion.models == ["bedrock/us.amazon.nova-micro-v1:0"]


async def test_smoke_call_reports_failure_reason() -> None:
    async def failing(**_: Any) -> Any:
        raise RuntimeError("AccessDeniedException: no access\nsecret line")

    handler = create_bedrock_cost_handler("us", completion=failing)
    reason = await smoke_call(handler, "amazon.nova-micro-v1:0")
    assert reason is not None
    assert "AccessDeniedException" in reason
    assert "RuntimeError" in reason
    assert "\n" not in reason
    assert "secret line" not in reason
