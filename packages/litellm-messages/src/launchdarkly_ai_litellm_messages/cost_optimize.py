"""Bedrock handler used by AI Config cost optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from launchdarkly_ai_server import ProviderHandler, create_handler
from launchdarkly_ai_server.utils import bedrock_litellm_name

from .handler import Completion, create_litellm_messages_handler


def create_bedrock_cost_handler(
    prefix: str | None, *, completion: Completion | None = None
) -> ProviderHandler:
    """Creates a ``("Bedrock", "messages")`` handler that rewrites model names for LiteLLM."""
    inner = create_litellm_messages_handler(completion=completion)

    async def fn(
        config: Mapping[str, Any],
        user_input: Any = None,
        tool_handlers: Any = None,
        variables: Any = None,
        history: Any = None,
    ) -> Any:
        model = dict(config.get("model") or {})
        model["name"] = bedrock_litellm_name(str(model.get("name", "")), prefix)
        rewritten = {**config, "model": model}
        return await inner(rewritten, user_input, tool_handlers, variables, history)

    return create_handler(("Bedrock", "messages"), fn)
