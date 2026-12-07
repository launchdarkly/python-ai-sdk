"""Bedrock agent handler used by AI Config cost optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from launchdarkly_ai_server import ProviderHandler, create_handler
from launchdarkly_ai_server.utils import bedrock_litellm_name

from .handler import ModelFactory, create_litellm_agents_handler


def create_bedrock_agent_cost_handler(
    prefix: str | None, *, model_factory: ModelFactory | None = None
) -> ProviderHandler:
    """Creates a ``("Bedrock", "agent")`` handler that rewrites model names for LiteLLM.

    Pass it to ``EvaluationsModule.optimize_cost()`` for an agent-mode AI
    Config. *prefix* is the inference-profile prefix (``"us"``, ``"eu"``, ...),
    as ``inference_profile_prefix()`` returns it for an AWS Region.
    """
    inner = create_litellm_agents_handler(model_factory=model_factory)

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

    return create_handler(("Bedrock", "agent"), fn)
