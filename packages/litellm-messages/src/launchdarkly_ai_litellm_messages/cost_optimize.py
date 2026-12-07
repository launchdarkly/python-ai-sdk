"""Bedrock handler and smoke call used by AI Config cost optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from launchdarkly_ai_server import ProviderHandler, create_handler
from launchdarkly_ai_server.utils import bedrock_model_id

from .handler import Completion, create_litellm_messages_handler

_BEDROCK_KEY_PREFIX = "Bedrock."
_LITELLM_ROUTE = "bedrock/"


def bedrock_litellm_name(model_name: str, prefix: str | None) -> str:
    """Returns the LiteLLM Bedrock name for *model_name*.

    Strips a leading ``Bedrock.``, applies the inference-profile *prefix* and
    prepends ``bedrock/`` unless it is already there.
    """
    name = model_name.removeprefix(_BEDROCK_KEY_PREFIX).removeprefix(_LITELLM_ROUTE)
    return _LITELLM_ROUTE + bedrock_model_id(name, prefix)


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


async def smoke_call(handler: ProviderHandler, model_id: str) -> str | None:
    """Sends one tiny request. Returns ``None`` on success, else a one-line reason."""
    config = {
        "provider": {"name": "Bedrock"},
        "model": {"name": model_id, "parameters": {"max_tokens": 5}},
        "messages": [{"role": "user", "content": "Reply with ok"}],
    }
    try:
        await handler(config)
    except Exception as exc:  # any failure is reported, never raised
        lines = str(exc).splitlines()
        first = lines[0].strip() if lines else ""
        return f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return None
