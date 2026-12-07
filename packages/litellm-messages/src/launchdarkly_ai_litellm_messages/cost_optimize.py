"""Bedrock handler used by AI Config cost optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from launchdarkly_ai_server import ProviderHandler, create_handler
from launchdarkly_ai_server.provider_retry import (
    REQUEST_TIMEOUT_SECONDS,
    retry_transient,
)
from launchdarkly_ai_server.utils import bedrock_litellm_name

from .handler import Completion, create_litellm_messages_handler


def _retrying(completion: Completion | None) -> Completion:
    """*completion* with each model call retried on a transient provider error.

    Wrapping the completion, not the handler, retries one model turn: the tool
    calls of earlier turns are not run again.
    """
    if completion is None:
        from litellm import acompletion

        completion = acompletion
    base = completion

    async def call(**kwargs: Any) -> Any:
        # ``timeout`` is never forwarded from model.parameters, so this is the
        # only value the request carries.
        request = {**kwargs, "timeout": REQUEST_TIMEOUT_SECONDS}
        return await retry_transient(lambda: base(**request))

    return call


def create_bedrock_cost_handler(
    prefix: str | None, *, completion: Completion | None = None
) -> ProviderHandler:
    """Creates a ``("Bedrock", "messages")`` handler that rewrites model names for LiteLLM.

    Each model call has a 120-second timeout and is retried up to three times,
    with jittered exponential backoff, when Bedrock is unavailable, throttles,
    or the connection fails or times out, until 90 seconds have passed since
    its first attempt. Authentication, invalid-model and bad-request errors are
    not retried. LiteLLM's own retry loop is turned off, so there is one layer.
    """
    inner = create_litellm_messages_handler(
        completion=_retrying(completion), max_retries=0
    )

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
