"""Bedrock agent handler used by AI Config cost optimization."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any

from agents.model_settings import ModelSettings
from agents.models.interface import Model

from launchdarkly_ai_server import ProviderHandler, create_handler
from launchdarkly_ai_server.provider_retry import (
    REQUEST_TIMEOUT_SECONDS,
    retry_transient,
)
from launchdarkly_ai_server.utils import bedrock_litellm_name

from .handler import ModelFactory, _litellm_model, create_litellm_agents_handler

_TIMEOUT = ModelSettings(extra_args={"timeout": REQUEST_TIMEOUT_SECONDS})


class _RetryingModel(Model):
    """A model whose each ``get_response`` is retried on a transient provider error.

    The agent runner calls ``get_response`` once per turn and runs the tools
    between turns, so retrying here repeats one model call and never a tool.
    A stream is passed through unretried: its events may already have been
    consumed when it fails.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        # The runner passes model_settings by keyword. LitellmModel sends
        # extra_args to acompletion, so this bounds the request.
        settings = kwargs.get("model_settings")
        if isinstance(settings, ModelSettings):
            kwargs["model_settings"] = settings.resolve(_TIMEOUT)
        return await retry_transient(lambda: self._inner.get_response(*args, **kwargs))

    def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        stream: AsyncIterator[Any] = self._inner.stream_response(*args, **kwargs)
        return stream

    async def close(self) -> None:
        await self._inner.close()

    def get_retry_advice(self, request: Any) -> Any:
        return self._inner.get_retry_advice(request)


def create_bedrock_agent_cost_handler(
    prefix: str | None, *, model_factory: ModelFactory | None = None
) -> ProviderHandler:
    """Creates a ``("Bedrock", "agent")`` handler that rewrites model names for LiteLLM.

    Pass it to ``EvaluationsModule.optimize_cost()`` for an agent-mode AI
    Config. *prefix* is the inference-profile prefix (``"us"``, ``"eu"``, ...),
    as ``inference_profile_prefix()`` returns it for an AWS Region.

    Each model call in the tool loop has a 120-second timeout and is retried
    up to three times, with jittered exponential backoff, when Bedrock is
    unavailable, throttles, or the connection fails or times out, until 90
    seconds have passed since its first attempt. Tools are not re-run.
    Authentication, invalid-model and bad-request errors are not retried.
    """
    base_factory = model_factory or (lambda name, _parameters: _litellm_model(name))

    def retrying_factory(name: str, parameters: dict[str, Any]) -> Any:
        return _RetryingModel(base_factory(name, parameters))

    inner = create_litellm_agents_handler(model_factory=retrying_factory)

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
