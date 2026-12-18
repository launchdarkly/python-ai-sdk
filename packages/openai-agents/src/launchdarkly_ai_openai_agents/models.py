"""Model wrappers that report each failed model call of a code-defined run.

The Agents SDK tells an agent's hooks about a model call that succeeded
(``on_llm_end``) and nothing about one that failed. :class:`TrackedModel` sits between
the Runner and the real model, so it sees every attempt and every error, and reports
them to the run that made the call.

A call is matched to its run without tracing. The Runner gives ``on_llm_start`` and
the model the same input list object (``filtered.input``), so ``on_llm_start``
registers the run under that object's identity and the wrapper looks it up there.
Two concurrent runs never share an input list, so they never mix. A call nobody
registered, from an agent that was not resolved, passes through untouched.

The wrapper is applied to the copy :func:`resolve_openai_agent` returns. A
``RunConfig(model=...)`` override replaces the agent's model, so the Runner never calls
the copy's wrapper; :func:`wrap_model_provider` and :func:`wrap_model` wrap the
override the same way.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agents.models.interface import Model, ModelProvider

if TYPE_CHECKING:  # pragma: no cover
    from .code_defined import _ResolvedAgentHooks, _RunState

logger = logging.getLogger("launchdarkly_ai_openai_agents.models")

#: The Agents SDK's compatibility retry for a locked conversation, which runs with no
#: retry policy (``agents/run_internal/model_retry.py``, 0.18.1).
_CONVERSATION_LOCKED_RETRIES = 3


@dataclass(eq=False)
class _Call:
    """One model call of a tracked run: every attempt the Runner makes for one turn."""

    hooks: _ResolvedAgentHooks
    state: _RunState
    #: Held so the list's identity stays unique while the call is open.
    input: Any
    #: The agent, weakly, so an open call never keeps the copy alive.
    agent_ref: Any
    system_prompt: str | None
    #: Whether a wrapper saw an attempt. ``False`` at ``on_llm_end`` means the model
    #: that ran was not wrapped, as with an unwrapped ``RunConfig(model=...)``.
    seen: bool = False
    #: The policy attempt the next failure is evaluated as (the Runner's
    #: ``policy_attempt``), and the compatibility retries already taken.
    policy_attempt: int = 1
    locked_retries: int = 0
    #: The last failed attempt, while a retry may still follow it.
    pending: BaseException | None = None
    #: The model name of the attempt in flight, for the ``chat`` span.
    model_name: str | None = None
    streamed: bool = False

    @property
    def agent(self) -> Any:
        return self.agent_ref() if self.agent_ref is not None else None


#: Open calls, by the identity of their input list.
_calls: dict[int, _Call] = {}
#: Failed attempts whose retry decision is the retry policy's, by the error's identity.
_awaiting_policy: dict[int, tuple[_Call, BaseException, bool, Any]] = {}


def _register(call: _Call) -> None:
    _calls[id(call.input)] = call


def _unregister(call: _Call) -> None:
    if _calls.get(id(call.input)) is call:
        del _calls[id(call.input)]
    for key, (pending_call, _err, _stateful, _advice) in list(_awaiting_policy.items()):
        if pending_call is call:
            del _awaiting_policy[key]


def _lookup(input: Any) -> _Call | None:
    call = _calls.get(id(input))
    if call is None or call.input is not input:
        return None
    return call


def _is_conversation_locked(error: BaseException) -> bool:
    try:
        from openai import BadRequestError
    except ImportError:  # pragma: no cover - openai is a dependency of agents
        return False
    return (
        isinstance(error, BadRequestError)
        and getattr(error, "code", "") == "conversation_locked"
    )


def _keeps_locked_retry(retry: Any) -> bool:
    """Mirrors the Runner: the conversation-locked retry stays unless ``max_retries`` is
    explicitly 0 or less."""
    if retry is None:
        return True
    max_retries = getattr(retry, "max_retries", None)
    return max_retries is None or max_retries > 0


class _ObservedPolicy:
    """A retry policy that reports its decision, so the run fails as soon as the policy
    declines a retry. Installed on the copy's own ``ModelRetrySettings``; it returns
    exactly what the wrapped policy returns."""

    def __init__(self, policy: Any) -> None:
        self._policy = policy
        # The Runner reads capability markers off the policy object
        # (``_openai_agents_retries_*`` in 0.18.1), so they are carried over.
        for name in dir(policy):
            if name.startswith("_openai_agents_"):
                try:
                    setattr(self, name, getattr(policy, name))
                except Exception:  # pragma: no cover - defensive
                    pass

    async def __call__(self, context: Any) -> Any:
        value = self._policy(context)
        if asyncio.iscoroutine(value) or hasattr(value, "__await__"):
            value = await value
        try:
            _policy_decided(context, value)
        except Exception:
            logger.warning("Could not read a retry policy's decision", exc_info=True)
        return value


def _policy_decided(context: Any, value: Any) -> None:
    error = getattr(context, "error", None)
    entry = _awaiting_policy.pop(id(error), None)
    if entry is None:
        return
    call, err, stateful, advice = entry
    if err is not error:
        return
    retry = bool(getattr(value, "retry", value))
    if retry and stateful:
        # The Runner's replay veto for a stateful request (``_evaluate_retry``).
        approves = bool(getattr(value, "_approves_replay", False))
        safe = getattr(advice, "replay_safety", None) == "safe"
        if not approves and not safe:
            retry = False
    if not retry:
        call.hooks._model_call_failed(call, err)


def _attempt_failed(
    model: TrackedModel,
    call: _Call,
    error: BaseException,
    settings: Any,
    *,
    stream: bool,
    emitted_unsafe: bool,
    previous_response_id: Any,
    conversation_id: Any,
) -> None:
    """Marks one failed attempt on its ``chat`` span, then fails the run when no retry
    can follow, using the Runner's own retry rules (``get_response_with_retry`` and
    ``stream_response_with_retry`` in 0.18.1)."""
    call.hooks._attempt_failed(call, error)
    if not isinstance(error, Exception):
        # CancelledError, KeyboardInterrupt and the like are never retried. A
        # cancellation may come from the Runner itself, which cancels the model call
        # when a guardrail trips, so when the run's agent span is watched its end
        # reports the error the Runner raises; otherwise the run fails now.
        if (
            isinstance(error, asyncio.CancelledError)
            and call.state.agent_span is not None
        ):
            call.state.run.pending_error = error
            return
        call.hooks._model_call_failed(call, error)
        return
    retry = getattr(settings, "retry", None)
    if (
        _is_conversation_locked(error)
        and _keeps_locked_retry(retry)
        and call.locked_retries < _CONVERSATION_LOCKED_RETRIES
    ):
        call.locked_retries += 1
        call.pending = None
        return
    max_retries = max(getattr(retry, "max_retries", None) or 0, 0) if retry else 0
    policy = getattr(retry, "policy", None) if retry else None
    if call.policy_attempt > max_retries or policy is None:
        call.hooks._model_call_failed(call, error)
        return
    advice = None
    try:
        from agents.retry import ModelRetryAdviceRequest
        from agents.run_internal.model_retry import _normalize_retry_error

        advice = model.get_retry_advice(
            ModelRetryAdviceRequest(
                error=error,
                attempt=call.policy_attempt,
                stream=stream,
                previous_response_id=previous_response_id,
                conversation_id=conversation_id,
            )
        )
        normalized = _normalize_retry_error(error, advice)
        if (
            normalized.is_abort
            or emitted_unsafe
            or getattr(advice, "replay_safety", None) == "unsafe"
        ):
            call.hooks._model_call_failed(call, error)
            return
    except Exception:
        logger.debug("Could not evaluate the retry rules", exc_info=True)
    # The policy decides. An observed policy reports its decision; any other (one a
    # RunConfig sets) leaves the failure pending: a next attempt clears it, and the
    # run's end reports it with this error's type.
    call.pending = error
    call.state.run.pending_error = error
    if isinstance(policy, _ObservedPolicy):
        _awaiting_policy[id(error)] = (
            call,
            error,
            bool(previous_response_id or conversation_id),
            advice,
        )


def _attempt_started(
    model: TrackedModel, input: Any, *, streamed: bool
) -> _Call | None:
    call = _lookup(input)
    if call is None:
        return None
    try:
        if call.pending is not None:
            # A retry follows a failed attempt the policy decided on.
            call.pending = None
            call.policy_attempt += 1
            call.state.run.pending_error = None
        call.seen = True
        call.streamed = call.streamed or streamed
        call.model_name = model.model_name
        call.hooks._attempt_started(call)
    except Exception:
        logger.warning("Code-defined tracking failed at a model call", exc_info=True)
    return call


class TrackedModel(Model):
    """A model that reports each failed call of a code-defined run to LaunchDarkly.

    Delegates every call to the model it wraps. Pass a ``Model``, or a model name and
    the ``ModelProvider`` to resolve it with; a name is resolved on first use. With
    no provider, a name is resolved through the ``RunConfig.model_provider`` of the
    ``Runner`` call it runs in, as the Runner resolves a name, and through the Agents
    SDK's ``MultiProvider`` outside one. When
    *default_settings* is set, it is the implicit model settings the Runner would have
    applied for a model name (the GPT-5 defaults), and is applied under the Runner's
    settings on each call."""

    def __init__(
        self,
        model: Model | None = None,
        *,
        name: str | None = None,
        provider: ModelProvider | None = None,
        default_settings: Any = None,
    ) -> None:
        self._ld_model = model
        self._ld_name = name
        self._ld_provider = provider
        self._ld_default_settings = default_settings
        self._ld_default_provider: ModelProvider | None = None
        #: The model the name last resolved to, and the Runner's provider that
        #: resolved it, when no provider was given.
        self._ld_resolved: tuple[ModelProvider, Model] | None = None

    # ── delegation ──

    def _inner(self) -> Model:
        if self._ld_model is not None:
            return self._ld_model
        provider = self._ld_provider
        if provider is None:
            # No provider given: the name goes through the Runner's own
            # ``RunConfig.model_provider``, as the Runner resolves a model name, and
            # through the Agents SDK's default outside a Runner call.
            from .runner_spans import current_model_provider

            provider = current_model_provider()
            if isinstance(provider, TrackedModelProvider):
                # This model already reports its calls.
                provider = provider.wrapped
            if provider is None:
                provider = self._default_provider()
            return self._model_from(provider)
        self._ld_model = provider.get_model(self._ld_name)
        return self._ld_model

    def _default_provider(self) -> ModelProvider:
        if self._ld_default_provider is None:
            from agents.models.multi_provider import MultiProvider

            self._ld_default_provider = MultiProvider()
        return self._ld_default_provider

    def _model_from(self, provider: ModelProvider) -> Model:
        """The model *provider* resolves the name to, kept while runs use the same
        provider (a ``RunConfig()`` per run builds a new one each time)."""
        last = self._ld_resolved
        if last is not None and last[0] is provider:
            return last[1]
        model = provider.get_model(self._ld_name)
        self._ld_resolved = (provider, model)
        return model

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_ld_"):
            raise AttributeError(name)
        return getattr(self._inner(), name)

    @property
    def model(self) -> str | None:
        """The wrapped model's name, as the provider's own models expose it."""
        if self._ld_name:
            return self._ld_name
        name = getattr(self._inner(), "model", None)
        return name if isinstance(name, str) else None

    @property
    def model_name(self) -> str | None:
        return self.model

    @property
    def wrapped(self) -> Model:
        """The model this one delegates to."""
        return self._inner()

    def _settings(self, model_settings: Any) -> Any:
        defaults = self._ld_default_settings
        if defaults is None or model_settings is None:
            return model_settings
        try:
            return defaults.resolve(model_settings)
        except Exception:  # pragma: no cover - defensive
            return model_settings

    async def close(self) -> None:
        if self._ld_model is not None:
            await self._ld_model.close()
        if self._ld_resolved is not None:
            await self._ld_resolved[1].close()

    def get_retry_advice(self, request: Any) -> Any:
        return self._inner().get_retry_advice(request)

    async def get_response(
        self,
        system_instructions: Any,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        **kwargs: Any,
    ) -> Any:
        call = _attempt_started(self, input, streamed=False)
        try:
            return await self._inner().get_response(
                system_instructions,
                input,
                self._settings(model_settings),
                tools,
                output_schema,
                handoffs,
                tracing,
                **kwargs,
            )
        except BaseException as error:
            if call is not None:
                _report(
                    self,
                    call,
                    error,
                    model_settings,
                    stream=False,
                    emitted_unsafe=False,
                    kwargs=kwargs,
                )
            raise

    async def stream_response(
        self,
        system_instructions: Any,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        call = _attempt_started(self, input, streamed=True)
        emitted_unsafe = False
        try:
            async for event in self._inner().stream_response(
                system_instructions,
                input,
                self._settings(model_settings),
                tools,
                output_schema,
                handoffs,
                tracing,
                **kwargs,
            ):
                if getattr(event, "type", None) not in (
                    "response.created",
                    "response.in_progress",
                ):
                    emitted_unsafe = True
                yield event
        except GeneratorExit:
            # The Runner closed the stream: not a failure of the call.
            raise
        except BaseException as error:
            if call is not None:
                _report(
                    self,
                    call,
                    error,
                    model_settings,
                    stream=True,
                    emitted_unsafe=emitted_unsafe,
                    kwargs=kwargs,
                )
            raise


def _report(
    model: TrackedModel,
    call: _Call,
    error: BaseException,
    settings: Any,
    *,
    stream: bool,
    emitted_unsafe: bool,
    kwargs: dict[str, Any],
) -> None:
    try:
        _attempt_failed(
            model,
            call,
            error,
            settings,
            stream=stream,
            emitted_unsafe=emitted_unsafe,
            previous_response_id=kwargs.get("previous_response_id"),
            conversation_id=kwargs.get("conversation_id"),
        )
    except Exception:
        logger.warning("Code-defined tracking failed at a model error", exc_info=True)


class TrackedModelProvider(ModelProvider):
    """A ``ModelProvider`` whose models report each failed call of a code-defined run.

    Wraps every model *provider* returns in :class:`TrackedModel`. A model call that
    belongs to no code-defined run passes through untouched."""

    def __init__(self, provider: ModelProvider | None = None) -> None:
        if provider is None:
            from agents.models.multi_provider import MultiProvider

            provider = MultiProvider()
        self._provider = provider

    @property
    def wrapped(self) -> ModelProvider:
        """The provider this one delegates to."""
        return self._provider

    def get_model(self, model_name: str | None) -> Model:
        model = self._provider.get_model(model_name)
        if isinstance(model, TrackedModel):
            return model
        return TrackedModel(model, name=model_name)

    async def aclose(self) -> None:
        await self._provider.aclose()

    def __getattr__(self, name: str) -> Any:
        if name == "_provider":
            raise AttributeError(name)
        return getattr(self._provider, name)


def wrap_model_provider(provider: ModelProvider | None = None) -> ModelProvider:
    """Wraps *provider* (by default the Agents SDK's ``MultiProvider``) so that a
    ``RunConfig(model="...")`` override still reports each failed model call of a
    code-defined run: ``RunConfig(model="gpt-5", model_provider=wrap_model_provider())``.
    A copy from :func:`resolve_openai_agent` does not need it for its own model."""
    if isinstance(provider, TrackedModelProvider):
        return provider
    return TrackedModelProvider(provider)


def wrap_model(model: Model) -> Model:
    """Wraps *model* so that a ``RunConfig(model=<Model>)`` override still reports each
    failed model call of a code-defined run: ``RunConfig(model=wrap_model(my_model))``."""
    if isinstance(model, TrackedModel):
        return model
    return TrackedModel(model)
