"""``resolve_openai_agent``: a code-defined OpenAI Agents ``Agent``, resolved against an
AI Config.

The application passes the agent it already has and runs it with its own ``Runner``.
The returned copy carries agent hooks that track each run through the seams the
handler's ``_SpanningHooks`` already uses: ``on_llm_start`` / ``on_llm_end`` per model
turn and ``on_tool_start`` / ``on_tool_end`` per tool call. A run starts at
``on_start`` (or the first ``on_llm_start``) and succeeds at ``on_end`` (after the
copy's output guardrails pass) or at a handoff away from the copy.

The Agents SDK reports no failure to an agent's hooks, so the copy also carries
observers on the seams where failures happen, and each reports its failure to the run
at once, as ``$ld:ai:generation:error`` with an exact ``error.type``:

* its model is a :class:`~launchdarkly_ai_openai_agents.models.TrackedModel`, which
  sees every failed model call and fails the run when no retry follows;
* its function tools report an error their failure function answered (the tool span
  ends ERROR with ``tool_error`` and the run goes on) and an error that escapes (the
  run fails);
* its input and output guardrails report a tripwire.

* the Runner's own agent span, which it finishes in a ``finally`` with or without
  tracing, gives the run's end and the error the Runner raises (``runner_spans``).

A run that never reaches that end (one paused for approval and dropped) is reported
when its context is released, and at the latest by the core's end-of-run fallback.
"""

from __future__ import annotations

import asyncio
import copy as copy_module
import dataclasses
import inspect
import logging
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agents.models.interface import ModelProvider

from launchdarkly_ai_server import (
    JudgeTask,
    LDContext,
    NativeTool,
    ProviderHandler,
    ShadowTask,
    report_usage,
    set_input_content_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    tool_result_string,
)
from launchdarkly_ai_server.code_defined import (
    CANCELLED,
    TOOL_ERROR,
    _cannot_run,
    _CannotRun,
    _check_drift,
    _log_once,
    _mark_error,
    _options,
    _resolve,
    _Run,
    _sdk_failed,
    _Tracker,
    _tracker_for,
)

from . import runner_spans
from ._version import PACKAGE_NAME, __version__
from .handler import _create_openai_agents_handler, _stringify_output
from .mapping import _variation_changes
from .models import (
    TrackedModel,
    _Call,
    _ObservedPolicy,
    _register,
    _unregister,
)
from .spans import (
    PROVIDER,
    TRACER_NAME,
    _attr,
    _text_of_content_blocks,
    derive_finish_reason,
    fail_span,
    finish_model_span,
    start_model_span,
    start_tool_span,
    succeed_span,
    to_request_span_messages,
    to_response_span_messages,
    to_span_usage,
    to_tool_definitions,
    tool_arguments,
)

try:
    from agents.lifecycle import AgentHooksBase as _AgentHooksBase
except ImportError:  # pragma: no cover - `agents` is a hard dependency of this package
    _AgentHooksBase = object  # type: ignore[assignment,misc]

logger = logging.getLogger("launchdarkly_ai_openai_agents.code_defined")


async def resolve_openai_agent(
    agent: Any,
    *,
    key: str,
    context: LDContext,
    linked_variation: str,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    variables: Mapping[str, Any] | None = None,
    handlers: Sequence[ProviderHandler] | None = None,
    skip_judges: bool = False,
    on_judge_task: Callable[[JudgeTask], Any] | None = None,
    skip_shadows: bool = False,
    on_shadow_task: Callable[[ShadowTask], Any] | None = None,
    shadow_timeout_seconds: float = 30.0,
    capture_content: bool | None = None,
    run_timeout_seconds: float = 600.0,
    model_provider: ModelProvider | None = None,
) -> Any:
    """Resolves the code's OpenAI Agents *agent* against AI Config *key*.

    The code's agent is the default, and LaunchDarkly decides per request:

    * **The linked variation, code-owned** (its key equals *linked_variation* and its
      ``_ldMeta.managedInCode`` is not ``false``): a copy with the code's content
      unchanged, tracked under that variation.
    * **The linked variation, LaunchDarkly-owned** (``managedInCode: false``, as after
      ``ldcli sync prompts detach``): mapped exactly like another variation.
    * **Another variation**: a copy with that variation's instructions (rendered with
      *variables* and ``ldContext``), model, model settings and tool selection.
    * **Off, missing, unreachable, invalid, or a variation the agent cannot run**: the
      code's own *agent*, untracked.

    Run the returned agent with your own ``Runner``. Each run is tracked as one AI run,
    and the variation's judges, then its sampled shadows, run in the background after a
    run succeeds. *handlers* add providers for judges and shadows; this package's own
    handler is always available. With ``skip_judges=True`` / ``skip_shadows=True`` each
    task goes to *on_judge_task* / *on_shadow_task* instead.

    *tool_handlers* implements a variation tool the agent does not have.

    **Errors.** The copy's model is wrapped, so every failed model call reaches
    LaunchDarkly at once: its ``chat`` span ends ERROR with ``error.type`` set to the
    exception's class (and ``http.response.status_code`` when it has one), and when no
    retry follows, under the model settings' ``retry``, the run ends as
    ``$ld:ai:generation:error``. A cancelled call ends the run with ``error.type``
    ``cancelled``. A tool error the tool's failure function answers ends that tool's
    span ERROR with ``tool_error`` and the run goes on; a tool error that escapes, and
    a tripwire of the agent's own input or output guardrails, fail the run. A run whose
    output guardrails trip is never counted as a success. The run's end is read where
    the Runner finishes its own agent span, with or without tracing, so max turns
    (``MaxTurnsExceeded``), an error in the app's hooks, a ``RunConfig`` guardrail
    tripwire and a cancellation are reported with the error the Runner raises. A run
    that pauses for a tool approval and is never resumed ends as ``run_unfinished``
    once *run_timeout_seconds* pass with no signal from the run and no model or tool
    call in flight, when the agent is released, at ``shutdown()``, or at process
    exit.

    *model_provider* resolves the agent's model name: the copy carries a ``Model``
    object, and the Runner does not pass a model object through its own provider.
    Without it, the name resolves through the ``RunConfig.model_provider`` of the
    ``Runner`` call the copy runs in, as the Runner would resolve it, and through the
    Agents SDK's ``MultiProvider`` when that call has no ``RunConfig``. An agent with
    no model gets the provider's default model. The implicit GPT-5 model settings the
    Runner applies for a model name are applied the same way. A ``RunConfig(model=...)``
    override bypasses the agent's model; wrap it with ``wrap_model_provider()`` or
    ``wrap_model()`` to keep its errors exact.

    The agent passed in is never mutated. Never raises for a LaunchDarkly condition;
    raises ``ValueError`` for an empty *linked_variation* or a skip flag without its
    callback.
    """
    report_usage("openai-agents.resolveOpenAIAgent", PACKAGE_NAME, __version__)
    options = _options(
        linked_variation=linked_variation,
        variables=variables,
        handlers=handlers,
        skip_judges=skip_judges,
        on_judge_task=on_judge_task,
        skip_shadows=skip_shadows,
        on_shadow_task=on_shadow_task,
        shadow_timeout_seconds=shadow_timeout_seconds,
        capture_content=capture_content,
        run_timeout_seconds=run_timeout_seconds,
        # This package's own handler always runs its deferred shadows.
        own_handler=True,
    )
    resolution = await _resolve(key, context, linked_variation, options)
    if not resolution.tracked:
        return agent
    try:
        if resolution.source == "linked":
            code_model = _code_model_name(agent.model)
            resolution = _check_drift(resolution, agent.instructions, code_model)
            changes: dict[str, Any] = {}
        else:
            changes = _variation_changes(
                agent,
                resolution.config or {},
                resolution.render_variables(),
                tool_handlers or {},
                config_key=key,
                variation_key=resolution.variation_key,
            )
    except _CannotRun as err:
        _cannot_run(resolution, str(err))
        return agent
    except Exception as err:
        _sdk_failed(resolution, err)
        return agent

    try:
        instructions = changes.get("instructions", agent.instructions)
        tools = changes.get("tools", agent.tools) or []
        tracker = _tracker_for(
            resolution,
            tracer_name=TRACER_NAME,
            provider=PROVIDER,
            own_handler=_create_openai_agents_handler(capture_content=capture_content),
            tools_available=[
                str(_attr(t, "name"))
                for t in tools
                if _attr(t, "on_invoke_tool") is not None
            ],
            system_prompt=instructions if isinstance(instructions, str) else None,
            # Every model and tool call's end is seen, so an open one is in flight
            # and the run timer waits for it.
            pause_while_open=True,
        )
        runner_spans.install()
        hooks = _ResolvedAgentHooks(tracker, agent.hooks)
        copy = _instrument(agent.clone(**changes, hooks=hooks), hooks, model_provider)
        hooks.bind(copy)
        weakref.finalize(copy, tracker.release)
        return copy
    except Exception as err:
        _sdk_failed(resolution, err)
        return agent


# ─── Instrumenting the copy ──────────────────────────────────────────────────


def _code_model_name(model: Any) -> str | None:
    """The name of the code agent's model: the name itself, or a ``Model``
    object's ``model`` (or ``model_name``), as the Agents SDK's own models and a
    copy's ``TrackedModel`` expose it. ``None`` when neither is a name."""
    if isinstance(model, str):
        return model
    for attribute in ("model", "model_name"):
        try:
            value = getattr(model, attribute, None)
        except Exception:
            value = None
        if isinstance(value, str) and value.strip():
            return value
    return None


def _implicit_settings(model: Any) -> Any:
    """The model settings the Runner applies implicitly for *model*, a name or ``None``
    (``agents/run_internal/turn_preparation.py``, 0.18.1)."""
    from agents.models.default_models import get_default_model_settings

    return get_default_model_settings(model if isinstance(model, str) else None)


def _instrument(copy: Any, hooks: _ResolvedAgentHooks, model_provider: Any) -> Any:
    """The copy with its model, function tools and guardrails observed, so each of
    their failures reaches the run. Every observer delegates, and changes nothing the
    Runner or the model sees."""
    from agents import ModelSettings
    from agents.models.interface import Model

    model = copy.model
    settings = copy.model_settings
    if isinstance(model, Model):
        tracked: Any = model if isinstance(model, TrackedModel) else TrackedModel(model)
    else:
        implicit = _implicit_settings(model)
        defaults = None
        if settings == implicit:
            # The Runner applies a name's implicit settings only to a name. The copy
            # carries a Model, so they are applied by the wrapper instead, and a
            # ``RunConfig(model="...")`` override still gets its own name's defaults.
            if implicit != ModelSettings():
                defaults = implicit
            settings = ModelSettings()
        tracked = TrackedModel(
            name=model if isinstance(model, str) else None,
            provider=model_provider,
            default_settings=defaults,
        )
    retry: Any = getattr(settings, "retry", None)
    policy = getattr(retry, "policy", None)
    if (
        retry is not None
        and policy is not None
        and not isinstance(policy, _ObservedPolicy)
    ):
        settings = dataclasses.replace(
            settings, retry=dataclasses.replace(retry, policy=_ObservedPolicy(policy))
        )
    return copy.clone(
        model=tracked,
        model_settings=settings,
        tools=[_observe_tool(t, hooks) for t in copy.tools or []],
        input_guardrails=[
            _observe_guardrail(g, hooks, output=False)
            for g in copy.input_guardrails or []
        ],
        output_guardrails=[
            _observe_guardrail(g, hooks, output=True)
            for g in copy.output_guardrails or []
        ],
    )


def _tool_error_type(error: BaseException) -> str:
    """The ``error.type`` of a failed tool call: ``cancelled`` for a cancellation the
    tool raised, else ``tool_error``. The Runner answers a tool's cancellation
    through the failure function, which gets it wrapped with the original on
    ``cancelled_error`` (Agents SDK 0.18)."""
    cancelled = isinstance(error, asyncio.CancelledError) or isinstance(
        getattr(error, "cancelled_error", None), asyncio.CancelledError
    )
    return CANCELLED if cancelled else TOOL_ERROR


def _observe_tool(tool: Any, hooks: _ResolvedAgentHooks) -> Any:
    """A copy of a ``FunctionTool`` that reports its errors: one its failure function
    answers (the run goes on), and one that escapes (the run fails). Any other tool is
    returned as is."""
    try:
        from agents import FunctionTool
        from agents.tool import resolve_function_tool_failure_error_function
    except ImportError:  # pragma: no cover - defensive
        return tool
    if not isinstance(tool, FunctionTool):
        return tool
    try:
        observed = copy_module.copy(tool)
        answer = resolve_function_tool_failure_error_function(tool)
        if answer is not None:

            def failure_error_function(ctx: Any, error: Exception) -> Any:
                hooks._tool_error_answered(ctx, error)
                return answer(ctx, error)

            observed._failure_error_function = failure_error_function
            observed._use_default_failure_error_function = False
        invoke = observed.on_invoke_tool

        async def on_invoke_tool(ctx: Any, arguments: str) -> Any:
            try:
                return await invoke(ctx, arguments)
            except Exception as error:
                hooks._tool_raised(ctx, error)
                raise
            except asyncio.CancelledError as error:
                # A tool timeout cancels the call too, and the run goes on, so this is
                # only noted: the run's release reports it if nothing follows.
                hooks._note_pending(ctx, error)
                raise

        observed.on_invoke_tool = on_invoke_tool
        return observed
    except Exception:
        logger.warning("Could not observe tool %r", _attr(tool, "name"), exc_info=True)
        return tool


#: The ``error.type`` of a guardrail tripwire, the class the Runner raises.
_TRIPWIRE = {
    False: "InputGuardrailTripwireTriggered",
    True: "OutputGuardrailTripwireTriggered",
}


def _observe_guardrail(
    guardrail: Any, hooks: _ResolvedAgentHooks, *, output: bool
) -> Any:
    """A copy of an input or output guardrail that reports its tripwire, and its error."""
    try:
        function = guardrail.guardrail_function
        name = guardrail.get_name()

        async def guardrail_function(context: Any, agent: Any, value: Any) -> Any:
            try:
                result = function(context, agent, value)
                if inspect.isawaitable(result):
                    result = await result
            except asyncio.CancelledError as error:
                # Either another guardrail tripped (the Runner cancels the rest) or
                # the caller cancelled the run. Only noted: the run's end tells them
                # apart, with the error the Runner raises (``runner_spans``), and a
                # fallback end reports it as ``cancelled``.
                hooks._note_pending(context, error)
                raise
            except Exception as error:
                hooks._guardrail_failed(context, error, None, name, output=output)
                raise
            if getattr(result, "tripwire_triggered", False):
                hooks._guardrail_failed(
                    context, None, _TRIPWIRE[output], name, output=output
                )
            elif output:
                hooks._output_guardrail_passed(context)
            return result

        return dataclasses.replace(
            guardrail, guardrail_function=guardrail_function, name=name
        )
    except Exception:
        logger.warning("Could not observe a guardrail", exc_info=True)
        return guardrail


# ─── Runs ────────────────────────────────────────────────────────────────────


class _RunState:
    """One run of the copy, keyed by the Runner's run."""

    def __init__(self, run: _Run, usage_key: Any) -> None:
        self.run = run
        #: The run's key, weakly: its release reports a run that never ended.
        self.usage_key = _weak(usage_key)
        self.key_id = id(usage_key)
        self.last_output: str | None = None
        self.model_span_key = 0
        #: Whether the current ``chat`` span is open; a failed attempt closes it.
        self.chat_open = False
        #: The model call in flight, at most one per run.
        self.call: _Call | None = None
        #: Tool errors a failure function answered, by tool call id.
        self.tool_errors: dict[str, BaseException] = {}
        #: The output, while the copy's output guardrails decide whether it stands.
        self.pending_output: Any = None
        self.guardrails_left = 0
        self.watching_task = False
        #: The Runner's agent span for this run, whose finish ends the run
        #: (``runner_spans``), and what the Runner set on it.
        self.agent_span: Any = None
        self.task_span: Any = None
        self.handed_off = False
        #: Whether the run is inside a wrapped ``Runner.run`` call, whose end
        #: releases its judges and shadows (``runner_spans``).
        self.scoped = False
        self.span_error_type: str | None = None
        self.span_error_message: str | None = None
        #: ``on_end`` fired; the run succeeds when the agent span finishes cleanly.
        self.success_pending = False


def _weak(obj: Any) -> Any:
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


def _turn_model(agent: Any, fallback: str) -> str:
    model = getattr(agent, "model", None)
    if isinstance(model, str) and model:
        return model
    name = getattr(model, "model", None)
    return name if isinstance(name, str) and name else fallback


def _canonical_input(
    input_items: Any,
) -> tuple[str | None, list[dict[str, Any]]]:
    """A model turn's input as the user input and earlier history the judges and
    shadows read."""
    if isinstance(input_items, str):
        return input_items, []
    turns: list[dict[str, Any]] = []
    for item in input_items if isinstance(input_items, list) else []:
        role = _attr(item, "role")
        if role not in ("user", "assistant"):
            continue
        text = _text_of_content_blocks(_attr(item, "content"))
        if text:
            turns.append({"role": role, "content": text})
    if turns and turns[-1]["role"] == "user":
        return str(turns[-1]["content"]), turns[:-1]
    return None, turns


class _ResolvedAgentHooks(_AgentHooksBase):
    """The copy's agent hooks, and the receiver of every observer's report. Each
    callback calls the user's own agent hooks first, then tracks. A tracking failure is
    logged and never reaches the Runner."""

    def __init__(self, tracker: _Tracker, user_hooks: Any) -> None:
        self._tracker = tracker
        self._user = user_hooks
        self._runs: dict[int, _RunState] = {}
        self._copy: weakref.ReferenceType[Any] | None = None
        self._output_guardrails = 0

    def bind(self, copy: Any) -> None:
        self._copy = weakref.ref(copy)
        self._output_guardrails = len(getattr(copy, "output_guardrails", None) or [])

    @property
    def _config(self) -> dict[str, Any]:
        return self._tracker.resolution.config or {}

    @staticmethod
    def _key_of(context: Any) -> Any:
        """The run a hook call belongs to. Every hook context of one ``Runner`` run
        shares the run's ``usage`` object, so its identity is the run's."""
        usage = getattr(context, "usage", None)
        return usage if usage is not None else context

    def _state(self, context: Any, *, start: bool) -> _RunState | None:
        key = self._key_of(context)
        state = self._runs.get(id(key))
        if state is not None and state.run.ended:
            # Ended already; a later signal starts nothing.
            self._drop(state)
            return None
        if state is None and start:
            run = self._tracker.start_run()
            if run is None:
                return None
            state = _RunState(run, key)
            self._runs[id(key)] = state
            # Judges and shadows wait for the ``Runner.run`` call this run is in.
            state.scoped = runner_spans.join_call(run)
            try:
                # The Runner drops the run's context when the run ends, also when it
                # raises. A run still open then failed in a way no observer saw.
                weakref.finalize(key, self._released, id(key))
            except TypeError:
                pass
        return state

    def _drop(self, state: _RunState) -> None:
        runner_spans.unwatch(state)
        if self._runs.get(state.key_id) is state:
            del self._runs[state.key_id]
        if state.call is not None:
            _unregister(state.call)
            state.call = None

    def _end(self, context: Any) -> _RunState | None:
        state = self._runs.get(id(self._key_of(context)))
        if state is not None:
            self._drop(state)
        return state

    def _fail(
        self,
        state: _RunState,
        error: BaseException | None = None,
        *,
        error_type: str | None = None,
        message: str | None = None,
    ) -> None:
        self._drop(state)
        state.run.fail(error, error_type=error_type, message=message)

    def _released(self, key_id: int) -> None:
        """The run's context was released with the run still open."""
        try:
            state = self._runs.get(key_id)
            if state is None or state.run.ended:
                return
            self._drop(state)
            # Reports the run's pending error, if any, with its own type.
            state.run.unfinished()
        except Exception:
            logger.warning("Code-defined tracking failed at a run's end", exc_info=True)

    def _watch_span(self, state: _RunState) -> None:
        copy = self._copy() if self._copy is not None else None
        name = getattr(copy, "name", None)
        if isinstance(name, str):
            runner_spans.watch(self, state, name)

    def _agent_span_finished(
        self, state: _RunState, error: BaseException | None
    ) -> None:
        """The Runner finished the run's agent span: the run is over. *error* is the
        error the Runner is raising, if any."""
        if state.run.ended:
            self._drop(state)
            return
        if error is not None:
            state.guardrails_left = 0
            self._fail(state, error)
        elif state.success_pending:
            self._drop(state)
            state.run.succeed(_stringify_output(state.pending_output))
        elif state.span_error_type is not None:
            self._fail(
                state,
                error_type=state.span_error_type,
                message=state.span_error_message,
            )
        # Otherwise the run paused (an approval interruption): the fallback ends it
        # if it is never resumed.

    # ── chat spans ──

    def _open_chat(
        self, state: _RunState, agent: Any, system_prompt: Any, input_items: Any
    ) -> Any:
        run = state.run
        turn_config = {"model": {"name": _turn_model(agent, "")}}
        span = start_model_span(turn_config, run.parent)
        state.model_span_key += 1
        state.chat_open = True
        run.open_child(f"chat:{state.model_span_key}", span)
        if run.capture:
            set_input_content_attributes(
                span,
                True,
                system_instructions=system_prompt,
                messages=to_request_span_messages(input_items),
                tool_definitions=to_tool_definitions(getattr(agent, "tools", []) or []),
            )
        return span

    def _chat_span(self, state: _RunState) -> Any:
        return state.run._children.get(f"chat:{state.model_span_key}")

    # ── model-call reports (from models.TrackedModel) ──

    def _attempt_started(self, call: _Call) -> None:
        state = call.state
        if state.run.ended:
            return
        if not state.chat_open:
            # A retry after a failed attempt: each attempt has its own span.
            self._open_chat(state, call.agent, call.system_prompt, call.input)
        span = self._chat_span(state)
        if span is not None and call.model_name:
            span.set_attribute("gen_ai.request.model", call.model_name)
        if call.streamed and not state.watching_task:
            self._watch_task(state)

    def _attempt_failed(self, call: _Call, error: BaseException) -> None:
        state = call.state
        if state.run.ended or not state.chat_open:
            return
        state.chat_open = False
        span = state.run.close_child(f"chat:{state.model_span_key}")
        _mark_error(span, error)

    def _model_call_failed(self, call: _Call, error: BaseException) -> None:
        """No retry follows: the run ends with *error*."""
        state = call.state
        if state.run.ended:
            _unregister(call)
            return
        self._fail(state, error)

    def _watch_task(self, state: _RunState) -> None:
        """A streamed run runs in its own task. Its end reports any failure no observer
        saw: with the error the task raised, ``cancelled`` when it was cancelled, or
        ``run_unfinished`` when it stopped without a success signal (max turns, whose
        error the Runner raises only to the consumer)."""
        try:
            task = asyncio.current_task()
        except RuntimeError:
            return
        if task is None:
            return
        state.watching_task = True
        ref = weakref.ref(state)

        def done(finished: asyncio.Task[Any]) -> None:
            watched = ref()
            if watched is None or watched.run.ended or watched.guardrails_left:
                return
            try:
                if finished.cancelled():
                    self._fail(watched, asyncio.CancelledError())
                    return
                error = finished.exception()
                if error is not None:
                    self._fail(watched, error)
                    return
                # The task ended without an error and without a success signal: the
                # Runner stopped the run, as at max turns, and the consumer raises.
                self._drop(watched)
                watched.run.unfinished()
            except Exception:
                logger.warning(
                    "Code-defined tracking failed at a run's end", exc_info=True
                )

        task.add_done_callback(done)

    # ── tool reports ──

    def _tool_error_answered(self, ctx: Any, error: BaseException) -> None:
        try:
            state = self._state(ctx, start=False)
            if state is None:
                return
            state.tool_errors[self._call_id(ctx, None)] = error
        except Exception:
            logger.warning(
                "Code-defined tracking failed at a tool error", exc_info=True
            )

    def _tool_raised(self, ctx: Any, error: BaseException) -> None:
        try:
            state = self._state(ctx, start=False)
            if state is None:
                return
            call_id = self._call_id(ctx, None)
            run = state.run
            run.tool_finished(call_id, error=str(error) or type(error).__name__)
            _mark_error(
                run.close_child(f"tool:{call_id}"), error, error_type=TOOL_ERROR
            )
            # An escaping tool error fails the run (the Runner raises it as a UserError).
            self._fail(state, error)
        except Exception:
            logger.warning(
                "Code-defined tracking failed at a tool error", exc_info=True
            )

    def _note_pending(self, ctx: Any, error: BaseException) -> None:
        """Notes an error the run may have ended with, for its end to report."""
        try:
            state = self._state(ctx, start=False)
            if state is not None:
                state.run.pending_error = error
        except Exception:
            logger.warning("Code-defined tracking failed at a tool", exc_info=True)

    # ── guardrail reports ──

    def _guardrail_failed(
        self,
        context: Any,
        error: BaseException | None,
        error_type: str | None,
        name: str,
        *,
        output: bool,
        start: bool = True,
    ) -> None:
        try:
            state = self._state(context, start=start and not output)
            if state is None:
                return
            message = f"Guardrail {name} triggered tripwire" if error is None else None
            state.guardrails_left = 0
            self._fail(state, error, error_type=error_type, message=message)
        except Exception:
            logger.warning("Code-defined tracking failed at a guardrail", exc_info=True)

    def _output_guardrail_passed(self, context: Any) -> None:
        try:
            state = self._state(context, start=False)
            if state is None or state.guardrails_left <= 0:
                return
            state.guardrails_left -= 1
            if state.guardrails_left == 0:
                self._drop(state)
                state.run.succeed(_stringify_output(state.pending_output))
        except Exception:
            logger.warning("Code-defined tracking failed at a guardrail", exc_info=True)

    # ── hooks ──

    async def on_start(self, context: Any, agent: Any) -> None:
        if self._user is not None:
            await self._user.on_start(context, agent)
        try:
            state = self._state(context, start=True)
            if state is not None:
                self._watch_span(state)
        except Exception:
            logger.warning("Code-defined tracking failed in on_start", exc_info=True)

    async def on_llm_start(
        self, context: Any, agent: Any, system_prompt: str | None, input_items: Any
    ) -> None:
        if self._user is not None:
            await self._user.on_llm_start(context, agent, system_prompt, input_items)
        try:
            state = self._state(context, start=True)
            if state is None:
                return
            self._watch_span(state)
            run = state.run
            run.pending_error = None
            user_input, history = _canonical_input(input_items)
            run.set_input(user_input, history, system_prompt)
            self._open_chat(state, agent, system_prompt, input_items)
            if state.call is not None:
                _unregister(state.call)
            # The Runner hands the model this same list object, which is how the
            # copy's model finds this run.
            state.call = _Call(
                hooks=self,
                state=state,
                input=input_items,
                agent_ref=_weak(agent),
                system_prompt=system_prompt,
            )
            if isinstance(input_items, list):
                _register(state.call)
        except Exception:
            logger.warning(
                "Code-defined tracking failed in on_llm_start", exc_info=True
            )

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        if self._user is not None:
            await self._user.on_llm_end(context, agent, response)
        try:
            state = self._state(context, start=False)
            if state is None:
                return
            run = state.run
            call = state.call
            model = _turn_model(agent, "")
            if call is not None:
                _unregister(call)
                state.call = None
                if call.model_name:
                    model = call.model_name
                elif isinstance(call.input, list) and not call.seen:
                    _log_once(
                        logging.DEBUG,
                        (self._tracker.resolution.config_key, "model_override"),
                        "A model call of AI Config %r ran on a model the SDK did not "
                        "wrap, such as a RunConfig(model=...) override; wrap it with "
                        "wrap_model_provider() or wrap_model() to report its errors",
                        self._tracker.resolution.config_key,
                    )
            output = getattr(response, "output", None) or []
            finish_reason = derive_finish_reason(output)
            usage = to_span_usage(getattr(response, "usage", None))
            run.add_usage(usage)
            text = "".join(
                _text_of_content_blocks(_attr(item, "content"))
                for item in output
                if _attr(item, "type") == "message"
            )
            if text:
                state.last_output = text
            if not state.chat_open:
                return
            state.chat_open = False
            span = run.close_child(f"chat:{state.model_span_key}")
            if span is None:
                return
            if run.capture:
                set_output_content_attributes(
                    span, True, to_response_span_messages(output, finish_reason)
                )
            finish_model_span(span, {"model": {"name": model}}, usage, finish_reason)
        except Exception:
            logger.warning("Code-defined tracking failed in on_llm_end", exc_info=True)

    @staticmethod
    def _call_id(context: Any, tool: Any) -> str:
        return str(
            getattr(context, "tool_call_id", None)
            or getattr(tool, "name", None)
            or getattr(context, "tool_name", None)
            or "tool"
        )

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        if self._user is not None:
            await self._user.on_tool_start(context, agent, tool)
        try:
            state = self._state(context, start=False)
            if state is None:
                return
            run = state.run
            call_id = self._call_id(context, tool)
            name = str(
                getattr(context, "tool_name", None) or getattr(tool, "name", "tool")
            )
            args = tool_arguments(getattr(context, "tool_arguments", None))
            span = start_tool_span(name, call_id, run.parent)
            run.open_child(f"tool:{call_id}", span)
            run.tool_called(call_id, name, args)
            if args is not None:
                set_tool_call_content_attributes(span, run.capture, arguments=args)
        except Exception:
            logger.warning(
                "Code-defined tracking failed in on_tool_start", exc_info=True
            )

    async def on_tool_end(
        self, context: Any, agent: Any, tool: Any, result: Any
    ) -> None:
        if self._user is not None:
            await self._user.on_tool_end(context, agent, tool, result)
        try:
            state = self._state(context, start=False)
            if state is None:
                return
            run = state.run
            call_id = self._call_id(context, tool)
            error = state.tool_errors.pop(call_id, None)
            if error is not None:
                # The failure function answered the model, so the run goes on, but
                # the call failed: ERROR with ``tool_error`` and no result, or
                # ``cancelled`` for a tool that raised a cancellation.
                run.tool_finished(call_id, error=str(error) or type(error).__name__)
                _mark_error(
                    run.close_child(f"tool:{call_id}"),
                    error,
                    error_type=_tool_error_type(error),
                )
                return
            run.tool_finished(call_id, result=tool_result_string(result))
            span = run.close_child(f"tool:{call_id}")
            if span is None:
                return
            try:
                set_tool_call_content_attributes(span, run.capture, result=result)
                succeed_span(span)
            except Exception as exc:
                fail_span(span, exc)
                raise
        except Exception:
            logger.warning("Code-defined tracking failed in on_tool_end", exc_info=True)

    async def on_end(self, context: Any, agent: Any, output: Any) -> None:
        if self._user is not None:
            await self._user.on_end(context, agent, output)
        try:
            state = self._state(context, start=False)
            if state is not None and state.agent_span is not None:
                # The Runner runs output guardrails, its own included, after this
                # hook, and a tripwire fails the run. The run succeeds when its agent
                # span finishes with no error (``runner_spans``).
                state.pending_output = output
                state.success_pending = True
                return
            if self._output_guardrails:
                # No agent span to wait for: the last of the copy's own guardrails
                # to pass ends the run as a success.
                if state is not None:
                    state.pending_output = output
                    state.guardrails_left = self._output_guardrails
                return
            state = self._end(context)
            if state is not None:
                state.run.succeed(_stringify_output(output))
        except Exception:
            logger.warning("Code-defined tracking failed in on_end", exc_info=True)

    async def on_handoff(self, context: Any, agent: Any, source: Any) -> None:
        if self._user is not None:
            await self._user.on_handoff(context, agent, source)
        try:
            copy = self._copy() if self._copy is not None else None
            # The Runner calls the handing-off agent's hooks with ``source`` set to it.
            # A handoff away from the copy ends its run; a later entry is a new run.
            if copy is None or source is not copy:
                return
            state = self._end(context)
            if state is not None:
                # The Runner goes on with another agent, so the agent span's finish is
                # not the run's end.
                state.handed_off = True
                # The copy's run ends at the handoff with no final output of its
                # own, so its judges are skipped; its sampled shadows still run,
                # once ``Runner.run`` returns.
                state.run.succeed(None, judge_output=False)
        except Exception:
            logger.warning("Code-defined tracking failed in on_handoff", exc_info=True)
