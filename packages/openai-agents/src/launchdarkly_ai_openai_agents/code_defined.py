"""``resolve_openai_agent``: a code-defined OpenAI Agents ``Agent``, resolved against an
AI Config.

The application passes the agent it already has and runs it with its own ``Runner``.
The returned copy carries agent hooks that track each run through the seams the
handler's ``_SpanningHooks`` already uses: ``on_llm_start`` / ``on_llm_end`` per model
turn and ``on_tool_start`` / ``on_tool_end`` per tool call. A run starts at
``on_start`` (or the first ``on_llm_start``) and succeeds at ``on_end`` or at a handoff
away from the copy. The Agents SDK reports no failure to an agent's hooks, so a run
that never succeeds is ended by the core's end-of-run fallback.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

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
    _cannot_run,
    _CannotRun,
    _check_drift,
    _options,
    _resolve,
    _Run,
    _sdk_failed,
    _Tracker,
    _tracker_for,
)

from ._version import PACKAGE_NAME, __version__
from .handler import _create_openai_agents_handler, _stringify_output
from .mapping import _variation_changes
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
    shadow_timeout_s: float = 30.0,
    capture_content: bool | None = None,
    run_timeout_s: float = 600.0,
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

    *tool_handlers* implements a variation tool the agent does not have. A run that
    never finishes is ended as an error after *run_timeout_s*, when the agent is
    released, or at ``shutdown()``.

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
        shadow_timeout_s=shadow_timeout_s,
        capture_content=capture_content,
        run_timeout_s=run_timeout_s,
    )
    resolution = await _resolve(key, context, linked_variation, options)
    if not resolution.tracked:
        return agent
    try:
        if resolution.source == "linked":
            code_model = agent.model if isinstance(agent.model, str) else None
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
        )
        hooks = _ResolvedAgentHooks(tracker, agent.hooks)
        copy = agent.clone(**changes, hooks=hooks)
        hooks.bind(copy)
        weakref.finalize(copy, tracker.release)
        return copy
    except Exception as err:
        _sdk_failed(resolution, err)
        return agent


class _RunState:
    """One run of the copy, keyed by the Runner's run."""

    def __init__(self, run: _Run, usage_key: Any) -> None:
        self.run = run
        #: Held so the key's ``id`` stays unique while the run is open.
        self.usage_key = usage_key
        self.last_output: str | None = None
        self.model_span_key = 0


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
    """The copy's agent hooks. Each callback calls the user's own agent hooks first,
    then tracks. A tracking failure is logged and never reaches the Runner."""

    def __init__(self, tracker: _Tracker, user_hooks: Any) -> None:
        self._tracker = tracker
        self._user = user_hooks
        self._runs: dict[int, _RunState] = {}
        self._copy: weakref.ReferenceType[Any] | None = None

    def bind(self, copy: Any) -> None:
        self._copy = weakref.ref(copy)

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
            # Ended by the fallback; a later signal starts nothing.
            self._runs.pop(id(key), None)
            return None
        if state is None and start:
            run = self._tracker.start_run()
            if run is None:
                return None
            state = _RunState(run, key)
            self._runs[id(key)] = state
        return state

    def _end(self, context: Any) -> _RunState | None:
        return self._runs.pop(id(self._key_of(context)), None)

    # ── hooks ──

    async def on_start(self, context: Any, agent: Any) -> None:
        if self._user is not None:
            await self._user.on_start(context, agent)
        try:
            self._state(context, start=True)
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
            run = state.run
            user_input, history = _canonical_input(input_items)
            run.set_input(user_input, history, system_prompt)
            turn_config = {"model": {"name": _turn_model(agent, "")}}
            span = start_model_span(turn_config, run.parent)
            state.model_span_key += 1
            run.open_child(f"chat:{state.model_span_key}", span)
            if run.capture:
                set_input_content_attributes(
                    span,
                    True,
                    system_instructions=system_prompt,
                    messages=to_request_span_messages(input_items),
                    tool_definitions=to_tool_definitions(
                        getattr(agent, "tools", []) or []
                    ),
                )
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
            span = run.close_child(f"chat:{state.model_span_key}")
            if span is None:
                return
            if run.capture:
                set_output_content_attributes(
                    span, True, to_response_span_messages(output, finish_reason)
                )
            finish_model_span(
                span,
                {"model": {"name": _turn_model(agent, "")}},
                usage,
                finish_reason,
            )
        except Exception:
            logger.warning("Code-defined tracking failed in on_llm_end", exc_info=True)

    @staticmethod
    def _call_id(context: Any, tool: Any) -> str:
        return str(
            getattr(context, "tool_call_id", None)
            or getattr(tool, "name", None)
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
                state.run.succeed(
                    state.last_output, judge_output=state.last_output is not None
                )
        except Exception:
            logger.warning("Code-defined tracking failed in on_handoff", exc_info=True)
