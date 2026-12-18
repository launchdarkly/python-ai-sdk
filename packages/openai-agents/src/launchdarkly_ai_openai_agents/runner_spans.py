"""The run's end, read from the Runner's own agent span.

The Runner opens an agent span for each agent it runs and finishes it in a ``finally``
when that agent's part of the run ends, on success and on every error. It does this
whether or not the app traces: with tracing disabled the span is a ``NoOpSpan``, which
the Runner still starts, makes current, and finishes (``agents/run.py`` and
``agents/run_internal/run_loop.py``, 0.18.1). So the span's ``finish`` is an end signal
that does not depend on app tracing.

When the copy's run ends with an error, ``finish`` runs inside the Runner's ``finally``
while that error propagates, and ``sys.exc_info()`` there is the error the Runner is
about to raise: max turns, a ``RunConfig`` guardrail tripwire, an error in the app's
own hooks, a cancellation. A streamed run that stops at max turns raises only to the
consumer, so the Runner's ``set_error`` on the span (``"Max turns exceeded"``) is read
as well.

``finish`` and ``attach_error_to_span`` are wrapped once, process-wide, and delegate
unchanged. Only a span registered for a tracked run is acted on, by identity.
"""

from __future__ import annotations

import contextvars
import logging
import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .code_defined import _ResolvedAgentHooks, _RunState

logger = logging.getLogger("launchdarkly_ai_openai_agents.runner_spans")

#: Agent spans of tracked runs, by identity. Spans have ``__slots__`` and no weak
#: references, so each entry holds its span and is removed when the run ends.
_watched: dict[int, tuple[Any, _ResolvedAgentHooks, _RunState]] = {}
#: Task spans (one per ``Runner.run``) whose finish releases the judges and shadows
#: of the tracked runs inside it: the Runner finishes it last, just before it returns.
_returns: dict[int, tuple[Any, list[Any]]] = {}
_installed = False

#: The ``SpanError`` message the Runner sets on the agent span at max turns.
_MAX_TURNS_MESSAGE = "Max turns exceeded"
_MAX_TURNS_TYPE = "MaxTurnsExceeded"

_AGENTS_DIR = ""


class _Call:
    """One wrapped ``Runner.run`` / ``run_sync`` / ``run_streamed`` call, and the
    tracked runs in it. Its runs' judges and shadows start when the call settles."""

    def __init__(self, run_config: Any = None) -> None:
        self.runs: list[Any] = []
        self.settled = False
        #: The call's ``RunConfig.model_provider``: a copy given no
        #: ``model_provider`` resolves its model name through it, as the Runner would.
        self.model_provider: Any = getattr(run_config, "model_provider", None)

    def settle(self, *, sync: bool = False) -> None:
        """*sync*: a ``Runner.run_sync`` call returned, and its loop stopped."""
        self.settled = True
        for run in self.runs:
            if sync:
                run.release_after_sync_return()
            else:
                run.release_after_success()
        self.runs.clear()


#: The wrapped Runner call in flight. Hook tasks copy the context, so they all
#: see the same call object.
_CALL: contextvars.ContextVar[_Call | None] = contextvars.ContextVar(
    "launchdarkly_runner_call", default=None
)


def current_model_provider() -> Any:
    """The ``RunConfig.model_provider`` of the wrapped Runner call in flight, or
    ``None`` outside one or when it gave no ``RunConfig``."""
    call = _CALL.get()
    return call.model_provider if call is not None else None


def join_call(run: Any) -> bool:
    """Holds *run*'s judges and shadows until the wrapped Runner call it runs in
    settles. ``False`` when it runs in no wrapped call."""
    call = _CALL.get()
    if call is None:
        return False
    # The call always settles (a return, a raise, or its stream completing), so
    # the wait is not capped: after a handoff away the Runner may go on for longer
    # than run_timeout_seconds, and the judges and shadows still wait for it.
    run.hold_after_success(bounded=False)
    if call.settled:
        run.release_after_success()
    else:
        call.runs.append(run)
    return True


def _wrap_runner() -> None:
    """Wraps ``Runner.run``, ``Runner.run_sync`` and ``Runner.run_streamed`` once,
    as the TypeScript SDK wraps ``Runner.run``. The three are separate classmethods
    that each delegate to the default ``AgentRunner``, so none calls another. Each
    call is a scope whose end releases the judges and shadows of the tracked runs in
    it: a return or a raise, or, for a streamed run, its stream completing."""
    from agents import Runner

    names = ("run", "run_sync", "run_streamed")
    methods = {name: Runner.__dict__.get(name) for name in names}
    if getattr(methods["run"], "_launchdarkly_wrapped", False):
        return
    if not all(isinstance(m, classmethod) for m in methods.values()):
        logger.warning(
            "Runner.run, run_sync or run_streamed is not a classmethod; judges "
            "wait for their bound"
        )
        return
    run_fn = methods["run"].__func__  # type: ignore[union-attr]
    sync_fn = methods["run_sync"].__func__  # type: ignore[union-attr]
    streamed_fn = methods["run_streamed"].__func__  # type: ignore[union-attr]

    async def run(cls: Any, *args: Any, **kwargs: Any) -> Any:
        call = _Call(kwargs.get("run_config"))
        token = _CALL.set(call)
        try:
            return await run_fn(cls, *args, **kwargs)
        finally:
            _CALL.reset(token)
            call.settle()

    def run_sync(cls: Any, *args: Any, **kwargs: Any) -> Any:
        # The default runner schedules its run as a task on the thread's default
        # loop, which copies this context, so the run's hooks see the call.
        call = _Call(kwargs.get("run_config"))
        token = _CALL.set(call)
        try:
            return sync_fn(cls, *args, **kwargs)
        finally:
            _CALL.reset(token)
            call.settle(sync=True)

    def run_streamed(cls: Any, *args: Any, **kwargs: Any) -> Any:
        call = _Call(kwargs.get("run_config"))
        token = _CALL.set(call)
        try:
            result = streamed_fn(cls, *args, **kwargs)
        except BaseException:
            call.settle()
            raise
        finally:
            _CALL.reset(token)
        try:
            _settle_when_streamed(result, call)
        except Exception:
            logger.debug("Could not watch a streamed run's end", exc_info=True)
            call.settle()
        return result

    for name, fn in (
        ("run", run),
        ("run_sync", run_sync),
        ("run_streamed", run_streamed),
    ):
        method = classmethod(fn)
        method._launchdarkly_wrapped = True  # type: ignore[attr-defined]
        setattr(Runner, name, method)


def _settle_when_streamed(result: Any, call: _Call) -> None:
    """Settles *call* when the streamed run's stream completes: when the app's
    ``stream_events()`` iteration ends, once the run loop has finished. A run whose
    stream nobody is reading settles when its run loop finishes. A stream the app
    stops reading without closing it settles once ``run_timeout_seconds`` pass
    after the run loop finished with no event read, so its judges and shadows are
    never held for good, and a slow reader is never cut short."""
    task = getattr(result, "run_loop_task", None)
    if task is None:
        call.settle()
        return
    reading = [0]
    abandoned: list[Any] = []

    def arm_abandoned() -> None:
        """(Re)starts the wait for a reader that may have stopped: each event it
        reads starts it again, so only a stream left unread that long settles."""
        for handle in abandoned:
            handle.cancel()
        abandoned.clear()
        if call.settled:
            return
        timeout = max(
            (r.tracker.resolution.options.run_timeout_seconds for r in call.runs),
            default=0.0,
        )
        try:
            abandoned.append(task.get_loop().call_later(timeout, call.settle))
        except Exception:  # pragma: no cover - defensive
            call.settle()

    def settle_if_idle(*_: Any) -> None:
        if not task.done():
            return
        if reading[0] == 0:
            for handle in abandoned:
                handle.cancel()
            call.settle()
            return
        if not abandoned:
            arm_abandoned()

    original = result.stream_events

    async def stream_events() -> Any:
        reading[0] += 1
        try:
            async for event in original():
                if abandoned:
                    arm_abandoned()
                yield event
        finally:
            reading[0] -= 1
            settle_if_idle()

    result.stream_events = stream_events
    task.add_done_callback(settle_if_idle)


def install() -> None:
    """Wraps the span classes' ``finish``, the Runner's span error helper, and
    ``Runner.run`` / ``run_sync`` / ``run_streamed``, once."""
    global _installed, _AGENTS_DIR
    if _installed:
        return
    _installed = True
    try:
        _wrap_runner()
    except Exception:
        logger.warning("Could not wrap Runner.run", exc_info=True)
    try:
        import agents
        from agents.tracing.spans import NoOpSpan, SpanImpl
        from agents.util import _error_tracing

        _AGENTS_DIR = os.path.dirname(os.path.abspath(agents.__file__)) + os.sep
        for cls in (NoOpSpan, SpanImpl):
            _wrap_finish(cls)
        original = _error_tracing.attach_error_to_span

        def attach_error_to_span(span: Any, error: Any) -> None:
            original(span, error)
            try:
                _span_error(span, error)
            except Exception:  # pragma: no cover - defensive
                logger.debug("Could not read a span error", exc_info=True)

        _error_tracing.attach_error_to_span = attach_error_to_span
    except Exception:
        logger.warning(
            "Could not observe the Runner's agent spans; errors that no hook reports "
            "are left to the end-of-run fallback",
            exc_info=True,
        )


def _wrap_finish(cls: Any) -> None:
    original = cls.finish
    if getattr(original, "_launchdarkly_wrapped", False):
        return

    def finish(self: Any, reset_current: bool = False) -> None:
        # Read before the original runs: a handled exception inside it would not
        # change it, but this keeps the read next to the Runner's own frame.
        error = sys.exc_info()[1]
        original(self, reset_current)
        returning = _returns.get(id(self))
        if returning is not None and returning[0] is self:
            del _returns[id(self)]
            for run in returning[1]:
                run.release_after_success()
        entry = _watched.get(id(self))
        if entry is None or entry[0] is not self:
            return
        del _watched[id(self)]
        try:
            entry[1]._agent_span_finished(entry[2], _runs_error(error))
        except Exception:
            logger.warning("Code-defined tracking failed at a run's end", exc_info=True)

    finish._launchdarkly_wrapped = True  # type: ignore[attr-defined]
    cls.finish = finish


def _runs_error(error: BaseException | None) -> BaseException | None:
    """*error*, when this run raised it. An error raised during the run propagates
    through the Runner frames now executing (those on the stack below this
    ``finish``), so its traceback holds one of them. One the app is handling around
    its own ``Runner.run`` call, even an earlier Agents error, was raised before
    those frames existed, so it holds none of them, and it is not the run's."""
    if error is None:
        return None
    running: set[int] = set()
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_filename.startswith(_AGENTS_DIR):
            running.add(id(frame))
        frame = frame.f_back  # type: ignore[assignment]
    tb = error.__traceback__
    while tb is not None:
        if id(tb.tb_frame) in running:
            return error
        tb = tb.tb_next
    return None


def _span_error(span: Any, error: Any) -> None:
    entry = _watched.get(id(span))
    if entry is None or entry[0] is not span:
        return
    # ``SpanError`` is a TypedDict.
    message = error.get("message") if isinstance(error, dict) else None
    if message == _MAX_TURNS_MESSAGE:
        entry[2].span_error_type = _MAX_TURNS_TYPE
        data = error.get("data") or {}
        max_turns = data.get("max_turns") if isinstance(data, dict) else None
        entry[2].span_error_message = (
            f"Max turns ({max_turns}) exceeded" if max_turns is not None else None
        )


def watch(hooks: _ResolvedAgentHooks, state: _RunState, agent_name: str) -> None:
    """Registers the agent span of the run in flight: the nearest current span whose
    data is an agent span with the copy's name. Called from the copy's hooks, where
    the current span is the Runner's turn span, inside the agent span."""
    if state.agent_span is not None:
        return
    try:
        from agents.tracing import get_current_span
        from agents.tracing.span_data import AgentSpanData
    except ImportError:  # pragma: no cover - defensive
        return
    span = get_current_span()
    for _ in range(8):
        if span is None:
            return
        data = getattr(span, "span_data", None)
        if isinstance(data, AgentSpanData) and data.name == agent_name:
            state.agent_span = span
            _watched[id(span)] = (span, hooks, state)
            if not state.scoped:
                # Not inside a wrapped ``Runner.run`` call (an ``AgentRunner`` the
                # app drives itself): the call's task span, finished just before
                # it returns, releases the judges and shadows. With neither, they
                # wait for ``run_timeout_seconds`` or ``shutdown()``.
                state.task_span = _task_span_above(span)
                if state.task_span is not None:
                    entry = _returns.setdefault(
                        id(state.task_span), (state.task_span, [])
                    )
                    entry[1].append(state.run)
                state.run.hold_after_success()
            return
        token = getattr(span, "_prev_span_token", None)
        span = getattr(token, "old_value", None)
        if span is not None and not hasattr(span, "span_data"):
            # contextvars.Token.MISSING
            return


def _task_span_above(span: Any) -> Any:
    """The ``Runner.run`` task span the agent span runs in, if any."""
    try:
        from agents.tracing.span_data import TaskSpanData
    except ImportError:  # pragma: no cover - defensive
        return None
    for _ in range(8):
        token = getattr(span, "_prev_span_token", None)
        span = getattr(token, "old_value", None)
        if span is None or not hasattr(span, "span_data"):
            return None
        if isinstance(span.span_data, TaskSpanData):
            return span
    return None


def unwatch(state: _RunState) -> None:
    """Stops watching the run's agent span. Its task span stays watched: it
    releases the run's judges and shadows when the Runner returns."""
    span = state.agent_span
    if span is None:
        return
    entry = _watched.get(id(span))
    if entry is not None and entry[0] is span:
        del _watched[id(span)]
