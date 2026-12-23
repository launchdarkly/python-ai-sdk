"""
Code-defined prompts and agents.

An application that keeps its prompt or agent in code passes that definition through
one ``resolve`` call. LaunchDarkly evaluates the AI Config for the context and
decides, per request, what runs:

* **The linked variation, code-owned** (its key equals ``linked_variation`` and
  ``_ldMeta.managedInCode`` is not ``false``): the code's own content, unchanged,
  tracked under that variation.
* **The linked variation, LaunchDarkly-owned** (``managedInCode: false``, for example
  after ``ldcli sync prompts detach``): LaunchDarkly's content on a mapped copy,
  exactly as for another variation.
* **Another variation**: a copy of the code's definition with that variation's
  prompt, model and parameters, tracked under the served variation.
* **Off, missing, unreachable or invalid**: the code's own object, with no events.
  The code is the fallback, as a flag's default is.

The application runs its framework itself. The SDK tracks each run through the
framework's own hooks, then runs the variation's judges and shadows in the
background.

This module holds what every form shares: the evaluation, the linked-variation
decision, the fallback rules, the run bookkeeping (events, the ``invoke_agent``
root span, the end-of-run fallback), and judge and shadow scheduling. Each
framework package maps its own object and attaches its own hooks, and reaches
this module through its private names. The core prompt form,
:func:`resolve_prompt`, is the one public entry point here.
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import dataclasses
import inspect
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .content import (
    set_input_content_attributes,
    set_output_content_attributes,
    text_message,
)
from .judge_scoring import judge_text
from .judges import _build_judge_tasks, run_judges
from .lifecycle import (
    _existing_client,
    _fetch_variation,
    _parse_variation,
    effective_capture_content,
    get_client,
    init_client,
    note_ai_invocation,
)
from .parameter_forwarding import select_forwarded_parameters
from .sdk_usage import report_usage
from .shadows import _check_timeout, _Evaluation, _prepare_tasks
from .shadows import _start as _start_shadows
from .shutdown_hooks import register_shutdown_hook, register_shutdown_wait
from .tracking import make_track_data
from .trajectory import (
    MAX_RECORDED_TOOL_CALLS,
    ToolInvocation,
    _render_value,
    _truncate,
    render_trajectory,
)
from .types import (
    AiConfigRep,
    JudgeTask,
    LDContext,
    ProviderHandler,
    ShadowTask,
    TrackData,
    VariationMeta,
)
from .utils import (
    CANCELLED_ERROR_TYPE,
    RunUsage,
    SpanUsage,
    _set_error_attributes,
    add_cached_tokens_to_input,
    error_type_of,
    model_parameters,
    number_or_zero,
    parse_template,
    set_ld_span_attributes,
    set_model_identity_attributes,
    set_usage_span_attributes,
    to_ld_context,
)

try:
    from opentelemetry import trace
    from opentelemetry.trace import StatusCode

    _HAS_OTEL = True
except ImportError:  # pragma: no cover - opentelemetry-api is a dependency
    _HAS_OTEL = False

__all__ = ["ResolvedPrompt", "ResolvedSource", "resolve_prompt"]

logger = logging.getLogger("launchdarkly_ai_server.code_defined")

#: Where the returned value came from. ``linked`` is the code's own content under the
#: linked variation, ``variation`` is another variation applied to a copy, and
#: ``fallback`` is the code's own value with no tracking.
ResolvedSource = Literal["linked", "variation", "fallback"]

#: The tracer of the core prompt form's spans. Under ``@launchdarkly/`` so the
#: conversation-id processor stamps them like every handler's.
TRACER_NAME = "@launchdarkly/ai-server"

#: ``error.type`` on a run the end-of-run fallback ended.
RUN_UNFINISHED = "run_unfinished"

#: ``error.type`` on a run, or a model call, that was cancelled (the value
#: ``config()`` and every handler write).
CANCELLED = CANCELLED_ERROR_TYPE

#: Set ``True`` on every span a cancellation ends, the root and each open child.
CANCELLED_ATTRIBUTE = "launchdarkly.run.cancelled"

#: ``error.type`` on an ``execute_tool`` span whose tool failed, or that was still
#: open when the run failed or was ended as unfinished.
TOOL_ERROR = "tool_error"


def _error_type(error: BaseException | None) -> str:
    """The ``error.type`` of *error*: ``cancelled`` for a cancellation, including a
    ``KeyboardInterrupt`` or ``SystemExit`` that stopped the run, else the class name;
    ``run_unfinished`` when there is none."""
    if error is None:
        return RUN_UNFINISHED
    if isinstance(error, (KeyboardInterrupt, SystemExit)):
        return CANCELLED
    return error_type_of(error)


def _mark_error(
    span: Any,
    error: BaseException | None,
    *,
    error_type: str | None = None,
    message: str | None = None,
    end: bool = True,
) -> None:
    """Sets *span* ERROR with ``error.type`` (and the HTTP status, when the error has
    one) through the handlers' shared ``_set_error_attributes``, records the
    exception, and ends it unless *end* is ``False``."""
    if span is None:
        return
    try:
        if error is not None:
            span.record_exception(error)
        kind = error_type or _error_type(error)
        _set_error_attributes(span, error, error_type=kind)
        if kind == CANCELLED:
            span.set_attribute(CANCELLED_ATTRIBUTE, True)
        description = message if message is not None else str(error or "")
        span.set_status(StatusCode.ERROR, description or kind)
        if end:
            span.end()
    except Exception:
        logger.debug("Could not mark a span as failed", exc_info=True)


#: The span attribute set when the code's prompt or model differs from the linked
#: variation's.
DRIFT_ATTRIBUTE = "launchdarkly.code.drift"

#: How long after a run's success signal its judges and shadows start, for a form
#: that does not hold its run (:meth:`_Run.hold_after_success`). OpenAI Agents holds
#: its run until the Runner returns. For the prompt form (``track`` returning) and
#: Claude (``Stop``, then the transcript read) the success signal is already the
#: run's end, and the delay only keeps the work off the caller's own unwinding.
#: LangChain reports nothing after the root chain's end callback, which it
#: dispatches while ``ainvoke`` is still unwinding, so there the delay is all there
#: is.
_AFTER_RUN_DELAY_S = 0.01

_DEFAULT_SHADOW_TIMEOUT_SECONDS = 30.0
_DEFAULT_RUN_TIMEOUT_SECONDS = 600.0

#: Conditions already logged, so each is logged once per process.
_logged: set[tuple[Any, ...]] = set()
#: Runs that started and have not ended, for ``shutdown()``.
_open_runs: set[_Run] = set()
#: Background judge and shadow scheduling, held so it is not collected mid-flight.
_background: set[asyncio.Task[Any]] = set()
#: The SDK's own event loop, on a daemon thread, started on first use: judges and
#: shadows of a synchronous run whose own loop never runs again start here.
_sdk_loop: asyncio.AbstractEventLoop | None = None
_sdk_loop_lock = threading.Lock()
#: Work submitted to the SDK's loop, for ``shutdown()``.
_sdk_futures: set[Any] = set()
#: How long ``shutdown()`` waits for runs a package is still ending (see
#: :meth:`_Run.ending`) before it ends them as a fallback, unless the package gave
#: the run a longer bound, capped at :data:`_ENDING_MAX_WAIT_S`.
_ENDING_WAIT_S = 2.0
_ENDING_MAX_WAIT_S = 10.0
#: How often it checks in that wait.
_ENDING_POLL_S = 0.05
#: How long the end-of-run fallback waits for a run's :attr:`_Run.before_end`
#: cleanup before it ends the run with the totals read so far.
_BEFORE_END_WAIT_S = 2.0
#: How many times ``shutdown()`` has run: a run started before the latest one
#: never starts its judges and shadows, whichever loop would run them.
_shutdowns = 0


# ─── Logging once ────────────────────────────────────────────────────────────


def _log_once(
    level: int, key: tuple[Any, ...], message: str, *args: Any, exc: Any = None
) -> None:
    """Logs *message* the first time *key* is seen in this process."""
    if key in _logged:
        return
    _logged.add(key)
    logger.log(level, message, *args, exc_info=exc)


def _on_shutdown() -> None:
    """Ends every run still open, cancels background judges and shadow scheduling,
    and forgets what was logged."""
    global _shutdowns
    _shutdowns += 1
    for run in list(_open_runs):
        run.unfinished()
    _open_runs.clear()
    for task in list(_background):
        _cancel_task(task)
    _background.clear()
    for future in list(_sdk_futures):
        future.cancel()
    _sdk_futures.clear()
    _logged.clear()


def _cancel_task(task: asyncio.Task[Any]) -> None:
    """Cancels *task* from any thread. ``Task.cancel`` is not thread-safe, so a task
    on any loop other than the running one (the SDK's own loop, or a stopped loop
    a ``Runner.run_sync`` call left behind) is cancelled through its loop. A run's
    judges and shadows also check the shutdown count before they start, so one
    that wakes before its cancellation is processed starts nothing."""
    loop = task.get_loop()
    try:
        current: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    if loop is current:
        task.cancel()
    elif not loop.is_closed():
        loop.call_soon_threadsafe(task.cancel)


def _get_sdk_loop() -> asyncio.AbstractEventLoop:
    global _sdk_loop
    with _sdk_loop_lock:
        if _sdk_loop is None or _sdk_loop.is_closed():
            loop = asyncio.new_event_loop()
            threading.Thread(
                target=loop.run_forever, name="launchdarkly-ai-background", daemon=True
            ).start()
            _sdk_loop = loop
        return _sdk_loop


def _spawn_on_sdk_loop(coro: Coroutine[Any, Any, Any]) -> Any:
    """Runs *coro* on the SDK's own loop, in the caller's context, and returns its
    future. ``shutdown()`` cancels it."""
    future = asyncio.run_coroutine_threadsafe(
        _in_context(coro, contextvars.copy_context()), _get_sdk_loop()
    )
    _sdk_futures.add(future)
    future.add_done_callback(_sdk_futures.discard)
    return future


async def _in_context(
    coro: Coroutine[Any, Any, Any], context: contextvars.Context
) -> Any:
    """Runs *coro* in *context*, the request's context variables (the OpenTelemetry
    context among them), which ``run_coroutine_threadsafe`` would not carry over.
    Cancelling this cancels *coro* too: awaiting a task already passes a cancel on
    to it, and it is cancelled here as well, so no path leaves it running."""
    task = asyncio.get_running_loop().create_task(coro, context=context)
    try:
        return await task
    except asyncio.CancelledError:
        task.cancel()
        raise


async def _wait_for_endings() -> None:
    """Waits for the runs a package is ending, each up to its own bound (see
    :meth:`_Run.ending`), so ``shutdown()`` reports them as they end and not as
    unfinished. Polls, so a run ending on another thread's loop is waited for too."""
    start = time.monotonic()
    cap = start + _ENDING_MAX_WAIT_S
    while True:
        now = time.monotonic()
        waiting = [
            run
            for run in list(_open_runs)
            if run.is_ending and now < max(run.ending_deadline, start + _ENDING_WAIT_S)
        ]
        if not waiting or now >= cap:
            return
        await asyncio.sleep(_ENDING_POLL_S)


register_shutdown_wait("Code-defined runs", _wait_for_endings)
register_shutdown_hook("Code-defined runs", _on_shutdown)

_exit_hook_registered = False


def _register_exit_hook() -> None:
    """Registers :func:`_at_exit` once, when the first run starts.

    Registered then, not at import, because ``atexit`` runs hooks last-in first-out:
    the tracer provider ``init_client`` built has registered its own exit hook by now,
    so this one runs first and the spans it ends still export."""
    global _exit_hook_registered
    if _exit_hook_registered:
        return
    _exit_hook_registered = True
    atexit.register(_at_exit)


def _at_exit() -> None:
    """Ends every run still open when the process exits without ``shutdown()``, and
    flushes their events, so a run that never ended is still reported. Closes the
    client only when it ended a run: event delivery is otherwise asynchronous and
    would be lost with the process."""
    if not _open_runs:
        return
    for run in list(_open_runs):
        run.unfinished(wait_ending=True)
    _open_runs.clear()
    client = _existing_client()
    if client is None:
        return
    for name in ("flush", "close"):
        try:
            result = getattr(client, name)()
            if inspect.isawaitable(result):
                _run_to_completion(result)
        except Exception:
            logger.debug("Could not %s the client at exit", name, exc_info=True)


def _run_to_completion(awaitable: Any) -> None:
    """Runs a client's async ``flush`` or ``close`` at exit, when no loop is running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_awaited(awaitable))
        return
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()


async def _awaited(awaitable: Any) -> Any:
    return await awaitable


def _spawn(coro: Coroutine[Any, Any, Any]) -> None:
    """Runs *coro* in the background on the running loop, or on the SDK's own loop
    when no loop is running (a fallback ending a run from a worker thread or at
    exit). ``shutdown()`` cancels it."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        try:
            _spawn_on_sdk_loop(coro)
        except Exception:
            coro.close()
            logger.debug("Could not start the SDK's own loop", exc_info=True)
        return
    task: asyncio.Task[Any] = loop.create_task(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)


async def _wait_for_background_for_testing() -> None:
    from .shadows import _wait_for_shadows_for_testing

    loop = asyncio.get_running_loop()
    while True:
        _background.difference_update(task for task in list(_background) if task.done())
        pending = [task for task in _background if task.get_loop() is loop]
        if not pending:
            break
        await asyncio.gather(*pending, return_exceptions=True)
    await _wait_for_shadows_for_testing()
    if loop is not _sdk_loop:
        futures = [asyncio.wrap_future(f) for f in list(_sdk_futures)]
        if futures:
            await asyncio.gather(*futures, return_exceptions=True)
        if _sdk_loop is not None and _sdk_loop.is_running():
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    _wait_for_background_for_testing(), _sdk_loop
                )
            )


# ─── Arguments ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Options:
    """The options every resolve form takes, after validation."""

    variables: dict[str, Any] | None = None
    handlers: tuple[ProviderHandler, ...] = ()
    skip_judges: bool = False
    on_judge_task: Callable[[JudgeTask], Any] | None = None
    skip_shadows: bool = False
    on_shadow_task: Callable[[ShadowTask], Any] | None = None
    shadow_timeout_seconds: float = _DEFAULT_SHADOW_TIMEOUT_SECONDS
    capture_content: bool | None = None
    run_timeout_seconds: float = _DEFAULT_RUN_TIMEOUT_SECONDS


def _options(
    *,
    linked_variation: Any,
    variables: Mapping[str, Any] | None = None,
    handlers: Sequence[ProviderHandler] | None = None,
    skip_judges: bool = False,
    on_judge_task: Callable[[JudgeTask], Any] | None = None,
    skip_shadows: bool = False,
    on_shadow_task: Callable[[ShadowTask], Any] | None = None,
    shadow_timeout_seconds: float = _DEFAULT_SHADOW_TIMEOUT_SECONDS,
    capture_content: bool | None = None,
    run_timeout_seconds: float = _DEFAULT_RUN_TIMEOUT_SECONDS,
    own_handler: bool = False,
) -> _Options:
    """Validates the shared options. Raises ``ValueError`` only for a programming error:
    an empty ``linked_variation``, a skip flag without its callback, deferred shadows
    with no handler to run them, or a bad timeout. *own_handler* is for a form that
    always has its own package's handler, so it never lacks one."""
    if not isinstance(linked_variation, str) or not linked_variation.strip():
        raise ValueError("linked_variation must be a non-empty variation key")
    if skip_judges and on_judge_task is None:
        raise ValueError("skip_judges=True needs on_judge_task to receive each task")
    if skip_shadows and on_shadow_task is None:
        raise ValueError("skip_shadows=True needs on_shadow_task to receive each task")
    if (
        (skip_shadows or on_shadow_task is not None)
        and not handlers
        and not own_handler
    ):
        # A deferred shadow runs on the app's handlers; without any it would never
        # complete, so the setup mistake is raised here rather than found later.
        raise ValueError(
            "skip_shadows=True and on_shadow_task need handlers= to run each shadow"
        )
    try:
        _check_timeout(shadow_timeout_seconds)
    except ValueError:
        raise ValueError(
            "shadow_timeout_seconds must be a finite number greater than 0"
        ) from None
    if not (
        isinstance(run_timeout_seconds, (int, float))
        and not isinstance(run_timeout_seconds, bool)
        and math.isfinite(run_timeout_seconds)
        and run_timeout_seconds > 0
    ):
        raise ValueError("run_timeout_seconds must be a finite number greater than 0")
    return _Options(
        variables=dict(variables) if variables else None,
        handlers=tuple(handlers or ()),
        skip_judges=skip_judges,
        on_judge_task=on_judge_task,
        skip_shadows=skip_shadows,
        on_shadow_task=on_shadow_task,
        shadow_timeout_seconds=float(shadow_timeout_seconds),
        capture_content=capture_content,
        run_timeout_seconds=float(run_timeout_seconds),
    )


# ─── Evaluation and the linked-variation decision ────────────────────────────


@dataclass
class _Resolution:
    """One evaluation of the AI Config and what it decided."""

    config_key: str
    context: LDContext
    linked_variation: str
    options: _Options
    source: ResolvedSource
    #: Why the code is the fallback: ``off``, ``missing``, ``unreachable``,
    #: ``invalid``, ``cannot_run`` or ``error``. ``None`` on a tracked row.
    condition: str | None = None
    config: AiConfigRep | None = None
    meta: VariationMeta | None = None
    value: Any = None
    evaluation: _Evaluation | None = None
    drift: bool = False
    #: The model and provider the code runs, which a linked run reports in place of
    #: the variation's. Set by :func:`_check_drift`; ``None`` when the code gave none.
    code_model: str | None = None
    code_provider: str | None = None

    @property
    def variation_key(self) -> str | None:
        if self.meta is None:
            return None
        return str(self.meta.get("variationKey") or "") or None

    @property
    def tracked(self) -> bool:
        return self.source != "fallback"

    @property
    def capture_content(self) -> bool:
        return effective_capture_content(self.options.capture_content)

    def fall_back(self, condition: str) -> _Resolution:
        """This resolution, demoted to the code's fallback for *condition*."""
        return dataclasses.replace(self, source="fallback", condition=condition)

    def render_variables(self) -> dict[str, Any]:
        """The template variables a served variation is rendered with."""
        return {**(self.options.variables or {}), "ldContext": {**self.context}}


def _reason_kind(reason: Any) -> str | None:
    if isinstance(reason, dict):
        kind = reason.get("kind")
        return kind if isinstance(kind, str) else None
    kind = getattr(reason, "kind", None)
    return kind if isinstance(kind, str) else None


async def _resolve(
    config_key: str,
    context: LDContext,
    linked_variation: str,
    options: _Options,
) -> _Resolution:
    """Evaluates *config_key* once, with its reason, and decides which row applies.

    Never raises. Each fallback condition is logged once per process per config key
    and condition."""
    base = _Resolution(
        config_key=config_key,
        context=context,
        linked_variation=linked_variation,
        options=options,
        source="fallback",
    )
    try:
        await init_client()
        client = _existing_client()
        if client is None:
            return _unreachable(base, "no LaunchDarkly client")
        is_initialized = getattr(client, "is_initialized", None)
        if callable(is_initialized) and is_initialized() is False:
            return _unreachable(base, "the LaunchDarkly client is not ready")
        raw, reason = await _fetch_variation(config_key, context, with_reason=True)
    except Exception as err:
        return _unreachable(base, str(err) or type(err).__name__)

    kind = _reason_kind(reason)
    if raw is None:
        if kind == "OFF":
            return _off(base)
        _log_once(
            logging.WARNING,
            (config_key, "missing"),
            "AI Config %r returned no variation; running the code's definition",
            config_key,
        )
        return base.fall_back("missing")
    if not isinstance(raw, dict):
        return _invalid(base, "the variation is not an object")
    ld_meta = raw.get("_ldMeta")
    if not isinstance(ld_meta, dict) or ld_meta.get("enabled") is not True:
        return _off(base)

    shadow_configuration = raw.get("shadowConfiguration")
    try:
        variation = _parse_variation(
            config_key, {k: v for k, v in raw.items() if k != "shadowConfiguration"}
        )
    except Exception as err:
        return _invalid(base, str(err))

    meta: VariationMeta = variation["meta"]
    served_key = str(meta.get("variationKey") or "")
    source: ResolvedSource = "variation"
    if served_key == linked_variation:
        if _is_code_owned(meta):
            source = "linked"
        else:
            _log_once(
                logging.INFO,
                (config_key, "detached", served_key, meta.get("version")),
                "Linked variation %r of AI Config %r is owned by LaunchDarkly "
                "(managedInCode is false); running LaunchDarkly's content",
                served_key,
                config_key,
            )
    return dataclasses.replace(
        base,
        source=source,
        config=variation["config"],
        meta=meta,
        value=variation.get("value"),
        evaluation=_Evaluation(
            variation=variation,
            reason=reason,
            shadow_configuration=shadow_configuration,
        ),
    )


def _is_code_owned(meta: VariationMeta | None) -> bool:
    """Whether a repository owns the variation. Only an explicit ``managedInCode: false``
    hands it to LaunchDarkly: a missing field, from an older server or cache, reads as
    code-owned, which keeps running the deployed code."""
    return not (isinstance(meta, dict) and meta.get("managedInCode") is False)


def _unreachable(base: _Resolution, why: str) -> _Resolution:
    _log_once(
        logging.WARNING,
        (base.config_key, "unreachable"),
        "LaunchDarkly is unreachable for AI Config %r (%s); running the code's definition",
        base.config_key,
        why,
    )
    return base.fall_back("unreachable")


def _off(base: _Resolution) -> _Resolution:
    _log_once(
        logging.INFO,
        (base.config_key, "off"),
        "AI Config %r is turned off; running the code's definition",
        base.config_key,
    )
    return base.fall_back("off")


def _invalid(base: _Resolution, why: str) -> _Resolution:
    _log_once(
        logging.WARNING,
        (base.config_key, "invalid"),
        "AI Config %r served an invalid variation (%s); running the code's definition",
        base.config_key,
        why,
    )
    return base.fall_back("invalid")


def _cannot_run(resolution: _Resolution, why: str) -> _Resolution:
    """Demotes a served variation that the code's object cannot run."""
    _log_once(
        logging.WARNING,
        (resolution.config_key, "cannot_run", resolution.variation_key),
        "Variation %r of AI Config %r cannot run on the code's object (%s); "
        "running the code's definition",
        resolution.variation_key,
        resolution.config_key,
        why,
    )
    return resolution.fall_back("cannot_run")


def _sdk_failed(resolution: _Resolution, err: BaseException) -> _Resolution:
    """Demotes a resolution whose mapping or attaching raised."""
    _log_once(
        logging.ERROR,
        (resolution.config_key, "error"),
        "Could not apply AI Config %r to the code's definition; running it unchanged",
        resolution.config_key,
        exc=err,
    )
    return resolution.fall_back("error")


class _CannotRun(Exception):
    """Raised by a package's mapping when the served variation cannot run on the object."""


# ─── Prompt shapes ───────────────────────────────────────────────────────────


def _render(text: str, variables: dict[str, Any]) -> str:
    return parse_template(text, variables)


def _served_instructions(resolution: _Resolution, *, render: bool = True) -> str | None:
    """The served variation's prompt as one instruction string."""
    return _config_instructions(
        resolution.config or {},
        resolution.render_variables() if render else None,
        config_key=resolution.config_key,
        variation_key=resolution.variation_key,
    )


def _config_instructions(
    config: AiConfigRep,
    variables: dict[str, Any] | None,
    *,
    config_key: str,
    variation_key: str | None,
) -> str | None:
    """A variation's prompt as one instruction string, rendered with
    *variables*, or left as its template when *variables* is ``None``.

    ``instructions`` as is, or the ``system`` messages joined with ``"\\n"``, the rule
    the native graph adapters use. A variation's non-system messages cannot go into an
    instruction string, so they are dropped with one warning per config and variation."""
    instructions = config.get("instructions")
    if isinstance(instructions, str) and instructions:
        return (
            _render(instructions, variables) if variables is not None else instructions
        )
    messages = config.get("messages") or []
    system = [
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "system"
    ]
    if any(isinstance(m, dict) and m.get("role") != "system" for m in messages):
        _log_once(
            logging.WARNING,
            (config_key, "dropped_messages", variation_key),
            "Variation %r of AI Config %r has non-system messages, which an instruction "
            "string cannot hold; they are dropped",
            variation_key,
            config_key,
        )
    if not system:
        return None
    joined = "\n".join(system)
    return _render(joined, variables) if variables is not None else joined


def _served_messages(
    resolution: _Resolution, *, render: bool = True
) -> list[dict[str, Any]]:
    """The served variation's prompt as a message list: its ``messages``, or
    its ``instructions`` as one ``system`` message."""
    config = resolution.config or {}
    variables = resolution.render_variables()
    instructions = config.get("instructions")
    content: Any
    if isinstance(instructions, str) and instructions:
        content = _render(instructions, variables) if render else instructions
        return [{"role": "system", "content": content}]
    result: list[dict[str, Any]] = []
    for message in config.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str) and render:
            content = _render(content, variables)
        result.append({**message, "content": content})
    return result


def _defines_prompt(config: Mapping[str, Any], *, as_text: bool = False) -> bool:
    """Whether a variation defines a prompt: non-empty ``instructions``, or a
    non-empty ``messages`` list. Only a variation that defines none keeps the code's
    prompt (an empty ``instructions`` with messages runs the messages).

    *as_text* is for a form whose prompt is one instruction string (an agent's
    instructions, a Claude system prompt, a string prompt): there only ``system``
    messages can become instructions, so a variation whose messages are all
    non-system defines no instruction text, and the code's stays."""
    instructions = config.get("instructions")
    if isinstance(instructions, str) and instructions:
        return True
    messages = config.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    if not as_text:
        return True
    return any(isinstance(m, Mapping) and m.get("role") == "system" for m in messages)


def _served_prompt(
    resolution: _Resolution, code_prompt: str | list[dict[str, Any]]
) -> str | list[dict[str, Any]]:
    """The served variation's prompt in the shape of *code_prompt*, or *code_prompt*
    itself when the variation defines none (:func:`_defines_prompt`): a copy
    replaces only what the variation defines, and keeps the code's value for the
    rest."""
    config = resolution.config or {}
    if isinstance(code_prompt, str):
        # Built first, so non-system messages it cannot hold are warned about even
        # when the code's prompt stays.
        text = _served_instructions(resolution)
        if not _defines_prompt(config, as_text=True):
            return code_prompt
        return text or ""
    if not _defines_prompt(config):
        return code_prompt
    return _served_messages(resolution)


#: The ``model.parameters`` keys :func:`resolve_prompt` hands back, for the app to
#: spread into its own provider call: model and run settings only, in the snake_case
#: and camelCase spellings the providers use. Credentials, endpoints, headers,
#: timeouts, retries and other connection or host settings are never on it, so a
#: variation cannot set them on the app's request. The TypeScript SDK's list.
_RESOLVED_PARAMETER_KEYS = frozenset(
    {
        "temperature",
        "top_p",
        "topP",
        "top_k",
        "topK",
        "max_tokens",
        "maxTokens",
        "max_output_tokens",
        "maxOutputTokens",
        "max_completion_tokens",
        "stop",
        "stop_sequences",
        "stopSequences",
        "seed",
        "presence_penalty",
        "presencePenalty",
        "frequency_penalty",
        "frequencyPenalty",
        "reasoning_effort",
        "reasoningEffort",
        "reasoning",
        "thinking",
        "verbosity",
        "n",
        "logprobs",
        "top_logprobs",
        "response_format",
        "parallel_tool_calls",
        "tool_choice",
    }
)


def _served_parameters(config: AiConfigRep) -> dict[str, Any]:
    """The variation's model settings on :data:`_RESOLVED_PARAMETER_KEYS`; every other
    key is dropped."""
    return select_forwarded_parameters(
        model_parameters(config), _RESOLVED_PARAMETER_KEYS
    )


def _served_model(resolution: _Resolution) -> str | None:
    model = (resolution.config or {}).get("model") or {}
    name = model.get("name") if isinstance(model, dict) else None
    return name if isinstance(name, str) and name.strip() else None


def _served_provider(resolution: _Resolution) -> str | None:
    provider = (resolution.config or {}).get("provider") or {}
    name = provider.get("name") if isinstance(provider, dict) else None
    return name if isinstance(name, str) and name.strip() else None


def _run_model(resolution: _Resolution) -> str | None:
    """The code's model, on a linked run, which runs it in place of the variation's."""
    return resolution.code_model if resolution.source == "linked" else None


def _run_config(resolution: _Resolution) -> AiConfigRep:
    """The config a run's events name. A linked run names the code's model and, when
    the code gave one, its provider."""
    config = resolution.config or {}
    model = _run_model(resolution)
    provider = resolution.code_provider if resolution.source == "linked" else None
    if model is None and provider is None:
        return config
    run_config: AiConfigRep = dict(config)
    if model is not None:
        run_config["model"] = {**(config.get("model") or {}), "name": model}
    if provider is not None:
        run_config["provider"] = {**(config.get("provider") or {}), "name": provider}
    return run_config


def _comparable(prompt: Any) -> Any:
    """A prompt in the form drift compares: text with trailing whitespace trimmed, or
    a message list of ``(role, trimmed text)``."""
    if isinstance(prompt, str):
        return prompt.rstrip()
    if isinstance(prompt, list):
        out = []
        for message in prompt:
            role = _get(message, "role")
            content = _get(message, "content")
            out.append(
                (role, content.rstrip() if isinstance(content, str) else content)
            )
        return out
    return None


def _check_drift(
    resolution: _Resolution,
    code_prompt: Any,
    code_model: str | None,
    code_provider: str | None = None,
) -> _Resolution:
    """Compares the code's prompt and model with the linked variation's, and records
    the code's model and provider, which a linked run reports.

    A drift signal only, never used to choose content. A dynamic prompt (a callable)
    is not compared. Logged at info once per variation version."""
    if resolution.source != "linked":
        return resolution
    resolution = dataclasses.replace(
        resolution,
        code_model=code_model if code_model and code_model.strip() else None,
        code_provider=code_provider
        if code_provider and code_provider.strip()
        else None,
    )
    if callable(code_prompt):
        return resolution
    drift = False
    if isinstance(code_prompt, str):
        served = _served_instructions(resolution, render=False)
        drift = (served or "").rstrip() != code_prompt.rstrip()
    elif isinstance(code_prompt, list):
        drift = _comparable(_served_messages(resolution, render=False)) != _comparable(
            code_prompt
        )
    served_model = _served_model(resolution)
    if code_model and served_model and code_model.strip() != served_model.strip():
        drift = True
    if not drift:
        return resolution
    _log_once(
        logging.INFO,
        (
            resolution.config_key,
            "drift",
            resolution.variation_key,
            (resolution.meta or {}).get("version"),
        ),
        "The code's definition differs from linked variation %r of AI Config %r; "
        "the code's runs. Sync it with ldcli to update LaunchDarkly's copy",
        resolution.variation_key,
        resolution.config_key,
    )
    return dataclasses.replace(resolution, drift=True)


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


# ─── Runs ────────────────────────────────────────────────────────────────────


class _Tracker:
    """The tracking a resolve call attaches to the value it returns.

    One per resolve call: it carries the evaluation, and each entry into the returned
    value starts its own :class:`_Run`. Packages create one through
    :func:`_tracker_for` and drive runs from their framework's hooks."""

    def __init__(
        self,
        resolution: _Resolution,
        *,
        tracer_name: str,
        provider: str,
        legacy_system: str | None = None,
        own_handler: ProviderHandler | None = None,
        tools_available: Sequence[str] = (),
        system_prompt: str | None = None,
        after_success_delay_s: float = _AFTER_RUN_DELAY_S,
        exact_end: bool = False,
        pause_while_open: bool = False,
    ) -> None:
        self.resolution = resolution
        #: The form sees every model and tool call end, with or without an error
        #: (OpenAI Agents, through its wrapped model and the Runner's agent span), so
        #: an open call is in flight and the run timer waits for it.
        self.pause_while_open = pause_while_open
        self.after_success_delay_s = after_success_delay_s
        #: The form reports every run's end exactly (the prompt form's ``track``,
        #: LangChain's root chain callbacks), so no ``run_timeout_seconds`` timer is
        #: armed: one would only misreport a call still in flight.
        self.exact_end = exact_end
        self.tracer_name = tracer_name
        self.provider = provider
        self.legacy_system = legacy_system
        handlers = list(resolution.options.handlers)
        if own_handler is not None:
            handlers.append(own_handler)
        self.handlers = handlers
        self.tools_available = list(tools_available)
        self.system_prompt = system_prompt
        self.runs: set[_Run] = set()

    @property
    def capture_content(self) -> bool:
        return self.resolution.capture_content

    def start_run(self) -> _Run | None:
        """Starts one run. Never raises: a failure is logged and the run untracked."""
        try:
            return _Run(self)
        except Exception:
            logger.warning("Could not start tracking a code-defined run", exc_info=True)
            return None

    def release(self) -> None:
        """Ends every run still open, for when the value the runs belong to is released."""
        for run in list(self.runs):
            run.unfinished()


class _Run:
    """One entry into a served value: from the start of its first model turn to its
    last. Owns the ``invoke_agent`` root and the run's events.

    Every method catches its own errors and logs them: tracking never fails the run."""

    def __init__(self, tracker: _Tracker) -> None:
        resolution = tracker.resolution
        assert resolution.config is not None and resolution.meta is not None
        self.tracker = tracker
        self.run_id = str(uuid.uuid4())
        served_model = _served_model(resolution) or ""
        #: The model the run reports on its events and root span.
        self.model_name = _run_model(resolution) or served_model
        self.track_data: TrackData = make_track_data(
            config_key=resolution.config_key,
            config=_run_config(resolution),
            meta=resolution.meta,
            run_id=self.run_id,
            # Marks the run as one from the code-defined path, so its events can be
            # told apart from a config() run's: "linked" or "variation". A fallback
            # run is never tracked, so it never gets here.
            extra_track_data={"resolveSource": resolution.source},
        )
        served_provider = _served_provider(resolution) or ""
        run_provider = (
            resolution.code_provider if resolution.source == "linked" else None
        ) or served_provider
        if (
            self.model_name.strip() != served_model.strip()
            or run_provider.strip().casefold() != served_provider.strip().casefold()
        ):
            # The variation's model-config stamps name a model, on a provider, that
            # did not run.
            self.track_data.pop("modelKey", None)
            self.track_data.pop("modelVersion", None)
        client = get_client()
        self._client = client
        self._ld_context = to_ld_context(client, resolution.context)
        self._started = time.monotonic()
        self._last_signal = self._started
        self.capture = tracker.capture_content
        self.usage = RunUsage()
        self.user_input: str | None = None
        self.history: list[dict[str, Any]] | None = None
        self._input_set = False
        self.output: Any = None
        self.ended = False
        #: An error the run may have ended with, which a package notes when it sees
        #: one that may or may not end the run (a failed model call a retry policy
        #: decides on, a cancelled tool call). The fallback reports it instead of
        #: ``run_unfinished``; a later signal from the run clears it.
        self.pending_error: BaseException | None = None
        #: Run once by the fallback before it ends the run: a package reads the
        #: turns the run completed here, so their usage and spans are reported. It
        #: runs on a worker thread and is waited for at most
        #: :data:`_BEFORE_END_WAIT_S` (the Claude form reads its transcript file once).
        self.before_end: Callable[[], None] | None = None
        #: Run, at most once, when :attr:`before_end` outlasts that wait: a package
        #: ends the run here with what it read so far (Claude ends a run past its
        #: ``Stop`` as a success). It must return at once.
        self.before_end_timeout: Callable[[], None] | None = None
        #: The worker running :attr:`before_end`, and when its wait ends: every
        #: fallback that lands meanwhile shares the one wait.
        self._before_end_worker: threading.Thread | None = None
        self._before_end_deadline = 0.0
        self._before_end_lock = threading.Lock()
        #: Set by :meth:`ending`: the package is reading the run's last signals,
        #: until this deadline.
        self._ending = False
        self.ending_deadline = 0.0
        #: Set by :meth:`hold_after_success`: judges and shadows wait for it.
        self._run_returned: asyncio.Event | None = None
        #: Whether that wait is capped at ``run_timeout_seconds``.
        self._hold_bounded = True
        #: What the judges and shadows run with, once the run succeeded.
        self._success: tuple[Any, bool] | None = None
        #: Judges and shadows start once: on the run's loop, or on the SDK's.
        self._started_after_success = False
        self._start_lock = threading.Lock()
        self._end_lock = threading.Lock()
        self._shutdowns = _shutdowns
        #: The SDK-loop start of a synchronous run, cancelled once its loop ran.
        self._sync_fallback: Any = None
        self._children: dict[str, Any] = {}
        self._tool_slots: dict[str, int] = {}
        self._invocations: list[ToolInvocation] = []
        self._omitted = 0
        note_ai_invocation()
        self.root = self._start_root()
        self.parent = trace.set_span_in_context(self.root) if self.root else None
        self._timer: asyncio.TimerHandle | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        if not tracker.exact_end:
            try:
                self._loop = asyncio.get_running_loop()
                self._timer = self._loop.call_later(
                    resolution.options.run_timeout_seconds, self._timed_out
                )
            except RuntimeError:
                self._timer = None
        tracker.runs.add(self)
        _open_runs.add(self)
        _register_exit_hook()

    # ── spans ──

    def _start_root(self) -> Any:
        if not _HAS_OTEL:
            return None
        resolution = self.tracker.resolution
        span = trace.get_tracer(self.tracker.tracer_name).start_span("invoke_agent")
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        set_model_identity_attributes(
            span,
            self.tracker.provider,
            self.model_name,
            legacy_system=self.tracker.legacy_system,
        )
        variables: dict[str, Any] = {
            "__ld": self.track_data,
            "ldContext": resolution.context,
        }
        if self.capture and resolution.value is not None:
            variables["__ldValue"] = resolution.value
        set_ld_span_attributes(span, variables, capture_content=self.capture)
        if resolution.drift:
            span.set_attribute(DRIFT_ATTRIBUTE, True)
        return span

    def open_child(self, key: str, span: Any) -> None:
        """Files a child span the package opened, so the fallback can end it."""
        self.signal()
        if span is not None:
            self._children[key] = span

    def close_child(self, key: str) -> Any:
        """Takes back a child span the package is about to end."""
        self.signal()
        return self._children.pop(key, None)

    # ── run state ──

    def signal(self) -> None:
        """Notes a framework signal, for the fallback's duration and its timer."""
        self._last_signal = time.monotonic()

    def _timed_out(self) -> None:
        """The ``run_timeout_seconds`` timer: it counts from the run's last framework
        signal, so a run that is still reporting is never ended. For a form that
        sees every call end (``pause_while_open``) it also does not run out while
        a model or tool call the run tracks is open (its span is filed with
        :meth:`open_child`): closing it is the next signal. Re-armed
        for the rest of the time when a signal came since it was armed."""
        self._timer = None
        if self.ended or self._loop is None:
            return
        timeout = self.tracker.resolution.options.run_timeout_seconds
        if self._children and self.tracker.pause_while_open:
            self._timer = self._loop.call_later(timeout, self._timed_out)
            return
        remaining = self._last_signal + timeout - time.monotonic()
        if remaining > 0:
            self._timer = self._loop.call_later(remaining, self._timed_out)
            return
        self.unfinished()

    def set_input(
        self,
        user_input: str | None,
        history: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """Records the user input and history the run's first model turn was given.
        Only the first call counts. Judges and shadows read it."""
        if self._input_set:
            return
        self._input_set = True
        self.user_input = user_input
        self.history = history or None
        try:
            if self.capture and self.root is not None:
                messages = [
                    *(
                        text_message(str(m["role"]), str(m["content"]))
                        for m in history or []
                    ),
                    *([text_message("user", user_input)] if user_input else []),
                ]
                set_input_content_attributes(
                    self.root,
                    True,
                    system_instructions=system_prompt or self.tracker.system_prompt,
                    messages=messages,
                )
        except Exception:
            logger.debug("Could not record the run's input", exc_info=True)

    def add_usage(self, usage: SpanUsage | None) -> None:
        """Adds one model turn's usage, already cache-folded (``SpanUsage``)."""
        self.signal()
        self.usage.add(usage)

    def tool_called(self, call_id: str, tool_key: str, arguments: Any = None) -> None:
        """Tracks one tool call, keyed by its LaunchDarkly tool key, and records it on
        the trajectory judges read."""
        self.signal()
        try:
            self._client.track(
                "$ld:ai:tool_call",
                self._ld_context,
                {**self.track_data, "toolKey": tool_key},
                1,
            )
        except Exception:
            logger.warning("Could not track a tool call", exc_info=True)
        if len(self._invocations) >= MAX_RECORDED_TOOL_CALLS:
            self._omitted += 1
            return
        self._invocations.append(
            ToolInvocation(
                name=tool_key,
                arguments=_render_value(arguments),
                started_ns=time.time_ns(),
            )
        )
        self._tool_slots[call_id] = len(self._invocations) - 1

    def tool_finished(
        self, call_id: str, *, result: Any = None, error: str | None = None
    ) -> None:
        self.signal()
        slot = self._tool_slots.pop(call_id, None)
        if slot is None:
            return
        self._invocations[slot] = dataclasses.replace(
            self._invocations[slot],
            result=None if error is not None else _render_value(result),
            error=None if error is None else _truncate(error),
            ended_ns=time.time_ns(),
        )

    def trajectory(self) -> str:
        return render_trajectory(
            self._invocations,
            observable_tools=self.tracker.tools_available,
            omitted=self._omitted,
        )

    # ── ends ──

    def _finish(self) -> bool:
        """Marks the run ended. ``False`` when it already was: a run ends once, even
        when a :attr:`before_end` still running on its worker thread ends it too."""
        with self._end_lock:
            if self.ended:
                return False
            self.ended = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.tracker.runs.discard(self)
        _open_runs.discard(self)
        return True

    def _track(self, key: str, value: float) -> None:
        try:
            self._client.track(key, self._ld_context, self.track_data, value)
        except Exception:
            logger.warning("Could not track %s", key, exc_info=True)

    def _track_tokens(self) -> None:
        total = self.usage.total
        if not self.usage.reported:
            return
        if total.input + total.output > 0:
            self._track("$ld:ai:tokens:total", total.input + total.output)
        if total.input > 0:
            self._track("$ld:ai:tokens:input", total.input)
        if total.output > 0:
            self._track("$ld:ai:tokens:output", total.output)

    def _write_root_usage(self) -> None:
        if self.root is None:
            return
        self.root.set_attribute("gen_ai.response.model", self.model_name)
        if self.usage.reported:
            set_usage_span_attributes(self.root, self.usage.total)

    def succeed(self, output: Any = None, *, judge_output: bool = True) -> None:
        """Ends the run successfully, tracks it, then runs its judges and shadows in
        the background. *judge_output* ``False`` means the output is
        unknown, so judges are skipped."""
        try:
            if not self._finish():
                return
            self.output = output
            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            for span in list(self._children.values()):
                _end_open(span)
            self._children.clear()
            if self.root is not None:
                if output is not None:
                    set_output_content_attributes(
                        self.root,
                        self.capture,
                        [text_message("assistant", judge_text(output))],
                    )
                self._write_root_usage()
                self.root.set_status(StatusCode.OK)
                self.root.end()
            self._track("$ld:ai:duration:total", elapsed_ms)
            self._track("$ld:ai:generation:success", 1)
            self._track_tokens()
        except Exception:
            logger.warning("Could not end a code-defined run", exc_info=True)
            return
        self._success = (output, judge_output)
        _spawn(self._after_success(output, judge_output))

    def fail(
        self,
        error: BaseException | None = None,
        *,
        error_type: str | None = None,
        message: str | None = None,
    ) -> None:
        """Ends the run as failed, for a framework that reports the failure exactly.

        The root and every open child end ERROR with ``error.type``: *error_type*, or
        ``cancelled`` for a cancellation, or the error's class name. An open
        ``execute_tool`` child carries ``tool_error``, unless the run was cancelled,
        when it is ``cancelled`` like every other span. *message* is the status
        description when there is no exception object, as for a hook that reports
        only an error code."""
        try:
            if not self._finish():
                return
            elapsed_ms = int((time.monotonic() - self._started) * 1000)
            kind = error_type or _error_type(error)
            for key, span in list(self._children.items()):
                # A cancellation ends every open span as ``cancelled``; only a tool
                # that failed on its own is a ``tool_error``.
                child_kind = (
                    TOOL_ERROR
                    if kind != CANCELLED and key.startswith("tool:")
                    else kind
                )
                _mark_error(span, error, error_type=child_kind, message=message)
            self._children.clear()
            if self.root is not None:
                self._write_root_usage()
                _mark_error(self.root, error, error_type=kind, message=message)
            self._track("$ld:ai:duration:total", elapsed_ms)
            self._track("$ld:ai:generation:error", 1)
            self._track_tokens()
        except Exception:
            logger.warning("Could not end a code-defined run", exc_info=True)

    def discard(self) -> None:
        """Ends the run without reporting it: no events, and its spans are never
        exported. For a ``KeyboardInterrupt`` or ``SystemExit``, the process going
        away, which ``config()`` does not report either."""
        try:
            if self._finish():
                self._children.clear()
        except Exception:
            logger.warning("Could not end a code-defined run", exc_info=True)

    def unfinished(self, *, wait_ending: bool = False) -> None:
        """The end-of-run fallback: a run that started and never reported
        success did not succeed. First runs :attr:`before_end`, through which a
        package reads the turns the run completed (Claude reads its transcript), so the
        root carries the run's usage. Then ends the root and every open child with
        ERROR and ``error.type`` ``run_unfinished`` (``tool_error`` on an open
        ``execute_tool`` span), and tracks the error, the duration up to the last
        framework signal and the tokens spent, once. A noted :attr:`pending_error` is
        reported instead, with its own ``error.type``. *wait_ending* is for process
        exit, which nothing else will wait for: a run the package is still ending
        gives its :attr:`before_end` up to the bound :meth:`ending` set."""
        if self.ended:
            return
        wait = _BEFORE_END_WAIT_S
        if wait_ending and self.is_ending:
            wait = max(wait, self.ending_deadline - time.monotonic())
        self._run_before_end(wait)
        if self.pending_error is not None:
            self.fail(self.pending_error)
            return
        try:
            if not self._finish():
                return
            elapsed_ms = int((self._last_signal - self._started) * 1000)
            for key, span in list(self._children.items()):
                _mark_error(
                    span,
                    None,
                    error_type=TOOL_ERROR
                    if key.startswith("tool:")
                    else RUN_UNFINISHED,
                    message=RUN_UNFINISHED,
                )
            self._children.clear()
            if self.root is not None:
                self._write_root_usage()
                _mark_error(
                    self.root, None, error_type=RUN_UNFINISHED, message=RUN_UNFINISHED
                )
            self._track("$ld:ai:duration:total", elapsed_ms)
            self._track("$ld:ai:generation:error", 1)
            self._track_tokens()
        except Exception:
            logger.warning("Could not end a code-defined run", exc_info=True)

    def ending(self, within: float | None = None) -> None:
        """Says the package has seen the run end and is reading its last signals,
        such as a response Claude Code writes after its ``Stop`` hook, for up to
        *within* seconds (:data:`_ENDING_WAIT_S` when not given, capped at
        :data:`_ENDING_MAX_WAIT_S`). ``shutdown()`` then waits that long for the run
        to end before it ends the run as a fallback, and process exit gives its
        :attr:`before_end` that long. A fallback that cannot wait (a timeout, a
        release) still ends it through :attr:`before_end`, within
        :data:`_BEFORE_END_WAIT_S`."""
        if not self.ended:
            self._ending = True
            bound = _ENDING_WAIT_S if within is None else within
            self.ending_deadline = time.monotonic() + min(
                max(bound, 0.0), _ENDING_MAX_WAIT_S
            )

    @property
    def is_ending(self) -> bool:
        return self._ending and not self.ended

    def _run_before_end(self, wait: float = _BEFORE_END_WAIT_S) -> None:
        """Runs :attr:`before_end` once, on a worker thread, for at most
        :data:`_BEFORE_END_WAIT_S`: a cleanup that hangs must not hold up the timer,
        ``shutdown()`` or the exit hook. A fallback that lands while it runs waits
        on the same worker, up to the same deadline. Past it,
        :attr:`before_end_timeout` runs, and the run ends with what it has."""
        with self._before_end_lock:
            worker = self._before_end_worker
            if worker is None:
                hook, self.before_end = self.before_end, None
                if hook is None:
                    return

                def read() -> None:
                    try:
                        hook()
                    except Exception:
                        logger.warning(
                            "Could not read a run's completed turns", exc_info=True
                        )

                # In the caller's context, so judges and shadows the cleanup starts
                # keep the request's context.
                worker = threading.Thread(
                    target=contextvars.copy_context().run,
                    args=(read,),
                    name="launchdarkly-ai-run-end",
                    daemon=True,
                )
                self._before_end_worker = worker
                self._before_end_deadline = time.monotonic() + wait
                worker.start()
        worker.join(max(0.0, self._before_end_deadline - time.monotonic()))
        if not worker.is_alive():
            return
        with self._before_end_lock:
            on_timeout, self.before_end_timeout = self.before_end_timeout, None
        logger.warning(
            "Reading a run's completed turns took longer than its wait; ending the "
            "run with what it has"
        )
        if on_timeout is not None:
            try:
                on_timeout()
            except Exception:
                logger.warning("Could not end a run past its wait", exc_info=True)

    # ── after success ──

    def hold_after_success(self, *, bounded: bool = True) -> None:
        """Makes judges and shadows wait for :meth:`release_after_success`, for a
        package that sees when the framework's runner really returns. Call it before
        the run succeeds. *bounded* ``False`` is for a release that always comes (a
        wrapped runner call settling): the wait then has no ``run_timeout_seconds``
        cap, and only ``shutdown()`` ends it early."""
        if self._run_returned is None:
            self._run_returned = asyncio.Event()
        if not bounded:
            self._hold_bounded = False

    def release_after_success(self) -> None:
        """The framework's runner is returning: judges and shadows may start. They
        run on the loop, so they start only once the runner's caller next yields."""
        if self._run_returned is not None:
            self._run_returned.set()

    def release_after_sync_return(self) -> None:
        """A synchronous runner (``Runner.run_sync``) returned, and the loop it ran
        on stopped: judges and shadows start the next time that loop runs. If it
        has not run within ``run_timeout_seconds`` of now, they start on the SDK's
        own loop instead, and ``shutdown()`` drops them."""
        self.release_after_success()
        if self._success is None or self._started_after_success:
            return
        output, judge_output = self._success
        timeout = self.tracker.resolution.options.run_timeout_seconds
        try:
            self._sync_fallback = _spawn_on_sdk_loop(
                self._after_sync_timeout(timeout, output, judge_output)
            )
        except Exception:
            logger.debug("Could not start the SDK's own loop", exc_info=True)

    async def _after_sync_timeout(
        self, timeout: float, output: Any, judge_output: bool
    ) -> None:
        await asyncio.sleep(timeout)
        if self._claim_after_success():
            logger.debug(
                "A synchronous run's loop did not run again; starting its judges "
                "on the SDK's own loop"
            )
            await self._run_after_success(output, judge_output)

    def _claim_after_success(self) -> bool:
        with self._start_lock:
            if self._started_after_success or self._shutdowns != _shutdowns:
                return False
            self._started_after_success = True
            return True

    async def _wait_for_runner(self) -> None:
        held = self._run_returned
        if held is None:
            await asyncio.sleep(self.tracker.after_success_delay_s)
            return
        if not self._hold_bounded:
            await held.wait()
            return
        try:
            # Bounded by the run's own timeout, in case the end signal never comes.
            await asyncio.wait_for(
                held.wait(), self.tracker.resolution.options.run_timeout_seconds
            )
        except TimeoutError:
            logger.debug("A run's end signal never came; starting its judges")

    async def _after_success(self, output: Any, judge_output: bool) -> None:
        try:
            await self._wait_for_runner()
        except asyncio.CancelledError:
            self._move_to_sdk_loop(output, judge_output)
            raise
        if self._claim_after_success():
            if self._sync_fallback is not None:
                self._sync_fallback.cancel()
            await self._run_after_success(output, judge_output)

    def _move_to_sdk_loop(self, output: Any, judge_output: bool) -> None:
        """The wait before judges and shadows was cancelled, but not by
        ``shutdown()``: the run's loop is closing, as ``asyncio.run()`` cancels what
        is left when each request has its own loop. They start on the SDK's own loop
        instead, without waiting for the runner, whose loop is gone, and
        ``shutdown()`` cancels them there."""
        if self._shutdowns != _shutdowns or self._started_after_success:
            return
        try:
            if asyncio.get_running_loop() is _sdk_loop:
                return
            _spawn_on_sdk_loop(self._after_loop_closed(output, judge_output))
        except Exception:
            logger.debug("Could not start the SDK's own loop", exc_info=True)

    async def _after_loop_closed(self, output: Any, judge_output: bool) -> None:
        if self._claim_after_success():
            if self._sync_fallback is not None:
                self._sync_fallback.cancel()
            await self._run_after_success(output, judge_output)

    async def _run_after_success(self, output: Any, judge_output: bool) -> None:
        try:
            await self._judges(output, judge_output)
        except Exception:
            logger.warning("Judges of a code-defined run failed", exc_info=True)
        try:
            self._shadows()
        except Exception:
            logger.warning("Shadows of a code-defined run failed", exc_info=True)

    async def _judges(self, output: Any, judge_output: bool) -> None:
        resolution = self.tracker.resolution
        config = resolution.config or {}
        judges = (config.get("judgeConfiguration") or {}).get("judges") or []
        if not judges:
            return
        if not judge_output:
            logger.debug("Judges skipped: the run's output has an unknown shape")
            return
        handlers = self.tracker.handlers
        llm_response = judge_text(output)
        if resolution.options.skip_judges:
            # The application runs each task later with its own handlers, so coverage
            # is checked here only against the handlers it passed now, if any.
            tasks = await _build_judge_tasks(
                config=config,
                user_context=resolution.context,
                handler=handlers[0] if handlers else _NO_HANDLER,
                handlers=handlers if resolution.options.handlers else None,
                llm_response=llm_response,
                base_track_data=self.track_data,
                user_input=self.user_input,
                trajectory=self.trajectory(),
            )
            for task in tasks:
                _hand_over(resolution.options.on_judge_task, task, "on_judge_task")
            return
        if not handlers:
            _log_once(
                logging.DEBUG,
                (resolution.config_key, "judges_no_handlers"),
                "Judges of AI Config %r skipped: pass handlers= to run them",
                resolution.config_key,
            )
            return
        await run_judges(
            config=config,
            user_context=resolution.context,
            handler=handlers[0],
            handlers=handlers,
            user_input=self.user_input,
            llm_response=llm_response,
            base_track_data=self.track_data,
            trajectory=self.trajectory(),
        )

    def _shadows(self) -> None:
        resolution = self.tracker.resolution
        if (
            resolution.evaluation is None
            or not resolution.evaluation.shadow_configuration
        ):
            return
        handlers = self.tracker.handlers
        deferred = resolution.options.skip_shadows
        if self.user_input is None or (not handlers and not deferred):
            _log_once(
                logging.DEBUG,
                (resolution.config_key, "shadows_skipped"),
                "Shadows of AI Config %r skipped: they need handlers and the run's input",
                resolution.config_key,
            )
            return
        tasks = _prepare_tasks(
            config_key=resolution.config_key,
            evaluation=resolution.evaluation,
            primary_track_data=dict(self.track_data),
            # Deferred tasks run later with the app's own handlers, so coverage is
            # checked here only against the handlers it passed now, if any, as for
            # deferred judges.
            handlers=handlers if not deferred or resolution.options.handlers else None,
            user_input=self.user_input,
            context=resolution.context,
            variables=resolution.options.variables,
            history=self.history,
            timeout_seconds=resolution.options.shadow_timeout_seconds,
        )
        if resolution.options.skip_shadows:
            for task in tasks:
                _hand_over(resolution.options.on_shadow_task, task, "on_shadow_task")
            return
        _start_shadows(tasks, handlers)


async def _no_handler(*args: Any) -> dict[str, Any]:  # pragma: no cover - never called
    raise RuntimeError("no handler")


#: The parent-handler placeholder for deferred judge tasks built with no handlers.
_NO_HANDLER = ProviderHandler(fn=_no_handler, provides_for=("", "messages"))


def _hand_over(callback: Callable[[Any], Any] | None, task: Any, name: str) -> None:
    """Passes a deferred task to the application's callback. A callback that raises is
    logged, and the run is unaffected."""
    if callback is None:
        return
    try:
        result = callback(task)
        if inspect.iscoroutine(result):
            _spawn(result)
    except Exception:
        logger.warning("%s raised; the task was dropped", name, exc_info=True)


def _end_open(span: Any) -> None:
    try:
        if span is not None and span.is_recording():
            span.end()
    except Exception:
        pass


# ─── The core prompt form ────────────────────────────────────────────────────


@dataclass(frozen=True)
class ResolvedPrompt:
    """What :func:`resolve_prompt` decided for one request.

    ``prompt`` has the shape of the prompt passed in. ``source`` is ``linked`` (the
    code's own content, tracked under the linked variation), ``variation`` (another
    variation's prompt, model and parameters) or ``fallback`` (the code's own values,
    untracked). Run the provider call through :meth:`track`."""

    prompt: str | list[dict[str, Any]]
    model: str | None
    provider: str | None
    parameters: dict[str, Any]
    source: ResolvedSource
    variation_key: str | None = None
    _tracker: Any = field(default=None, init=False, repr=False, compare=False)

    async def track(
        self,
        call: Callable[[], Any],
        *,
        input: str | None = None,
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> Any:
        """Runs *call*, the application's own provider call, and tracks it as one run.

        *call* takes no arguments and returns the provider's response, or an awaitable
        of it. The response is returned unchanged, and an error *call* raises is raised
        unchanged, after the run is tracked as ``$ld:ai:generation:error`` with
        ``error.type`` set to the error's class (``cancelled`` for a cancellation).
        A ``KeyboardInterrupt`` or ``SystemExit`` is raised and sends nothing, as
        with ``config()``.
        Usage and output text are read from the OpenAI Chat Completions and
        Responses, Anthropic Messages, Bedrock Converse and LangChain ``AIMessage``
        shapes.

        Pass *input*, the user's input, for judges and shadows to read. A shadow runs
        the candidate variation on *input*, after *history* when given: the earlier
        conversation turns, as ``{"role": "user" | "assistant", "content": ...}``
        messages. The resolved prompt's own messages are never used as history:
        when another variation is served they are its template, not the
        conversation. On a ``fallback`` result, *call* runs and nothing is
        recorded."""
        tracker: _Tracker | None = self._tracker
        run = tracker.start_run() if tracker is not None else None
        chat = _start_chat_span(run, self) if run is not None else None
        if run is not None:
            run.set_input(
                input,
                _conversation(history),
                system_prompt=_system_text(self.prompt),
            )
        try:
            response = call()
            if inspect.isawaitable(response):
                response = await response
        except (KeyboardInterrupt, SystemExit):
            # The process going away: as with ``config()``, nothing is sent, and the
            # run is dropped so the end-of-run fallback does not report it either.
            if run is not None:
                run.discard()
            raise
        except BaseException as err:
            # BaseException, so a cancelled call (``CancelledError``) is reported as
            # ``cancelled`` at once, with what it spent, rather than left for the
            # end-of-run fallback.
            if run is not None:
                if chat is not None:
                    run.close_child("chat")
                    _mark_error(chat, err)
                run.fail(err)
            raise
        if run is not None:
            _finish_prompt_run(run, chat, self, response)
        return response


def _conversation(
    history: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """The app's earlier conversation turns, given to ``track(history=...)``, as the
    text messages shadows replay before the input. A turn whose content is a block
    list keeps its text blocks, joined. Turns of any other role are dropped."""
    turns = []
    for message in history or ():
        role = _get(message, "role")
        if role not in ("user", "assistant"):
            continue
        content = _get(message, "content")
        text = content if isinstance(content, str) else _text_blocks(content)
        turns.append({"role": role, "content": text})
    return turns


def _system_text(prompt: Any) -> str | None:
    if isinstance(prompt, str):
        return prompt or None
    if isinstance(prompt, list):
        parts = [
            str(_get(m, "content") or "") for m in prompt if _get(m, "role") == "system"
        ]
        return "\n".join(parts) or None
    return None


def _span_provider(provider: str | None) -> str:
    name = (provider or "").lower()
    return "aws.bedrock" if name == "bedrock" else name


def _start_chat_span(run: _Run, resolved: ResolvedPrompt) -> Any:
    try:
        if not _HAS_OTEL:
            return None
        model = resolved.model or ""
        span = trace.get_tracer(TRACER_NAME).start_span(
            f"chat {model}", context=run.parent
        )
        span.set_attribute("gen_ai.operation.name", "chat")
        set_model_identity_attributes(span, _span_provider(resolved.provider), model)
        if run.capture and isinstance(resolved.prompt, list):
            set_input_content_attributes(
                span,
                True,
                messages=[
                    text_message(str(_get(m, "role")), str(_get(m, "content") or ""))
                    for m in resolved.prompt
                ],
            )
        run.open_child("chat", span)
        return span
    except Exception:
        logger.warning("Could not open the chat span", exc_info=True)
        return None


def _finish_prompt_run(
    run: _Run, chat: Any, resolved: ResolvedPrompt, response: Any
) -> None:
    try:
        usage = _response_usage(response)
        text = _response_text(response)
        run.add_usage(usage)
        if chat is not None:
            run.close_child("chat")
            chat.set_attribute(
                "gen_ai.response.model",
                str(_get(response, "model") or resolved.model or ""),
            )
            set_usage_span_attributes(chat, usage or SpanUsage())
            if text is not None:
                set_output_content_attributes(
                    chat, run.capture, [text_message("assistant", text)]
                )
            chat.set_status(StatusCode.OK)
            chat.end()
        run.succeed(text, judge_output=text is not None)
    except Exception:
        # The provider call succeeded; only reading it failed. The run is still a
        # success, with what was recorded, and its judges are skipped.
        logger.warning("Could not track the provider call", exc_info=True)
        run.succeed(None, judge_output=False)


def _response_usage(response: Any) -> SpanUsage | None:
    """Usage from a known response shape, cache-folded, or ``None``."""
    usage_metadata = _get(response, "usage_metadata")
    if usage_metadata:
        # LangChain AIMessage: input already includes cache reads.
        return SpanUsage(
            input=number_or_zero(_get(usage_metadata, "input_tokens")),
            output=number_or_zero(_get(usage_metadata, "output_tokens")),
        )
    usage = _get(response, "usage")
    if usage is None:
        return None
    if _get(usage, "prompt_tokens") is not None:
        # OpenAI Chat Completions: prompt_tokens includes cached tokens.
        return SpanUsage(
            input=number_or_zero(_get(usage, "prompt_tokens")),
            output=number_or_zero(_get(usage, "completion_tokens")),
        )
    if _get(usage, "inputTokens") is not None:
        # Bedrock Converse reports cache beside the input count.
        read = number_or_zero(_get(usage, "cacheReadInputTokens"))
        write = number_or_zero(_get(usage, "cacheWriteInputTokens"))
        return SpanUsage(
            input=number_or_zero(_get(usage, "inputTokens")) + read + write,
            output=number_or_zero(_get(usage, "outputTokens")),
            cache_read=read,
            cache_creation=write,
        )
    if _get(usage, "input_tokens") is not None:
        if _get(response, "output") is not None and _get(response, "content") is None:
            # OpenAI Responses: input_tokens includes cached tokens.
            return SpanUsage(
                input=number_or_zero(_get(usage, "input_tokens")),
                output=number_or_zero(_get(usage, "output_tokens")),
            )
        # Anthropic Messages reports cache beside the input count.
        bag = usage if isinstance(usage, Mapping) else _object_fields(usage)
        return add_cached_tokens_to_input(dict(bag))
    return None


def _object_fields(obj: Any) -> dict[str, Any]:
    return {
        key: getattr(obj, key, None)
        for key in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    }


def _response_text(response: Any) -> str | None:
    """The output text of a known response shape, or ``None`` for an unknown one."""
    if isinstance(response, str):
        return response
    choices = _get(response, "choices")
    if isinstance(choices, list) and choices:
        content = _get(_get(choices[0], "message"), "content")
        return content if isinstance(content, str) else ""
    if _get(response, "usage_metadata") is not None or (
        type(response).__name__ == "AIMessage"
    ):
        from .content import lang_chain_content_text

        return lang_chain_content_text(_get(response, "content"))
    output_text = _get(response, "output_text")
    if isinstance(output_text, str):
        return output_text
    converse = _get(_get(response, "output"), "message")
    if converse is not None:
        return _text_blocks(_get(converse, "content"))
    content = _get(response, "content")
    if isinstance(content, list):
        return _text_blocks(content)
    output = _get(response, "output")
    if isinstance(output, list):
        texts = [
            _text_blocks(_get(item, "content"))
            for item in output
            if _get(item, "type") == "message"
        ]
        return "".join(texts)
    return None


def _text_blocks(blocks: Any) -> str:
    if not isinstance(blocks, list):
        return ""
    parts = []
    for block in blocks:
        text = _get(block, "text")
        if isinstance(text, str) and _get(block, "type") in (
            None,
            "text",
            "output_text",
        ):
            parts.append(text)
    return "".join(parts)


def _tracker_for(
    resolution: _Resolution,
    *,
    tracer_name: str,
    provider: str,
    legacy_system: str | None = None,
    own_handler: ProviderHandler | None = None,
    tools_available: Sequence[str] = (),
    system_prompt: str | None = None,
    after_success_delay_s: float = _AFTER_RUN_DELAY_S,
    exact_end: bool = False,
    pause_while_open: bool = False,
) -> _Tracker:
    """The tracking for a tracked row, for a package's object form. *exact_end*
    is for a form that reports every run's end itself: no run timer is armed."""
    return _Tracker(
        resolution,
        tracer_name=tracer_name,
        provider=provider,
        legacy_system=legacy_system,
        own_handler=own_handler,
        tools_available=tools_available,
        system_prompt=system_prompt,
        after_success_delay_s=after_success_delay_s,
        exact_end=exact_end,
        pause_while_open=pause_while_open,
    )


async def resolve_prompt(
    prompt: str | list[dict[str, Any]],
    *,
    key: str,
    context: LDContext,
    linked_variation: str,
    model: str | None = None,
    provider: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    variables: Mapping[str, Any] | None = None,
    handlers: Sequence[ProviderHandler] | None = None,
    skip_judges: bool = False,
    on_judge_task: Callable[[JudgeTask], Any] | None = None,
    skip_shadows: bool = False,
    on_shadow_task: Callable[[ShadowTask], Any] | None = None,
    shadow_timeout_seconds: float = 30.0,
    capture_content: bool | None = None,
    run_timeout_seconds: float = 600.0,
) -> ResolvedPrompt:
    """Resolves a prompt the application keeps in code against AI Config *key*.

    The code's *prompt* (a string or a message list), *model*, *provider* and
    *parameters* are the default, and LaunchDarkly decides per request:

    * When the linked variation is served (its key equals *linked_variation*) and a
      repository owns it, the code's values are returned unchanged, tracked under that
      variation. When LaunchDarkly owns it (``_ldMeta.managedInCode`` is ``false``),
      its content is returned as for another variation, ``source="variation"``.
    * When another variation is served, its prompt (rendered with *variables* and
      ``ldContext``), model, provider and parameters are returned, tracked under it.
      Its parameters are merged key by key over the code's.
    * When the config is off, missing, unreachable or invalid, the code's values are
      returned with ``source="fallback"`` and nothing is tracked.

    Only model settings from the variation's ``model.parameters`` are returned
    (``temperature``, ``max_tokens``, ``reasoning_effort`` and the like), never
    connection settings such as ``base_url``, ``api_key`` or ``extra_headers``.

    Run the provider call through ``await resolved.track(call, input=...)``. Its
    return or raise ends the run, so *run_timeout_seconds* is accepted for parity
    with the other forms and never ends a call still in flight. The
    variation's judges then run in the background, through *handlers*; with
    ``skip_judges=True`` each ``JudgeTask`` goes to *on_judge_task* instead. Sampled
    shadows run after them through *handlers* when ``track`` was given ``input``;
    with ``skip_shadows=True`` each ``ShadowTask`` goes to *on_shadow_task*.

    Never raises for a LaunchDarkly condition. Raises ``ValueError`` only for an
    empty *linked_variation*, a skip flag without its callback, *skip_shadows* or
    *on_shadow_task* without *handlers*, or a bad timeout.
    """
    report_usage("client.resolvePrompt")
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
    )
    code_parameters = dict(parameters or {})
    fallback = ResolvedPrompt(
        prompt=prompt,
        model=model,
        provider=provider,
        parameters=code_parameters,
        source="fallback",
    )
    resolution = await _resolve(key, context, linked_variation, options)
    if not resolution.tracked:
        return fallback
    try:
        resolution = _check_drift(resolution, prompt, model, provider)
        if resolution.source == "linked":
            result = ResolvedPrompt(
                prompt=prompt,
                model=model,
                provider=provider,
                parameters=code_parameters,
                source="linked",
                variation_key=resolution.variation_key,
            )
        else:
            result = ResolvedPrompt(
                prompt=_served_prompt(resolution, prompt),
                model=_served_model(resolution) or model,
                provider=_served_provider(resolution) or provider,
                parameters={
                    **code_parameters,
                    **_served_parameters(resolution.config or {}),
                },
                source="variation",
                variation_key=resolution.variation_key,
            )
        tracker = _tracker_for(
            resolution,
            tracer_name=TRACER_NAME,
            provider=_span_provider(result.provider),
            exact_end=True,
        )
        object.__setattr__(result, "_tracker", tracker)
        return result
    except Exception as err:
        _sdk_failed(resolution, err)
        return fallback
