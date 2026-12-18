"""
Shadow requests.

``config().invoke()`` and ``config().stream()`` also run the shadow variations
LaunchDarkly attaches to the matched targeting rule or the fallthrough. The served
variation runs as it always has. Once it succeeds, each sampled shadow runs on the
same input in the background, or, with ``skip_shadows=True``, is returned as a
``ShadowTask`` to run later with ``run_shadow()``. The shadow variation's judges
score its response, which is then discarded. Every event a shadow sends, its own and
its judges', is tracked under a ``$ld:ai-shadow:`` key with ``isShadow``, never under
a ``$ld:ai:`` key, so it counts toward no metric that reads AI Config events.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from opentelemetry import context as otel_context

from .conversation import _CONV_KEY, _conversation_id_from
from .judge_scoring import judge_text
from .judges import _run_judges as _run_core_judges
from .lifecycle import (
    _existing_client,
    _extract_existing_variation,
    _fetch_variation,
    _parse_variation,
)
from .sdk_usage import report_usage
from .shutdown_hooks import register_shutdown_hook
from .tracking import _execute_and_track, make_track_data
from .types import (
    AiConfigRep,
    JudgeResult,
    LDClientInterface,
    LDContext,
    ProviderHandler,
    ShadowResult,
    ShadowTask,
    VariationMeta,
)
from .utils import (
    _context_identity_from_ld_context,
    _resolve_output_format_response,
    parse_usage,
    select_handler,
)

__all__ = ["ShadowResult", "ShadowTask", "run_shadow"]

logger = logging.getLogger("launchdarkly_ai_server.shadows")

_FALLTHROUGH = "fallthrough"
_SHADOW_ONLY_KEYS = ("tools", "shadowConfiguration")
_BUCKET_SCALE = float(0xFFFFFFFFFFFFFFF)
_AI_PREFIX = "$ld:ai:"
_SHADOW_PREFIX = "$ld:ai-shadow:"

_running: set[asyncio.Task[ShadowResult]] = set()


async def run_shadow(task: ShadowTask, handlers: list[ProviderHandler]) -> ShadowResult:
    """
    Runs and tracks one ``ShadowTask``, such as one returned in
    ``ProviderResponse.shadow_tasks`` by ``config(..., skip_shadows=True)``.

    Never raises; a failure is tracked and returned in ``error``. Pass handlers for
    every provider the shadow variations use.
    """
    report_usage("client.runShadow")
    return await _run(task, handlers)


_DEFAULT_TIMEOUT_SECONDS = 30.0


def _is_valid_timeout(timeout_seconds: Any) -> bool:
    return (
        isinstance(timeout_seconds, (int, float))
        and not isinstance(timeout_seconds, bool)
        and math.isfinite(timeout_seconds)
        and timeout_seconds > 0
    )


def _check_timeout(
    shadow_timeout_seconds: float, name: str = "shadow_timeout_seconds"
) -> None:
    if not _is_valid_timeout(shadow_timeout_seconds):
        raise ValueError(f"{name} must be a finite number greater than 0")


def _task_timeout(task: ShadowTask) -> float:
    """The task's ``timeout_seconds``, or the 30 second default when a task rebuilt
    outside ``config()`` carries one that is not a finite number greater than 0."""
    if _is_valid_timeout(task.timeout_seconds):
        return float(task.timeout_seconds)
    logger.warning(
        "Shadow task timeout_seconds %r is not a finite number greater than 0; using %ss",
        task.timeout_seconds,
        _DEFAULT_TIMEOUT_SECONDS,
    )
    return _DEFAULT_TIMEOUT_SECONDS


def _cancel_running() -> None:
    from .code_defined import _cancel_task

    for task in list(_running):
        _cancel_task(task)
    _running.clear()


register_shutdown_hook("Shadow requests", _cancel_running)


async def _wait_for_shadows_for_testing() -> None:
    loop = asyncio.get_running_loop()
    while True:
        pending = [t for t in list(_running) if t.get_loop() is loop and not t.done()]
        if not pending:
            break
        await asyncio.gather(*pending, return_exceptions=True)


@dataclass(frozen=True)
class _Evaluation:
    """One evaluation of the served AI Config: the parsed variation (as
    ``extract_variation`` returns it, without ``shadowConfiguration``), and what
    shadow selection needs."""

    variation: dict[str, Any]
    reason: Any
    shadow_configuration: Any


async def _evaluate(config_key: str, context: LDContext) -> _Evaluation:
    raw, reason = await _fetch_variation(config_key, context, with_reason=True)
    shadow_configuration = None
    if isinstance(raw, dict):
        shadow_configuration = raw.get("shadowConfiguration")
        raw = {k: v for k, v in raw.items() if k != "shadowConfiguration"}
    return _Evaluation(
        variation=_parse_variation(config_key, raw),
        reason=reason,
        shadow_configuration=shadow_configuration,
    )


def _prepare_tasks(
    *,
    config_key: str,
    evaluation: _Evaluation,
    primary_track_data: dict[str, Any] | None,
    handlers: list[ProviderHandler] | None,
    user_input: str | None,
    context: LDContext,
    variables: dict[str, Any] | None,
    history: list[dict[str, Any]] | None,
    timeout_seconds: float,
) -> list[ShadowTask]:
    """The sampled shadows of one served call that succeeded. Never raises: a
    failure here must not reach the served response. *handlers* ``None`` skips the
    handler check, for tasks handed to an app that runs them with its own."""
    if not primary_track_data:
        return []
    try:
        return _select_tasks(
            config_key=config_key,
            evaluation=evaluation,
            primary_track_data=primary_track_data,
            handlers=handlers,
            user_input=user_input,
            context=context,
            variables=variables,
            history=history,
            timeout_seconds=timeout_seconds,
        )
    except Exception:
        logger.warning(
            "Skipping shadow requests: they could not be prepared", exc_info=True
        )
        return []


def _start(tasks: list[ShadowTask], handlers: list[ProviderHandler]) -> None:
    """Runs each task in the background. ``shutdown()`` cancels any still running."""
    if not tasks:
        return
    loop = asyncio.get_running_loop()
    for task in tasks:
        running = loop.create_task(_run(task, handlers))
        _running.add(running)
        running.add_done_callback(_running.discard)


def _slot(reason: Any) -> str | None:
    if not isinstance(reason, dict):
        return None
    kind = reason.get("kind")
    if kind == "FALLTHROUGH":
        return _FALLTHROUGH
    if kind == "RULE_MATCH" and isinstance(reason.get("ruleId"), str):
        return str(reason["ruleId"])
    return None


def _valid_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    numbers_ok = all(
        isinstance(entry.get(k), (int, float)) and not isinstance(entry.get(k), bool)
        for k in ("samplingRate", "endsAt")
    )
    strings_ok = all(
        isinstance(entry.get(k), str) and entry.get(k) for k in ("id", "variationKey")
    )
    return numbers_ok and strings_ok


def _in_sample(shadow_id: str, context: LDContext, sampling_rate: float) -> bool:
    identity = _context_identity_from_ld_context(context)
    if identity is None:
        return False
    if sampling_rate >= 1:
        return True
    canonical, _ = identity
    digest = hashlib.sha1(f"{shadow_id}.{canonical}".encode(), usedforsecurity=False)
    bucket = int(digest.hexdigest()[:15], 16) / _BUCKET_SCALE
    return bucket < sampling_rate


def _shadow_variation(
    config_key: str, raw: Any
) -> tuple[AiConfigRep, VariationMeta] | None:
    if not isinstance(raw, dict):
        return None
    try:
        parsed = _parse_variation(
            config_key, {k: v for k, v in raw.items() if k not in _SHADOW_ONLY_KEYS}
        )
    except RuntimeError:
        return None
    return parsed["config"], parsed["meta"]


def _select_tasks(
    *,
    config_key: str,
    evaluation: _Evaluation,
    primary_track_data: dict[str, Any],
    handlers: list[ProviderHandler] | None,
    user_input: str | None,
    context: LDContext,
    variables: dict[str, Any] | None,
    history: list[dict[str, Any]] | None,
    timeout_seconds: float,
) -> list[ShadowTask]:
    slot = _slot(evaluation.reason)
    configuration = evaluation.shadow_configuration
    if slot is None or not isinstance(configuration, dict):
        return []
    shadows = configuration.get("shadows")
    variations = configuration.get("variations")
    if not isinstance(shadows, dict) or not isinstance(variations, dict):
        return []
    entries = shadows.get(slot)
    if not isinstance(entries, list):
        return []

    primary_variation_key = primary_track_data.get("variationKey", "")
    conversation = _conversation_id_from(otel_context.get_current())
    now_ms = time.time() * 1000
    tasks: list[ShadowTask] = []
    for entry in entries:
        if not _valid_entry(entry) or entry["endsAt"] <= now_ms:
            continue
        if not _in_sample(entry["id"], context, float(entry["samplingRate"])):
            continue
        parsed = _shadow_variation(config_key, variations.get(entry["variationKey"]))
        if parsed is None:
            continue
        shadow_config, shadow_meta = parsed
        if handlers is not None:
            try:
                select_handler(shadow_config, shadow_meta, handlers)
            except Exception:
                logger.debug("No handler for shadow request %s", entry["id"])
                continue
        tasks.append(
            ShadowTask(
                config_key=config_key,
                shadow_request_id=entry["id"],
                shadow_config=shadow_config,
                shadow_meta=shadow_meta,
                user_input=user_input,
                history=list(history) if history else None,
                variables=dict(variables) if variables else None,
                user_context=copy.deepcopy(context),
                timeout_seconds=timeout_seconds,
                track_data={
                    "runId": primary_track_data.get("runId"),
                    "isShadow": True,
                    "primaryVariationKey": primary_variation_key,
                    "shadowRequestId": entry["id"],
                    "ownerKind": entry.get("ownerKind", ""),
                    "ownerId": entry.get("ownerId", ""),
                },
                span_attributes={
                    "launchdarkly.is_shadow": True,
                    "launchdarkly.shadow.request.id": entry["id"],
                    "launchdarkly.shadow.primary.variation.key": primary_variation_key,
                },
                conversation_id=conversation,
            )
        )
    return tasks


async def _run(task: ShadowTask, handlers: list[ProviderHandler]) -> ShadowResult:
    run_id = task.track_data.get("runId")
    extra = _shadow_fields(task)
    # The shadow reports only to the client current now. Its handler stage captures
    # that client itself; the judge stage, which runs later, is held to it here.
    client = _existing_client()
    try:
        handler = select_handler(task.shadow_config, task.shadow_meta, handlers)
        with _bound_conversation(task.conversation_id):
            result = await _execute_and_track(
                config_key=task.config_key,
                config=task.shadow_config,
                meta=task.shadow_meta,
                user_context=task.user_context,
                handler=_with_deadline(handler, _task_timeout(task)),
                user_input=task.user_input,
                tool_handlers=None,
                variables=task.variables,
                history=list(task.history) if task.history else None,
                run_id=run_id,
                extra_track_data=extra,
                span_attributes=task.span_attributes,
                feature_flag_event=False,
                event_key=_shadow_event_key,
            )
            judge_results = await _run_judges(task, handler, handlers, result, client)
    except _ShadowTimeout:
        return _failed(task, "timeout")
    except Exception as err:
        return _failed(task, str(err) or type(err).__name__)
    return ShadowResult(
        usage=result["usage"],
        track_data=result["track_data"],
        judge_results=judge_results or None,
    )


async def _run_judges(
    task: ShadowTask,
    handler: ProviderHandler,
    handlers: list[ProviderHandler],
    result: dict[str, Any],
    client: LDClientInterface | None,
) -> dict[str, JudgeResult]:
    """Scores the shadow's response with its own judges, outside the shadow timeout.

    Judges resolve through the client already set up and never start one, so
    with no live client they are skipped. They also report only to *client*, the
    one current when the shadow started: once ``shutdown()`` has run, or another
    client has been installed, they run no more judges and track nothing."""

    def shadow_client() -> LDClientInterface | None:
        return client if client is not None and _existing_client() is client else None

    if shadow_client() is None:
        return {}
    try:
        response = _resolve_output_format_response(
            result["response"], task.shadow_config.get("outputFormat")
        )
        return await _run_core_judges(
            config=task.shadow_config,
            user_context=task.user_context,
            handler=handler,
            handlers=handlers,
            user_input=task.user_input,
            trajectory=result.get("trajectory", ""),
            llm_response=judge_text(response),
            base_track_data=result["track_data"],
            resolve=_extract_existing_variation,
            event_key=_shadow_event_key,
            judge_extra_track_data=_shadow_fields(task),
            client_for=shadow_client,
        )
    except Exception:
        logger.warning("Shadow request judges failed", exc_info=True)
        return {}


def _shadow_event_key(key: str) -> str:
    """The key a shadow sends in place of *key*.

    ``$ld:ai:<rest>`` becomes ``$ld:ai-shadow:<rest>``, a key already under
    ``$ld:ai-shadow:`` is kept, and any other key, such as a judge's custom
    metric key, is prefixed with ``$ld:ai-shadow:``."""
    if key.startswith(_SHADOW_PREFIX):
        return key
    if key.startswith(_AI_PREFIX):
        return _SHADOW_PREFIX + key[len(_AI_PREFIX) :]
    return _SHADOW_PREFIX + key


@contextmanager
def _bound_conversation(conversation: str | None) -> Iterator[None]:
    token = otel_context.attach(otel_context.set_value(_CONV_KEY, conversation))
    try:
        yield
    finally:
        otel_context.detach(token)


def _shadow_fields(task: ShadowTask) -> dict[str, Any]:
    """The fields every shadow event carries, without the run id, which a judge
    call's own events take from the judge call."""
    return {k: v for k, v in task.track_data.items() if k != "runId"}


def _failed(task: ShadowTask, error: str) -> ShadowResult:
    track_data = make_track_data(
        config_key=task.config_key,
        config=task.shadow_config,
        meta=task.shadow_meta,
        run_id=task.track_data.get("runId"),
        extra_track_data=task.track_data,
    )
    return ShadowResult(usage=parse_usage({}), track_data=dict(track_data), error=error)


class _ShadowTimeout(Exception):
    pass


def _with_deadline(handler: ProviderHandler, timeout_seconds: float) -> ProviderHandler:
    async def timed(*args: Any) -> Any:
        deadline = asyncio.timeout(timeout_seconds)
        try:
            async with deadline:
                result = await handler(*args)
        except TimeoutError:
            if deadline.expired():
                raise _ShadowTimeout("timeout") from None
            raise
        if deadline.expired():
            raise _ShadowTimeout("timeout")
        return result

    return ProviderHandler(
        fn=timed,
        provides_for=handler.provides_for,
        capture_content=handler.capture_content,
    )
