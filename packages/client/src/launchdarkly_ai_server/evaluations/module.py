from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast, overload

from ..lifecycle import _flush_tracer_provider, get_client, init_client
from ..utils import normalize_mode, registration_key
from .api import (
    DEFAULT_BASE_URI,
    EvaluationsError,
    LDApiClient,
    Transport,
    check_string_keys,
    segment,
    urllib_transport,
)
from .criteria import Criterion, Judge
from .runner import (
    EvalHandler,
    EvaluationsRunner,
    _provides_for,
    describe_handlers,
    prompt_mode_error,
    render_row,
    select_eval_handler,
)
from .tools import EvalTool, ToolsClient, tool_handlers, validate_tools
from .types import (
    AIConfig,
    AIConfigVariation,
    DatasetRef,
    DatasetRow,
    EvalRunResult,
    EvalVerdict,
    GenerationConfig,
    GenerationOverrides,
    InlineDatasetRow,
    RunSummary,
)

logger = logging.getLogger(__name__)

DEFAULT_UI_BASE_URI = "https://app.launchdarkly.com"
SUMMARY_POLL_INTERVAL_SECONDS = 2.0
SUMMARY_POLL_TIMEOUT_SECONDS = 180.0
VERDICT_POLL_TIMEOUT_SECONDS = 30.0
# The states besides COMPLETE that LaunchDarkly treats as terminal: a run in
# them never completes, so it never gets a verdict. TEMPORARY_ERROR is left
# out on purpose: it is a legacy state the server can still complete.
_UNJUDGED_RUN_STATES = frozenset({"CANCELLED", "PERMANENT_ERROR"})
INLINE_ROW_FIELDS = ("rowIdx", "input", "expectedOutput", "variables", "metadata")
GENERATION_MODES = ("completion", "agent")


def _render_inline_row(row: DatasetRow) -> DatasetRow:
    return render_row(
        row.row_index,
        input_value=row.input,
        expected_value=row.expected_output,
        variables_value=row.variables,
        metadata_value=row.metadata,
    )


def _normalize_inline_rows(rows: Sequence[InlineDatasetRow]) -> list[DatasetRow]:
    """Validate caller-supplied rows, returning them raw and indexed by position.

    Pure, so a malformed row fails before any records are created. Each row
    is held to the upload schema, so the server cannot reject a batch the
    harness has already accepted. The values stay unrendered: they are
    uploaded as stored rows, which the server renders the same way it renders
    a hosted dataset's.
    """
    if not rows:
        raise EvaluationsError("Inline dataset is empty")
    normalized: list[DatasetRow] = []
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise EvaluationsError(f"Inline dataset row {position} must be a mapping")
        unknown = sorted(str(key) for key in row if key not in INLINE_ROW_FIELDS)
        if unknown:
            raise EvaluationsError(
                f"Inline dataset row {position} has unknown fields: "
                + ", ".join(repr(key) for key in unknown)
                + ". Expected any of: "
                + ", ".join(repr(key) for key in INLINE_ROW_FIELDS)
            )
        row_idx = row.get("rowIdx")
        if row_idx is not None and (isinstance(row_idx, bool) or row_idx != position):
            raise EvaluationsError(
                f"Inline dataset row {position} has rowIdx {row_idx!r}; "
                "an inline row's index is its position in the list"
            )
        row_input = row.get("input")
        if not isinstance(row_input, str) or not row_input:
            raise EvaluationsError(
                f"Inline dataset row {position} input must be a non-empty string"
            )
        expected_output = row.get("expectedOutput")
        if expected_output is not None and not isinstance(expected_output, str):
            raise EvaluationsError(
                f"Inline dataset row {position} expectedOutput must be a string"
            )
        for field_name in ("variables", "metadata"):
            value = row.get(field_name)
            if value is None:
                continue
            if not isinstance(value, Mapping):
                raise EvaluationsError(
                    f"Inline dataset row {position} {field_name} must be a mapping"
                )
            # NaN and Infinity are rejected: json.dumps would otherwise emit
            # them as bare tokens, which are not valid JSON. Non-str keys are
            # rejected rather than coerced; json.dumps runs first so circular
            # references fail there instead of recursing in the key check.
            try:
                json.dumps(value, allow_nan=False)
                check_string_keys(value)
            except (TypeError, ValueError) as error:
                raise EvaluationsError(
                    f"Inline dataset row {position} {field_name} must be "
                    f"JSON-encodable without NaN or Infinity: {error}"
                ) from error
        variables = row.get("variables")
        metadata = row.get("metadata")
        normalized.append(
            DatasetRow(
                row_index=position,
                input=row_input,
                expected_output=expected_output,
                variables=dict(variables) if variables else {},
                metadata=dict(metadata) if metadata is not None else None,
            )
        )
    return normalized


def _env(name: str) -> str | None:
    """Read an env var, treating blank/whitespace-only values as unset."""
    value = os.environ.get(name, "").strip()
    return value if value else None


def _resolve_host(option: str | None, env_name: str, default: str) -> str:
    """Resolve a host: option, then env var, then default. Blank counts as unset."""
    return (option or "").strip() or _env(env_name) or default


def _initialized_client() -> Any | None:
    """Return the SDK singleton when one is initialized, otherwise ``None``."""
    try:
        return get_client()
    except RuntimeError:
        return None


def _can_emit_events(client: Any) -> bool:
    return callable(getattr(client, "track", None)) and callable(
        getattr(client, "flush", None)
    )


def _is_terminal_summary(summary: RunSummary) -> bool:
    accounted_rows = summary.passed_rows + summary.failed_rows + summary.error_rows
    return (
        summary.total_rows > 0
        and summary.pending_rows == 0
        and accounted_rows == summary.total_rows
    )


def _expects_verdict(summary: RunSummary) -> bool:
    """Whether LaunchDarkly will rule on this run against a pass rate.

    True when the summary reports at least one criterion with a pass rate
    threshold. The thresholds come from the run's stored evaluation, not from
    the criteria this process passed in, and an empty list is how LaunchDarkly
    says it does not serve verdicts for this project.
    """
    return any(
        criterion.pass_rate_threshold is not None for criterion in summary.criteria
    )


def _handler_mode(mode: str) -> Literal["agent", "messages"]:
    """Return the handler mode for a validated generation mode."""
    return "agent" if mode == "agent" else "messages"


def _merge_generation(
    base: GenerationOverrides, override: GenerationOverrides | None
) -> dict[str, Any]:
    """Layer a caller's generation settings over a fetched variation's.

    Keys the caller sets replace the fetched ones, except ``parameters``, which
    merge key by key so overriding ``temperature`` keeps a fetched
    ``max_tokens``. ``instructions`` and ``messages`` are one prompt slot:
    supplying either discards both fetched values, so a caller swapping an
    agent prompt for a message list does not trip the mutual-exclusion check.
    """
    merged: dict[str, Any] = dict(base)
    if not override:
        return merged
    if "instructions" in override or "messages" in override:
        merged.pop("instructions", None)
        merged.pop("messages", None)
    for field_name, value in override.items():
        if field_name == "parameters" and isinstance(value, Mapping):
            base_parameters = merged.get("parameters")
            merged["parameters"] = {
                **(base_parameters if isinstance(base_parameters, Mapping) else {}),
                **value,
            }
        else:
            merged[field_name] = value
    return merged


class EvaluationsModule:
    """Entry point for running LaunchDarkly evaluations from customer code."""

    def __init__(
        self,
        api_client: LDApiClient,
        project_key: str,
        sdk_key: str | None,
        ui_base_uri: str = DEFAULT_UI_BASE_URI,
    ) -> None:
        self._api = api_client
        self._project_key = project_key
        self._sdk_key = sdk_key
        self._ui_base_uri = ui_base_uri.rstrip("/")
        self._runner = EvaluationsRunner(api_client)
        self._tools = ToolsClient(api_client, project_key)

    @property
    def project_key(self) -> str:
        """Project that holds this module's evaluations, tools, and datasets."""
        return self._project_key

    @property
    def tools(self) -> ToolsClient:
        """Reader for tools in the LaunchDarkly tool library."""
        return self._tools

    @property
    def sdk_key(self) -> str | None:
        """SDK key whose event transport carries generation results to LaunchDarkly."""
        return self._sdk_key

    @property
    def ui_base_uri(self) -> str:
        """LaunchDarkly application host used for evaluation-run links."""
        return self._ui_base_uri

    @overload
    async def run(
        self,
        *,
        key: str,
        dataset: str | Sequence[InlineDatasetRow],
        generation: GenerationConfig,
        handler: EvalHandler | None = None,
        handlers: Sequence[EvalHandler] | None = None,
        ai_config: None = None,
        config_key: None = None,
        variation_key: None = None,
        tools: Sequence[EvalTool] | None = None,
        criteria: list[Criterion] | None = None,
        concurrency: int = 10,
        poll_interval_seconds: float | None = None,
        poll_timeout_seconds: float | None = None,
    ) -> EvalRunResult: ...

    @overload
    async def run(
        self,
        *,
        key: str,
        dataset: str | Sequence[InlineDatasetRow],
        ai_config: AIConfig,
        generation: GenerationOverrides | None = None,
        handler: EvalHandler | None = None,
        handlers: Sequence[EvalHandler] | None = None,
        config_key: None = None,
        variation_key: None = None,
        tools: Sequence[EvalTool] | None = None,
        criteria: list[Criterion] | None = None,
        concurrency: int = 10,
        poll_interval_seconds: float | None = None,
        poll_timeout_seconds: float | None = None,
    ) -> EvalRunResult: ...

    @overload
    async def run(
        self,
        *,
        key: str,
        dataset: str | Sequence[InlineDatasetRow],
        config_key: str,
        variation_key: str | None = None,
        generation: GenerationOverrides | None = None,
        handler: EvalHandler | None = None,
        handlers: Sequence[EvalHandler] | None = None,
        ai_config: None = None,
        tools: Sequence[EvalTool] | None = None,
        criteria: list[Criterion] | None = None,
        concurrency: int = 10,
        poll_interval_seconds: float | None = None,
        poll_timeout_seconds: float | None = None,
    ) -> EvalRunResult: ...

    @overload
    async def run(
        self,
        *,
        key: str,
        dataset: str | Sequence[InlineDatasetRow],
        variation_key: str | None = None,
        generation: None = None,
        handler: EvalHandler | None = None,
        handlers: Sequence[EvalHandler] | None = None,
        ai_config: None = None,
        config_key: None = None,
        tools: Sequence[EvalTool] | None = None,
        criteria: list[Criterion] | None = None,
        concurrency: int = 10,
        poll_interval_seconds: float | None = None,
        poll_timeout_seconds: float | None = None,
    ) -> EvalRunResult: ...

    async def run(
        self,
        *,
        key: str,
        dataset: str | Sequence[InlineDatasetRow],
        handler: EvalHandler | None = None,
        handlers: Sequence[EvalHandler] | None = None,
        generation: GenerationConfig | GenerationOverrides | None = None,
        ai_config: AIConfig | None = None,
        config_key: str | None = None,
        variation_key: str | None = None,
        tools: Sequence[EvalTool] | None = None,
        criteria: list[Criterion] | None = None,
        concurrency: int = 10,
        poll_interval_seconds: float | None = None,
        poll_timeout_seconds: float | None = None,
    ) -> EvalRunResult:
        """
        Create and run an evaluation in the caller's process.

        Each dataset row is generated by a handler; every entry in
        ``criteria`` (LaunchDarkly :class:`Judge` references and local
        deterministic :class:`Scorer` functions) is then run against each
        generated row, and one evaluation event is emitted per
        ``(row, criterion)`` result.

        Pass one handler as ``handler`` or a list as ``handlers``, not both.
        Each handler must declare ``provides_for``: build it with
        ``create_handler()`` or a provider package's ``create_*_handler()``.
        The generation config and each judge config select their handler by
        provider and mode, so one list can hold an OpenAI handler for
        generation and an Anthropic handler for a judge. The mode must match
        exactly. A messages handler needs a ``messages`` prompt and an agent
        handler needs an ``instructions`` prompt. Judges get no tools.

        ``tools`` is a list of :class:`EvalTool`. Construct one to define a tool
        in code. Call ``evals.tools.get(key, implementation=...)`` to use a
        tool from the LaunchDarkly tool library, which reads the tool and pins
        its version at that point. One list may hold both kinds. ``run`` reads
        no tool from the API, and it checks the list before any network I/O.
        Handlers receive a ``{key: executable}`` map either way.

        ``dataset`` is either the key of a dataset stored in LaunchDarkly or
        a sequence of inline rows. Inline rows are mappings in the
        dataset-rows wire shape
        (``input``, ``expectedOutput``, ``variables``, ``metadata``, optional
        ``rowIdx``); each row's index is its position in the list. They are
        uploaded to the run before any generation starts, and templates in
        them render exactly as a stored dataset's do.

        The returned pass/fail result is derived from LaunchDarkly's run summary.
        When a criterion sets ``pass_rate_threshold``, ``run`` also waits up to
        ``VERDICT_POLL_TIMEOUT_SECONDS`` for LaunchDarkly's verdict on the run,
        returns it as ``result.verdict``, and ``result.passed`` follows it.
        A CI script can exit with ``0 if result.passed else 1`` after awaiting
        this method. Large datasets may need a longer ``poll_timeout_seconds``
        and a wider ``poll_interval_seconds``; both default to
        ``SUMMARY_POLL_TIMEOUT_SECONDS`` / ``SUMMARY_POLL_INTERVAL_SECONDS``.

        ``generation`` must set ``provider``, ``model`` and ``mode``
        (``"completion"`` or ``"agent"``). Pass ``ai_config`` instead to start
        from an existing AI Config variation, or ``config_key`` to name only
        the AI Config: the variation is ``variation_key`` when given, else the
        variation the offline evaluation ``key`` is linked to in
        LaunchDarkly. Passing none of ``generation``, ``ai_config`` and
        ``config_key`` infers the config from that link. Every run that
        evaluates an AI Config stamps ``configKey`` and ``variationKey`` onto
        the evaluation record. The AI Config supplies the mode.
        The variation's model, provider, parameters, prompt and output format
        become the defaults, and ``generation`` can override them field by
        field (``parameters`` merge key by key), except ``mode``. When
        ``tools`` is omitted the variation's tools are used, so each needs an
        implementation; pass ``tools`` to replace the set. When ``criteria`` is
        omitted the variation's attached judges run; pass ``criteria`` (even
        ``[]``) to replace them.
        """
        if poll_interval_seconds is None:
            poll_interval_seconds = SUMMARY_POLL_INTERVAL_SECONDS
        if poll_timeout_seconds is None:
            poll_timeout_seconds = SUMMARY_POLL_TIMEOUT_SECONDS
        self._validate_run_args(
            key=key,
            concurrency=concurrency,
            poll_interval_seconds=poll_interval_seconds,
            poll_timeout_seconds=poll_timeout_seconds,
        )
        pool = self._validate_handlers(handler, handlers)
        inline_rows = self._validate_dataset_source(dataset)
        self._validate_config_source(
            generation=generation,
            ai_config=ai_config,
            config_key=config_key,
            variation_key=variation_key,
        )
        run_tools = list(tools or [])
        validate_tools(run_tools, self._project_key)
        run_tool_handlers = tool_handlers(run_tools)
        pinned_tool_versions: dict[str, int] = {}
        config_label = ""
        config_link: tuple[str, str] | None = None
        inline_source = (
            ai_config is None and config_key is None and generation is not None
        )
        if not inline_source and ai_config is None:
            # config_key, or inference: the evaluation record supplies the
            # link, and it is read before the AI Config reads.
            record = await asyncio.to_thread(
                self._runner._fetch_offline_evaluation, self._project_key, key
            )
            ai_config = self._resolve_config_link(
                key, config_key, variation_key, record
            )
        if ai_config is not None:
            config_link = (ai_config.key, ai_config.variation)
        if ai_config is None:
            run_generation = self._validate_generation(
                cast(dict[str, Any], dict(generation or {}))
            )
            generation_handler = self._select_generation_handler(
                pool, run_generation, "generation"
            )
        else:
            config_label = f"{ai_config.key!r}/{ai_config.variation!r}"
            (
                run_generation,
                generation_handler,
                ai_config_variation,
            ) = await self._read_ai_config(
                ai_config, cast(GenerationOverrides | None, generation), pool
            )
            if tools is None and ai_config_variation.tool_versions:
                raise EvaluationsError(
                    f"AI Config variation {config_label} uses tools "
                    "with no implementation: "
                    + ", ".join(
                        repr(name) for name in ai_config_variation.tool_versions
                    )
                    + ". Pass tools= with an EvalTool for each."
                )
            # A caller who passes tools= replaces the variation's list, so an
            # empty list runs the variation with no tools.
            supplied = {tool.key for tool in run_tools}
            for name in ai_config_variation.tool_versions:
                if name not in supplied:
                    logger.warning(
                        "AI Config variation %s attaches tool %r, which this run "
                        "does not use.",
                        config_label,
                        name,
                    )
            pinned_tool_versions = ai_config_variation.tool_versions
            if criteria is None:
                criteria = [
                    Judge(key=judge_key) for judge_key in ai_config_variation.judge_keys
                ]
        run_criteria = list(criteria or [])
        self._validate_criteria(run_criteria)
        ld_judges = [
            criterion for criterion in run_criteria if isinstance(criterion, Judge)
        ]
        client = await self._resolve_client()

        # The management API client is synchronous; running it in a worker thread
        # keeps the caller's event loop free.
        # Judge verification is first: a typo must not create records.
        # A variation pins a tool version. Compare it with the version the run
        # uses, which tools.get() already read.
        tools_by_key = {tool.key: tool for tool in run_tools}
        for tool_key, pinned_version in pinned_tool_versions.items():
            tool = tools_by_key.get(tool_key)
            if tool is None or tool.version is None or tool.version == pinned_version:
                continue
            logger.warning(
                "AI Config variation %s pins tool %r at version %d; "
                "the run uses version %d.",
                config_label,
                tool_key,
                pinned_version,
                tool.version,
            )
        resolved_judges = await self._runner._resolve_judges(
            self._project_key, ld_judges, pool
        )
        if isinstance(dataset, str):
            dataset_ref = await asyncio.to_thread(
                self._runner._fetch_dataset, self._project_key, dataset
            )
            dataset_rows = await asyncio.to_thread(
                self._runner._get_dataset_rows, self._project_key, dataset
            )
        else:
            dataset_ref = DatasetRef(id=None, key=None)
            dataset_rows = [_render_inline_row(row) for row in inline_rows]
        evaluation = await asyncio.to_thread(
            self._runner._create_evaluation,
            self._project_key,
            key,
            run_generation,
            run_tools,
            run_criteria,
            config_link,
        )
        evaluation_run = await asyncio.to_thread(
            self._runner._create_evaluation_run,
            self._project_key,
            evaluation.id,
            dataset_ref.id,
        )
        if not isinstance(dataset, str):
            # Must finish before any event is tracked: the run starts with a
            # placeholder row count of 1, so a result counted before the rows
            # land would mark the run complete.
            try:
                await asyncio.to_thread(
                    self._runner._upload_dataset_rows,
                    self._project_key,
                    evaluation.id,
                    evaluation_run.id,
                    inline_rows,
                )
            except Exception:
                # The API cannot mark a run failed; cancelling is the only
                # terminal state a client can set, and it keeps the run from
                # sitting PENDING with a partial dataset.
                await self._cancel_run_after_failed_upload(
                    self._project_key, evaluation.id, evaluation_run.id
                )
                raise
        config = self._runner._build_handler_config(run_generation, run_tools)
        row_spans: dict[int, Any] = {}
        try:
            results = await self._runner._run_rows(
                dataset_rows,
                generation_handler,
                config,
                run_tool_handlers,
                concurrency,
                evaluation_run_id=evaluation_run.id,
                row_spans=row_spans,
            )
            self._runner._emit_generation_events(
                client,
                project_key=self._project_key,
                evaluation=evaluation,
                evaluation_run=evaluation_run,
                dataset=dataset_ref,
                results=results,
            )
            if run_criteria:
                criterion_results = await self._runner._run_criteria_for_results(
                    results,
                    run_criteria,
                    resolved_judges,
                    concurrency,
                    evaluation_run_id=evaluation_run.id,
                    row_spans=row_spans,
                )
                self._runner._emit_evaluation_events(
                    client,
                    project_key=self._project_key,
                    evaluation=evaluation,
                    evaluation_run=evaluation_run,
                    dataset=dataset_ref,
                    results=criterion_results,
                )
        finally:
            # Generation results already queued on the SDK event buffer must
            # reach LaunchDarkly even when the criteria phase fails. Spans
            # follow on the provider init_client already registered. A span
            # that fails to end must not skip the event flush.
            try:
                for row_span in row_spans.values():
                    row_span.end()
            finally:
                try:
                    flush_result = client.flush()
                    if inspect.isawaitable(flush_result):
                        await flush_result
                finally:
                    _flush_tracer_provider()
        summary = await self._poll_summary_until_terminal(
            evaluation.id,
            evaluation_run.id,
            poll_interval_seconds,
            poll_timeout_seconds,
        )
        verdict = (
            await self._poll_verdict(
                evaluation.id, evaluation_run.id, poll_interval_seconds
            )
            if _expects_verdict(summary)
            else None
        )
        url = (
            f"{self._ui_base_uri}/projects/{segment(self._project_key)}/ai/evaluations/"
            f"{segment(evaluation.id)}/runs/{segment(evaluation_run.id)}"
        )
        return EvalRunResult(
            # A verdict is LaunchDarkly's ruling against the pass rate
            # thresholds the caller set, so it decides. Without one, failed_rows
            # counts rows whose criteria were scored and did not meet their
            # threshold, so a gate that ignores it exits 0 on a run where every
            # row failed its judge.
            passed=(
                verdict == "pass"
                if verdict is not None
                else (
                    summary.error_rows == 0
                    and summary.failed_rows == 0
                    and summary.pending_rows == 0
                )
            ),
            url=url,
            run_id=evaluation_run.id,
            summary=summary,
            verdict=verdict,
        )

    async def _poll_verdict(
        self,
        evaluation_id: str,
        run_id: str,
        poll_interval_seconds: float,
    ) -> EvalVerdict | None:
        """Wait briefly for LaunchDarkly to record the run's verdict.

        Only called when the summary reports a pass rate threshold, so a
        verdict is expected. It is recorded just after the run completes, so
        the first read can still miss it. Recording is best-effort on the
        server, so a verdict that never arrives, one this release does not
        recognise, or a read that fails, gives ``None`` and a warning rather
        than an error: the rows are already accounted for, and ``passed``
        falls back to the row counts.
        """
        deadline = time.monotonic() + VERDICT_POLL_TIMEOUT_SECONDS
        while True:
            try:
                run = await asyncio.to_thread(
                    self._runner._get_evaluation_run,
                    self._project_key,
                    evaluation_id,
                    run_id,
                )
            except EvaluationsError as error:
                logger.warning(
                    "Could not read the verdict for evaluation run %s: %s. "
                    "The result is judged on row counts instead.",
                    run_id,
                    error,
                )
                return None
            if run.verdict is not None:
                return run.verdict
            if run.unrecognized_verdict is not None:
                # LaunchDarkly has ruled, with a verdict this release does not
                # know. It is written once, so waiting longer cannot help.
                logger.warning(
                    "Evaluation run %s has verdict %r, which this SDK does not "
                    "recognise. The result is judged on row counts instead.",
                    run_id,
                    run.unrecognized_verdict,
                )
                return None
            if run.state in _UNJUDGED_RUN_STATES:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning(
                    "Evaluation run %s has a pass rate threshold but no verdict "
                    "was recorded within %g seconds (state %s). The result is "
                    "judged on row counts instead.",
                    run_id,
                    VERDICT_POLL_TIMEOUT_SECONDS,
                    run.state,
                )
                return None
            await asyncio.sleep(min(poll_interval_seconds, remaining))

    async def _poll_summary_until_terminal(
        self,
        evaluation_id: str,
        run_id: str,
        poll_interval_seconds: float,
        poll_timeout_seconds: float,
    ) -> RunSummary:
        deadline = time.monotonic() + poll_timeout_seconds
        last_summary = None
        while True:
            last_summary = await asyncio.to_thread(
                self._runner._get_summary, self._project_key, evaluation_id, run_id
            )
            if _is_terminal_summary(last_summary):
                return last_summary
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                accounted_rows = (
                    last_summary.passed_rows
                    + last_summary.failed_rows
                    + last_summary.error_rows
                )
                raise EvaluationsError(
                    "Timed out after "
                    f"{poll_timeout_seconds:g} seconds waiting for evaluation "
                    f"run {run_id} summary rows to be fully accounted "
                    f"(total_rows={last_summary.total_rows}, "
                    f"accounted_rows={accounted_rows}, "
                    f"pending_rows={last_summary.pending_rows})"
                )
            await asyncio.sleep(min(poll_interval_seconds, remaining))

    async def _resolve_client(self) -> Any:
        """
        Return the SDK client used for generation events.

        ``init_client`` is idempotent, so an application that already holds a
        client keeps it and the evaluations SDK key is not applied.
        """
        existing = _initialized_client()
        if existing is not None:
            if self._sdk_key:
                logger.warning(
                    "A LaunchDarkly client is already initialized; evaluation "
                    "events are sent with it and the evaluations SDK key is "
                    "ignored. Both must point at the project under evaluation."
                )
            return existing
        if not self._sdk_key:
            raise EvaluationsError(
                "No LaunchDarkly SDK key provided and no initialized "
                "LaunchDarkly client is available to deliver generation events."
            )
        return await init_client({"sdkKey": self._sdk_key})

    @staticmethod
    def _validate_criteria(criteria: list[Criterion]) -> None:
        """Reject duplicate criterion identities before any records are created.

        A judge key and a scorer name that collide would share a criterionType,
        and with it the deterministic event identity of their results. Case-
        insensitive, matching the API's own dedup: the worker's retry gate
        lowercases criterion types, so two criteria differing only by case
        would still collide there even though they look distinct here.
        """
        seen: set[str] = set()
        duplicates: list[str] = []
        for criterion in criteria:
            criterion_type = criterion.criterion_type
            normalized = criterion_type.lower()
            if normalized in seen and criterion_type not in duplicates:
                duplicates.append(criterion_type)
            seen.add(normalized)
        if duplicates:
            raise EvaluationsError(
                "Duplicate evaluation criteria: "
                + ", ".join(repr(name) for name in duplicates)
                + ". Judge keys and scorer names must be unique within a run "
                "(case-insensitive)."
            )

    @staticmethod
    def _validate_handlers(
        handler: EvalHandler | None,
        handlers: Sequence[EvalHandler] | None,
    ) -> list[EvalHandler]:
        """Return the handler pool, or raise when the arguments are invalid.

        Exactly one of ``handler`` and ``handlers`` is required. Every handler
        must be callable and declare ``provides_for``, and no two handlers may
        declare the same provider and mode.
        """
        if handler is not None and handlers is not None:
            raise EvaluationsError("Pass handler or handlers, not both")
        if handler is None and handlers is None:
            raise EvaluationsError(
                "Pass handler (one handler) or handlers (a list of handlers)"
            )
        named: list[tuple[str, EvalHandler]]
        if handler is not None:
            named = [("handler", handler)]
        else:
            if not isinstance(handlers, list | tuple):
                raise EvaluationsError("handlers must be a list of handlers")
            if not handlers:
                raise EvaluationsError("handlers must not be empty")
            named = [
                (f"handlers[{index}]", item) for index, item in enumerate(handlers)
            ]
        seen: dict[Any, str] = {}
        for name, candidate in named:
            if not callable(candidate):
                raise EvaluationsError(f"{name} must be callable")
            provides_for = _provides_for(candidate)
            if provides_for is None:
                raise EvaluationsError(
                    f"{name} does not declare provides_for. Build it with "
                    "create_handler() or a provider package's create_*_handler() "
                    "so that it can be matched to a config's provider and mode."
                )
            # Two scoped wildcards of one mode are distinct when their provider lists differ.
            identity = registration_key(candidate)
            if identity in seen:
                raise EvaluationsError(
                    f"{seen[identity]} and {name} both provide for "
                    f"{provides_for!r}. Pass one handler for each provider and mode."
                )
            seen[identity] = name
        return [candidate for _, candidate in named]

    @staticmethod
    def _select_generation_handler(
        pool: list[EvalHandler],
        generation: GenerationConfig,
        label: str,
    ) -> EvalHandler:
        """Select the generation handler, or raise when none matches.

        Also raises when the prompt does not match the handler's mode.
        """
        mode = _handler_mode(generation["mode"])
        selected = select_eval_handler(pool, generation["provider"], mode)
        if selected is None:
            raise EvaluationsError(
                f"No handler can run {label}: it needs provider "
                f"{generation['provider']!r} in {generation['mode']!r} mode "
                f"({mode!r} handlers). The handlers provide for: "
                f"{describe_handlers(pool)}."
            )
        prompt_error = prompt_mode_error(generation, mode)
        if prompt_error is not None:
            raise EvaluationsError(
                f"The {label} {prompt_error}. Handler: {_provides_for(selected)!r}."
            )
        return selected

    async def _read_ai_config(
        self,
        ai_config: AIConfig,
        overrides: GenerationOverrides | None,
        pool: list[EvalHandler],
    ) -> tuple[GenerationConfig, EvalHandler, AIConfigVariation]:
        """Read an AI Config variation and select its generation handler.

        Each check runs as soon as the read that supplies its input returns:
        the mode after the AI Config read, the prompt after the variation
        read, and the provider after the model config read.
        """
        label = f"AI Config {ai_config.key!r} variation {ai_config.variation!r}"
        config_mode = await asyncio.to_thread(
            self._runner._fetch_ai_config_mode, self._project_key, ai_config.key
        )
        mode = normalize_mode(config_mode)
        if not any(
            (provides_for := _provides_for(candidate)) is not None
            and provides_for[1] == mode
            for candidate in pool
        ):
            raise EvaluationsError(
                f"AI Config {ai_config.key!r} is in {config_mode!r} mode, which "
                f"needs a handler in {mode!r} mode. The handlers provide for: "
                f"{describe_handlers(pool)}."
            )
        latest = await asyncio.to_thread(
            self._runner._fetch_config_variation,
            self._project_key,
            ai_config.key,
            ai_config.variation,
        )
        prompt = _merge_generation(
            AIConfigVariation.from_api(latest, None, mode).generation, overrides
        )
        prompt_error = prompt_mode_error(prompt, mode)
        if prompt_error is not None:
            raise EvaluationsError(
                f"{label} is in {config_mode!r} mode: the {prompt_error}."
            )
        model_config = await asyncio.to_thread(
            self._runner._fetch_linked_model_config, self._project_key, latest
        )
        variation = AIConfigVariation.from_api(latest, model_config, mode)
        merged = _merge_generation(variation.generation, overrides)
        merged["mode"] = "agent" if mode == "agent" else "completion"
        generation = self._validate_generation(merged)
        handler = self._select_generation_handler(pool, generation, label)
        return generation, handler, variation

    @staticmethod
    def _validate_run_args(
        *,
        key: str,
        concurrency: int,
        poll_interval_seconds: float,
        poll_timeout_seconds: float,
    ) -> None:
        for name, value in (("key", key),):
            if not value.strip():
                raise EvaluationsError(f"{name} must not be blank")
        if concurrency < 1:
            raise EvaluationsError("concurrency must be at least 1")
        for name, seconds in (
            ("poll_interval_seconds", poll_interval_seconds),
            ("poll_timeout_seconds", poll_timeout_seconds),
        ):
            # NaN comparisons are always false, so a NaN would poll forever.
            if math.isnan(seconds):
                raise EvaluationsError(f"{name} must be a number")
            if seconds < 0:
                raise EvaluationsError(f"{name} must not be negative")

    async def _cancel_run_after_failed_upload(
        self, project_key: str, evaluation_id: str, run_id: str
    ) -> None:
        try:
            await asyncio.to_thread(
                self._runner._cancel_evaluation_run,
                project_key,
                evaluation_id,
                run_id,
            )
        except Exception:
            logger.warning(
                "Failed to cancel evaluation run %s after its inline dataset "
                "upload failed",
                run_id,
                exc_info=True,
            )

    @staticmethod
    def _validate_dataset_source(
        dataset: str | Sequence[InlineDatasetRow],
    ) -> list[DatasetRow]:
        """Validate the dataset source, returning any inline rows raw.

        A ``str`` is itself a ``Sequence``, so it is always read as a dataset
        key, never as one row per character. The list is
        empty for a hosted dataset; an inline one is never empty.
        """
        if not isinstance(dataset, Sequence):
            raise EvaluationsError(
                "dataset must be a LaunchDarkly dataset key or a sequence of "
                "inline rows"
            )
        if isinstance(dataset, str):
            if not dataset.strip():
                raise EvaluationsError("dataset must not be blank")
            return []
        return _normalize_inline_rows(dataset)

    @staticmethod
    def _validate_config_source(
        *,
        generation: GenerationConfig | GenerationOverrides | None,
        ai_config: AIConfig | None,
        config_key: str | None,
        variation_key: str | None,
    ) -> None:
        """Validate the generation source before any request is made.

        Passing none of ``generation``, ``ai_config`` and ``config_key`` is
        valid: the config is inferred from the offline evaluation record.
        """
        if ai_config is not None and config_key is not None:
            raise EvaluationsError("Pass only one of ai_config and config_key")
        for name, value in (
            ("config_key", config_key),
            ("variation_key", variation_key),
        ):
            if value is not None and not value.strip():
                raise EvaluationsError(f"{name} must not be blank")
        if variation_key is not None and ai_config is not None:
            raise EvaluationsError(
                "variation_key cannot be set with ai_config: ai_config already "
                "pins a variation"
            )
        if (
            variation_key is not None
            and ai_config is None
            and config_key is None
            and generation is not None
        ):
            raise EvaluationsError(
                "variation_key requires config_key, or an offline evaluation "
                "linked to an AI Config; it cannot be set with generation"
            )
        if ai_config is None:
            if (
                config_key is not None
                and generation is not None
                and "mode" in generation
            ):
                raise EvaluationsError(
                    "generation.mode cannot be set with config_key: the AI "
                    "Config supplies the mode"
                )
            return
        if generation is not None and "mode" in generation:
            raise EvaluationsError(
                "generation.mode cannot be set with ai_config: the AI Config "
                "supplies the mode"
            )
        for name, value in (
            ("ai_config.key", ai_config.key),
            ("ai_config.variation", ai_config.variation),
        ):
            if not value.strip():
                raise EvaluationsError(f"{name} must not be blank")

    @staticmethod
    def _resolve_config_link(
        key: str,
        config_key: str | None,
        variation_key: str | None,
        record: Mapping[str, Any] | None,
    ) -> AIConfig:
        """Resolve the AI Config a ``config_key`` or inferred run evaluates.

        The caller's values win. The evaluation record fills in a missing
        config and, when it is linked to the same config, a missing variation
        — variation keys are scoped to a config. A value that differs from the
        link is used with a warning, since the run re-links the evaluation.
        """
        linked_config = record.get("configKey") if record else None
        if not isinstance(linked_config, str) or not linked_config:
            linked_config = None
        linked_variation = record.get("variationKey") if record else None
        if not isinstance(linked_variation, str) or not linked_variation:
            linked_variation = None
        resolved_config = config_key if config_key is not None else linked_config
        if resolved_config is None:
            raise EvaluationsError(
                "No generation source: pass generation, ai_config, or "
                f"config_key, or link offline evaluation {key!r} to an AI "
                "Config in LaunchDarkly"
            )
        if (
            config_key is not None
            and linked_config is not None
            and linked_config != config_key
        ):
            logger.warning(
                "Offline evaluation %r is linked to AI Config %r; evaluating "
                "%r instead and re-linking the evaluation.",
                key,
                linked_config,
                config_key,
            )
        same_config = linked_config is None or linked_config == resolved_config
        linked_variation_for_config = linked_variation if same_config else None
        resolved_variation = (
            variation_key if variation_key is not None else linked_variation_for_config
        )
        if resolved_variation is None:
            raise EvaluationsError(
                f"AI Config {resolved_config!r} needs a variation: pass "
                f"variation_key, or link offline evaluation {key!r} to a "
                "variation of this config in LaunchDarkly"
            )
        if (
            variation_key is not None
            and linked_variation_for_config is not None
            and linked_variation_for_config != variation_key
        ):
            logger.warning(
                "Offline evaluation %r is linked to variation %r; evaluating "
                "variation %r instead and re-linking the evaluation.",
                key,
                linked_variation_for_config,
                variation_key,
            )
        return AIConfig(key=resolved_config, variation=resolved_variation)

    @staticmethod
    def _validate_generation(generation: Mapping[str, Any]) -> GenerationConfig:
        """Check the final generation settings, after any fetched variation is merged."""
        provider = generation.get("provider")
        model = generation.get("model")
        if not isinstance(provider, str) or not provider.strip():
            raise EvaluationsError("generation.provider is required")
        if not isinstance(model, str) or not model.strip():
            raise EvaluationsError("generation.model is required")
        mode = generation.get("mode")
        if mode is None:
            raise EvaluationsError(
                "generation.mode is required. Set it to 'completion' or 'agent'."
            )
        if mode not in GENERATION_MODES:
            raise EvaluationsError(
                f"generation.mode must be 'completion' or 'agent', got {mode!r}"
            )
        if "instructions" in generation and "messages" in generation:
            raise EvaluationsError(
                "generation.instructions and generation.messages are mutually exclusive"
            )
        return cast(GenerationConfig, dict(generation))


def init_evaluations(
    project_key: str | None = None,
    api_key: str | None = None,
    sdk_key: str | None = None,
    api_base_uri: str | None = None,
    ui_base_uri: str | None = None,
    transport: Transport = urllib_transport,
) -> EvaluationsModule:
    """Resolve credentials and construct the evaluations module.

    ``project_key`` names the project that holds the evaluations, the tools,
    and the datasets this module uses.
    """
    from ..sdk_usage import report_usage

    report_usage("client.initEvaluations")
    resolved_project_key = (project_key or "").strip() or _env("LD_PROJECT_KEY")
    if not resolved_project_key:
        raise EvaluationsError(
            "No LaunchDarkly project key provided. Set the LD_PROJECT_KEY "
            "environment variable or pass project_key to init_evaluations()."
        )

    token = api_key or _env("LD_API_TOKEN")
    if not token:
        raise EvaluationsError(
            "No LaunchDarkly API key provided. Set the LD_API_TOKEN "
            "environment variable or pass api_key to init_evaluations()."
        )

    resolved_sdk_key = sdk_key or _env("LD_SDK_KEY")
    if not resolved_sdk_key:
        byoc_client = _initialized_client()
        if byoc_client is None or not _can_emit_events(byoc_client):
            raise EvaluationsError(
                "No LaunchDarkly SDK key provided and no initialized "
                "LaunchDarkly client to emit events with. Generation results "
                "reach LaunchDarkly through the SDK event transport, so a run "
                "cannot complete without one: set the LD_SDK_KEY environment "
                "variable, pass sdk_key to init_evaluations(), or initialize a "
                "client first with init_client(client=...)."
            )

    api_client = LDApiClient(
        api_key=token,
        base_uri=_resolve_host(api_base_uri, "LD_API_BASE_URI", DEFAULT_BASE_URI),
        transport=transport,
    )
    return EvaluationsModule(
        api_client=api_client,
        project_key=resolved_project_key,
        sdk_key=resolved_sdk_key,
        ui_base_uri=_resolve_host(ui_base_uri, "LD_UI_BASE_URI", DEFAULT_UI_BASE_URI),
    )
