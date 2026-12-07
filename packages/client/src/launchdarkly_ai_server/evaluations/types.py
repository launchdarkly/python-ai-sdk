from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Required, TypedDict


@dataclass
class Usage:
    """Token counts for one generation, using the ingest wire field names."""

    input_tokens: int
    output_tokens: int

    def to_wire(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> Usage:
        return cls(
            input_tokens=int(data.get("input_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
        )


GenerationMode = Literal["completion", "agent"]
"""The mode of a generation config. It selects the handler that runs the config."""


class GenerationConfig(TypedDict, total=False):
    """Generation settings stored on the evaluation and passed to its handler.

    ``provider``, ``model`` and ``mode`` are required.

    ``mode`` must be the mode of a handler that you pass to ``run()``:

    - ``"completion"``: the prompt is a list of ``messages``, and the handler
      sends one request to a chat or messages API. Use it with a messages
      handler.
    - ``"agent"``: the prompt is one ``instructions`` string, and an agent
      framework runs the model, for example OpenAI Agents, Claude Agents, or
      LangChain agents. Use it with an agent handler.

    If you are not sure, use the mode of the AI Config in LaunchDarkly.
    """

    provider: Required[str]
    model: Required[str]
    mode: Required[GenerationMode]
    parameters: dict[str, Any]
    instructions: str
    messages: list[dict[str, Any]]
    prompt_snippets: dict[str, str]
    output_format: dict[str, Any]


class GenerationOverrides(TypedDict, total=False):
    """Generation settings that replace the values of an AI Config variation.

    Pass these with ``ai_config``. Each field is optional. There is no
    ``mode``, because the AI Config supplies it.
    """

    provider: str
    model: str
    parameters: dict[str, Any]
    instructions: str
    messages: list[dict[str, Any]]
    prompt_snippets: dict[str, str]
    output_format: dict[str, Any]


@dataclass
class DatasetRef:
    """Identifiers returned when resolving a dataset by key.

    Both are ``None`` for an inline dataset, whose rows are uploaded to the run
    rather than stored as a dataset. Its events must carry no dataset id: the
    server drops any that name one as a mismatch.
    """

    id: str | None
    key: str | None


@dataclass
class DatasetRow:
    """A rendered dataset row ready for handler invocation and ingest."""

    row_index: int
    input: str | None = None
    expected_output: str | None = None
    variables: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] | None = None


InlineDatasetRow = Mapping[str, Any]
"""One caller-supplied row of an inline dataset.

A mapping uses the dataset-rows wire shape: ``input``, ``expectedOutput``,
``variables``, ``metadata`` and an optional ``rowIdx``. A row's index is its
position in the list; a ``rowIdx`` that disagrees with that position is
rejected.
"""


@dataclass
class ResolvedTool:
    """The schema and pinned version returned by the LaunchDarkly tool API."""

    key: str
    version: int
    description: str = ""
    schema: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AIConfig:
    """Identifies an existing AI Config variation to seed an evaluation run.

    ``key`` is the AI Config key and ``variation`` is the variation key. The two
    are only meaningful together, since a variation key is scoped to its config.
    ``run()`` reads the variation's latest version from the management API.
    This is a reference, not the config itself; see ``AiConfigRep`` for the
    evaluated payload.
    """

    key: str
    variation: str


@dataclass
class AIConfigVariation:
    """An AI Config variation read from the management API as run() defaults.

    ``generation`` holds only the fields the variation defines, so a caller's
    explicit arguments can be layered over it. ``tool_versions`` maps each
    attached tool key to the version the variation pins; ``judge_keys`` lists
    the judges attached to the variation.
    """

    generation: GenerationOverrides
    tool_versions: dict[str, int] = field(default_factory=dict)
    judge_keys: list[str] = field(default_factory=list)

    @classmethod
    def from_api(
        cls,
        data: Mapping[str, Any],
        model_config: Mapping[str, Any] | None = None,
        mode: Literal["agent", "messages"] = "messages",
    ) -> AIConfigVariation:
        """Build from one variation version and the model config it links.

        ``model_config`` is the linked model-config response, or ``None`` when
        the variation links none. Fetching it is the caller's job, so this stays
        a pure translation of API shapes. Provider and base parameters come from
        the model config; the variation's own parameters are layered over them,
        as the served flag payload layers them.

        ``mode`` is the AI Config's handler mode. It selects the prompt field:
        ``instructions`` in agent mode and ``messages`` in messages mode. When
        that field is empty, the other field is kept, so the prompt check can
        reject it.
        """
        model = data.get("model")
        model = model if isinstance(model, Mapping) else {}
        model_name = model.get("modelName")
        variation_parameters = model.get("parameters")
        parameters: dict[str, Any] = dict(
            variation_parameters if isinstance(variation_parameters, Mapping) else {}
        )
        provider: Any = None
        if model_config is not None:
            provider = model_config.get("provider")
            base_parameters = model_config.get("params")
            if isinstance(base_parameters, Mapping):
                parameters = {**base_parameters, **parameters}
            # A linked variation's modelName is the model-config key
            # ("OpenAI.gpt-4o"), not a model ID the provider accepts; the
            # model config's id is, so it wins whenever one is linked.
            config_model_id = model_config.get("id")
            if isinstance(config_model_id, str) and config_model_id:
                model_name = config_model_id

        generation = GenerationOverrides()
        if isinstance(provider, str) and provider:
            generation["provider"] = provider
        if isinstance(model_name, str) and model_name:
            generation["model"] = model_name
        if parameters:
            generation["parameters"] = parameters
        instructions = data.get("instructions")
        messages = data.get("messages")
        has_instructions = isinstance(instructions, str) and bool(instructions)
        has_messages = isinstance(messages, list) and bool(messages)
        use_instructions = has_instructions and (mode == "agent" or not has_messages)
        if use_instructions and isinstance(instructions, str):
            generation["instructions"] = instructions
        elif has_messages and isinstance(messages, list):
            generation["messages"] = [
                dict(message) for message in messages if isinstance(message, Mapping)
            ]
        output_format = data.get("outputFormat")
        if isinstance(output_format, Mapping):
            generation["output_format"] = dict(output_format)

        tools = data.get("tools")
        tool_versions = {
            tool["key"]: tool["version"]
            for tool in (tools if isinstance(tools, list) else [])
            if isinstance(tool, Mapping)
            and isinstance(tool.get("key"), str)
            and isinstance(tool.get("version"), int)
        }
        judge_configuration = data.get("judgeConfiguration")
        judges = (
            judge_configuration.get("judges")
            if isinstance(judge_configuration, Mapping)
            else None
        )
        judge_keys = [
            judge["judgeConfigKey"]
            for judge in (judges if isinstance(judges, list) else [])
            if isinstance(judge, Mapping)
            and isinstance(judge.get("judgeConfigKey"), str)
        ]
        return cls(
            generation=generation,
            tool_versions=tool_versions,
            judge_keys=judge_keys,
        )


@dataclass
class ResolvedJudge:
    """A LaunchDarkly AI Judge config variation resolved for an evaluation run.

    ``provider`` and ``mode`` come from the judge's own variation, not the
    evaluation's generation config: a judge is an independent AI Config and may
    be served by a different provider in a different mode. They are kept here
    because they are what selects the handler that can actually run this config.
    """

    key: str
    config: dict[str, Any]
    variation_key: str = ""
    version: int | None = None
    provider: str | None = None
    mode: Literal["agent", "messages"] = "messages"


@dataclass
class EvaluationRef:
    """Identifiers returned after creating or reconciling an evaluation.

    ``version`` is always set by ``_parse_evaluation_ref`` after a create or
    PATCH response; a missing or non-integer response ``version`` raises
    before an ``EvaluationRef`` is built. The field stays optional on the
    type so constructing a ref in tests without a version remains valid.
    """

    id: str
    key: str
    version: int | None = None


@dataclass
class EvaluationRunRef:
    """Identifiers and state returned by the evaluation-run API."""

    id: str
    evaluation_id: str
    state: str
    status_reason: str | None = None
    verdict: EvalVerdict | None = None
    unrecognized_verdict: str | None = None


#: LaunchDarkly's ruling on a criterion or a run against its pass rate
#: threshold. The SDK only reads it; it never computes one.
type EvalVerdict = Literal["pass", "fail"]


def parse_verdict(value: Any) -> EvalVerdict | None:
    """Return a known verdict, or ``None`` for an absent or unrecognised one.

    LaunchDarkly may add verdicts later. One this release does not know is
    treated as no verdict rather than guessed at as a pass or a fail.
    """
    if value == "pass":
        return "pass"
    if value == "fail":
        return "fail"
    return None


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _count(value: Any) -> int:
    """A row count, or 0 for a value that does not read as a finite number.

    Criterion counts are informational and arrive after every row is
    accounted for, so a malformed one should not fail the run. Numeric
    strings and booleans are read as numbers.
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return 0
    if not isinstance(value, int | float) or not math.isfinite(value):
        return 0
    return int(value)


@dataclass
class CriterionSummary:
    """One criterion's row counts and its pass-rate outcome for a run.

    ``pass_rate`` and ``pass_rate_verdict`` are set once the run is complete
    and the criterion has a ``pass_rate_threshold``. Errored rows count
    against the pass rate.
    """

    criterion_type: str
    pass_rate_threshold: float | None = None
    passed_rows: int = 0
    failed_rows: int = 0
    error_rows: int = 0
    pass_rate: float | None = None
    pass_rate_verdict: EvalVerdict | None = None

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> CriterionSummary:
        return cls(
            criterion_type=str(data.get("criterionType", "")),
            pass_rate_threshold=_optional_float(data.get("criterionPassRateThreshold")),
            passed_rows=_count(data.get("passed")),
            failed_rows=_count(data.get("failed")),
            error_rows=_count(data.get("error")),
            pass_rate=_optional_float(data.get("passRate")),
            pass_rate_verdict=parse_verdict(data.get("passRateVerdict")),
        )


@dataclass
class RunSummary:
    """Row counts for an evaluation run.

    The summary endpoint does not return run state, so terminal completion
    is derived from row accounting instead.

    ``criteria`` holds each criterion's own counts and pass-rate outcome. It
    is empty when LaunchDarkly does not report them for this project yet.
    """

    total_rows: int = 0
    passed_rows: int = 0
    failed_rows: int = 0
    error_rows: int = 0
    pending_rows: int = 0
    criteria: list[CriterionSummary] = field(default_factory=list)

    @classmethod
    def from_wire(cls, data: Mapping[str, Any] | None) -> RunSummary:
        data = data or {}
        counts_value = data.get("statusCounts")
        counts = counts_value if isinstance(counts_value, Mapping) else data
        criteria_value = data.get("criterionSummaries")
        criteria = (
            [
                CriterionSummary.from_wire(item)
                for item in criteria_value
                if isinstance(item, Mapping)
            ]
            if isinstance(criteria_value, list)
            else []
        )
        return cls(
            total_rows=int(counts.get("total", counts.get("total_rows", 0)) or 0),
            passed_rows=int(counts.get("passed", counts.get("passed_rows", 0)) or 0),
            failed_rows=int(counts.get("failed", counts.get("failed_rows", 0)) or 0),
            error_rows=int(counts.get("error", counts.get("error_rows", 0)) or 0),
            pending_rows=int(counts.get("pending", counts.get("pending_rows", 0)) or 0),
            criteria=criteria,
        )


@dataclass
class EvalRunResult:
    """The result of an evaluation run.

    ``verdict`` is LaunchDarkly's ruling on the whole run: ``"fail"`` when any
    criterion missed its ``pass_rate_threshold``, ``"pass"`` otherwise.
    Criteria without a pass rate threshold do not take part in it. It is
    ``None`` when no criterion set a pass rate threshold, when LaunchDarkly
    does not report verdicts for this project yet, or when the verdict was not
    recorded in time.

    ``passed`` follows ``verdict`` when there is one. Without one, ``passed``
    is True only when no row failed, errored, or is still pending.

    ``generation_usage`` is the sum of the usage the generation handler
    reported for each row this call generated. Judge and scorer usage is not
    included. It is ``None`` when no row reported usage.

    ``provider_errors`` counts the rows whose handler still failed with a
    transient provider error (unavailable, throttled, connection or timeout)
    after its retries. They are among ``summary.error_rows``, and LaunchDarkly
    counts them against the verdict like any other error.
    """

    passed: bool
    url: str
    run_id: str
    summary: RunSummary
    verdict: EvalVerdict | None = None
    generation_usage: Usage | None = None
    provider_errors: int = 0
