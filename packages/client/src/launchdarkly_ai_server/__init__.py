"""LaunchDarkly AI SDK - core client for Python.

See https://launchdarkly.com/docs for usage.
"""

__version__ = "1.3.0"  # x-release-please-version

from .client import ConfigInstance, config
from .client import _config as _config
from .code_defined import ResolvedPrompt, ResolvedSource, resolve_prompt
from .content import (
    SpanMessage,
    SpanMessagePart,
    ToolDefinitionInput,
    lang_chain_content_text,
    lang_chain_finish_reasons,
    lang_chain_span_messages,
    set_input_content_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    set_tool_definition_attributes,
    text_message,
    to_semconv_finish_reason,
    tool_result_string,
)
from .conversation import (
    ConversationIdSpanProcessor,
    conversation_id,
    set_conversation_id_if_absent,
)
from .evaluations import (
    AIConfig,
    Criterion,
    CriterionSummary,
    DatasetRow,
    EvalRunResult,
    EvalTool,
    EvaluationsError,
    EvaluationsModule,
    EvalVerdict,
    GenerationConfig,
    GenerationMode,
    GenerationOverrides,
    Judge,
    RunSummary,
    Scorer,
    SweepCandidate,
    SweepCandidateResult,
    init_evaluations,
    make_run_key,
    run_sweep,
)
from .graph import GraphInstance, graph, resolve_graph
from .graph import _graph as _graph
from .history import (
    any_multimodal,
    compose_history,
    content_to_text,
    has_multimodal_content,
    image_block_to_url,
    is_content_blocks,
)
from .judges import build_judge_tasks, run_judge, run_judges
from .lifecycle import (
    configure,
    extract_variation,
    get_client,
    init_client,
    inspect_config,
    shutdown,
)
from .registry import (
    Registry,
    compose,
    global_registry,
    resolve_handlers,
    resolve_tools,
)
from .sdk_info import SDK_INFO_CONTEXT, SDK_INFO_EVENT, register_ai_sdk_package
from .sdk_usage import report_usage
from .shadows import run_shadow
from .skills import (
    InMemorySkillStore,
    all_skills,
    get_skill,
    get_skill_result,
    get_skills,
    set_skill_store,
    skill_refs,
)
from .skills import _skill_refs as _skill_refs
from .skills_core import SkillStore
from .skills_fdv2 import LaunchDarklySkillStore, StoreDiagnostics
from .skills_fs import (
    MANIFEST_FILENAME,
    MANIFEST_VERSION,
    SKILL_FILENAME,
    OnUnavailable,
    write_skills,
)
from .skills_fs import _write_skills as _write_skills
from .skills_source import config_skills
from .skills_watch import SkillWatcher, watch_skills
from .tracking import execute_and_stream, execute_and_track, wrap_tool_handlers
from .types import (
    NATIVE_TOOL_KEY,
    AiConfigRep,
    ExecuteStreamDoneEvent,
    ExecuteStreamEvent,
    GraphArgs,
    GraphDefinition,
    GraphEdge,
    GraphNode,
    GraphOptions,
    GraphStreamEvent,
    GraphTopology,
    HandlerResult,
    HandlerStreamEvent,
    InitClientOptions,
    InputTokenDetails,
    JudgeResult,
    JudgeRunResult,
    JudgeTask,
    LDClientInterface,
    LDContext,
    Message,
    NativeGraphRunner,
    NativeTool,
    ParseFailure,
    ParseResult,
    ParseSuccess,
    ProviderGraphResponse,
    ProviderHandler,
    ProviderResponse,
    ReconcileAction,
    ReconcileActionKind,
    ReconcileReport,
    SDKOptions,
    ShadowResult,
    ShadowTask,
    Skill,
    SkillOutcome,
    SkillOutcomeReason,
    SkillReference,
    SkillSource,
    StreamChunkEvent,
    StreamDoneEvent,
    StreamEvent,
    TrackData,
    UsageDict,
    VariationMeta,
)
from .types_validation import parse_ai_config
from .utils import (
    RunUsage,
    SpanUsage,
    add_cached_tokens_to_input,
    create_handler,
    create_run_usage,
    end_span_once,
    end_unfinished_spans,
    is_function_tool,
    lang_chain_span_usage,
    make_track_data,
    model_stamps_from_meta,
    normalize_mode,
    number_or_zero,
    omit_model_stamps,
    parse_json_with_possible_fences,
    parse_template,
    parse_usage,
    set_ld_span_attributes,
    set_model_identity_attributes,
    set_usage_span_attributes,
    to_ld_context,
    to_usage_dict,
)
from .utils import _create_handler as _create_handler

# Internal: shared by the handler packages, not public API.
from .utils import _report_spent_usage as _report_spent_usage
from .utils import _set_error_attributes as _set_error_attributes
from .utils import validate_max_retries as validate_max_retries

# Deprecated: the 0.5.0 name. Removed in the next major release.
FDv2SkillStore = LaunchDarklySkillStore

__all__ = [  # noqa: RUF022
    # types
    "NATIVE_TOOL_KEY",
    "AiConfigRep",
    "ExecuteStreamDoneEvent",
    "ExecuteStreamEvent",
    "GraphArgs",
    "GraphDefinition",
    "GraphEdge",
    "GraphNode",
    "GraphOptions",
    "GraphStreamEvent",
    "GraphTopology",
    "HandlerResult",
    "HandlerStreamEvent",
    "InitClientOptions",
    "SDKOptions",
    "JudgeResult",
    "JudgeRunResult",
    "JudgeTask",
    "LDClientInterface",
    "LDContext",
    "Message",
    "NativeTool",
    "ParseFailure",
    "ParseResult",
    "ParseSuccess",
    "NativeGraphRunner",
    "ProviderGraphResponse",
    "ProviderHandler",
    "ProviderResponse",
    "StreamChunkEvent",
    "StreamDoneEvent",
    "StreamEvent",
    "TrackData",
    "InputTokenDetails",
    "RunUsage",
    "SpanMessage",
    "SpanMessagePart",
    "SpanUsage",
    "ToolDefinitionInput",
    "UsageDict",
    "add_cached_tokens_to_input",
    "create_run_usage",
    "end_span_once",
    "end_unfinished_spans",
    "is_function_tool",
    "lang_chain_content_text",
    "lang_chain_finish_reasons",
    "lang_chain_span_messages",
    "lang_chain_span_usage",
    "number_or_zero",
    "set_input_content_attributes",
    "set_model_identity_attributes",
    "set_output_content_attributes",
    "set_tool_call_content_attributes",
    "set_tool_definition_attributes",
    "set_usage_span_attributes",
    "to_usage_dict",
    "text_message",
    "to_semconv_finish_reason",
    "tool_result_string",
    "VariationMeta",
    # utils
    "create_handler",
    "make_track_data",
    "model_stamps_from_meta",
    "omit_model_stamps",
    "normalize_mode",
    "parse_json_with_possible_fences",
    "parse_template",
    "parse_usage",
    "set_ld_span_attributes",
    "to_ld_context",
    # history
    "compose_history",
    "content_to_text",
    "image_block_to_url",
    "is_content_blocks",
    "has_multimodal_content",
    "any_multimodal",
    # validation
    "parse_ai_config",
    # registry
    "Registry",
    "compose",
    "resolve_handlers",
    "resolve_tools",
    "global_registry",
    # tracking
    "wrap_tool_handlers",
    "execute_and_track",
    "execute_and_stream",
    # lifecycle
    "configure",
    "init_client",
    "get_client",
    "shutdown",
    "extract_variation",
    "inspect_config",
    "SDK_INFO_CONTEXT",
    "SDK_INFO_EVENT",
    "register_ai_sdk_package",
    "report_usage",
    # judges
    "build_judge_tasks",
    "run_judge",
    "run_judges",
    # shadow requests
    "run_shadow",
    "ShadowTask",
    "ShadowResult",
    # client
    "config",
    "ConfigInstance",
    # code-defined prompts and agents
    "resolve_prompt",
    "ResolvedPrompt",
    "ResolvedSource",
    # conversation
    "ConversationIdSpanProcessor",
    "conversation_id",
    "set_conversation_id_if_absent",
    # graph
    "graph",
    "resolve_graph",
    "GraphInstance",
    # Agent Skills: configuration
    "set_skill_store",
    "SkillStore",
    "InMemorySkillStore",
    # Agent Skills: LaunchDarkly delivery store and on-change re-reconcile
    "LaunchDarklySkillStore",
    "FDv2SkillStore",
    "StoreDiagnostics",
    "watch_skills",
    "SkillWatcher",
    # Agent Skills: a requested set read on every reconcile, following AI Config changes
    "SkillSource",
    "config_skills",
    # Agent Skills: accessors
    "skill_refs",
    "get_skill",
    "get_skill_result",
    "get_skills",
    "all_skills",
    "write_skills",
    # Agent Skills: value types
    "Skill",
    "SkillReference",
    "SkillOutcome",
    "ReconcileAction",
    "ReconcileReport",
    # Agent Skills: literal types for typed consumers
    "ReconcileActionKind",
    "OnUnavailable",
    "SkillOutcomeReason",
    # Agent Skills: on-disk filenames and manifest version
    "SKILL_FILENAME",
    "MANIFEST_FILENAME",
    "MANIFEST_VERSION",
    # Evaluations from Code: entry point
    "init_evaluations",
    "EvaluationsModule",
    # Evaluations from Code: run() arguments
    "AIConfig",
    "GenerationConfig",
    "GenerationMode",
    "GenerationOverrides",
    "DatasetRow",
    "EvalTool",
    # Evaluations from Code: criteria
    "Criterion",
    "Judge",
    "Scorer",
    # Evaluations from Code: results and errors
    "EvalRunResult",
    "EvalVerdict",
    "RunSummary",
    "CriterionSummary",
    "EvaluationsError",
    # Evaluations from Code: model-selector sweep
    "make_run_key",
    "run_sweep",
    "SweepCandidate",
    "SweepCandidateResult",
]

register_ai_sdk_package("launchdarkly-ai-server", __version__)
