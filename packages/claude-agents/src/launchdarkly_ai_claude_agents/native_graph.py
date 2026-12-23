"""
to_claude_agents — converts a GraphDefinition into nested claude-agent-sdk
query() calls, mirroring the TypeScript toClaudeAgents implementation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypedDict

from claude_agent_sdk import SettingSource

from launchdarkly_ai_server import (
    NATIVE_TOOL_KEY,
    GraphDefinition,
    GraphNode,
    LDContext,
    NativeGraphRunner,
    NativeTool,
    _set_error_attributes,
    add_cached_tokens_to_input,
    get_client,
    make_track_data,
    report_usage,
    set_ld_span_attributes,
    to_ld_context,
)
from launchdarkly_ai_server.utils import make_graph_track_data

from ._version import PACKAGE_NAME, __version__

try:
    from opentelemetry import trace
    from opentelemetry.trace import StatusCode as SpanStatusCode

    _HAS_OTEL = True
except ImportError:
    _HAS_OTEL = False

from launchdarkly_ai_claude_agents.handler import (
    _build_hooks,
    _build_prompt,
    _build_tool_mcp,
    _host_query_options,
    _model_id,
    _options_parameters,
    _partition_tools,
    _raise_if_run_failed,
    build_query_prompt,
)

TOOL_MCP_NAME = "tool-mcp"
SUBAGENT_MCP_NAME = "subagents"
MCP_TOOL_PREFIX = f"mcp__{TOOL_MCP_NAME}__"
SUBAGENT_TOOL_PREFIX = f"mcp__{SUBAGENT_MCP_NAME}__"

logger = logging.getLogger(__name__)


def _sanitize_name(key: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "_", key, flags=re.IGNORECASE)


def _wrap_native_tools(
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    ld_context: Any,
    track_data: dict[str, Any],
) -> dict[str, Any]:
    wrapped: dict[str, Any] = {}
    for name, fn in tool_handlers.items():
        if isinstance(fn, NativeTool):

            def _stub(_name: str = name) -> None:
                if ld_context:
                    get_client().track(
                        "$ld:ai:tool_call",
                        ld_context,
                        {**track_data, "toolKey": _name},
                        1,
                    )

            setattr(_stub, NATIVE_TOOL_KEY, fn)
            wrapped[name] = _stub
        else:
            wrapped[name] = fn
    return wrapped


async def _reverse_traverse(
    def_obj: GraphDefinition,
    fn: Any,
) -> None:
    """Post-order (leaves first) traversal of the graph definition."""
    edges_from = def_obj.edges_from
    visited: set[str] = set()

    async def _visit(node_key: str) -> None:
        if node_key in visited:
            return
        visited.add(node_key)
        for edge in edges_from(node_key):
            await _visit(edge.target_key)
        node = def_obj.get_node(node_key)
        if node:
            await fn(node)

    root = def_obj.root
    if root:
        await _visit(root.key)


async def _run_query(
    node: GraphNode,
    input_text: str,
    variables: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    ld_context: Any,
    graph_key: str,
    node_run_id: str,
    child_subagent_tools: list[Any],
    history: list[dict[str, Any]] | None = None,
    host_options: dict[str, Any] | None = None,
    spent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Runs one node's ``query()``. *spent*, when given, receives the node's usage as it
    accrues: the sum of each completed model response's usage, replaced by the run total
    once its ``ResultMessage`` arrives. A node that fails or is cancelled after a completed
    turn still reports the tokens that turn spent."""
    import importlib

    sdk = importlib.import_module("claude_agent_sdk")
    ClaudeAgentOptions = sdk.ClaudeAgentOptions
    ResultMessage = sdk.ResultMessage
    AssistantMessage = getattr(sdk, "AssistantMessage", None)
    query_fn = sdk.query
    create_server = sdk.create_sdk_mcp_server

    track_data = make_track_data(node, graph_key, node_run_id)
    wrapped = _wrap_native_tools(tool_handlers, ld_context, track_data)

    prompt, system_prompt = _build_prompt(node.config, input_text, variables)
    query_prompt = build_query_prompt(
        node.config, input_text, variables, history, prompt
    )
    native_tool_map, user_config_tools, native_tool_names = _partition_tools(
        node.config.get("tools"), wrapped
    )

    tool_mcp = (
        await _build_tool_mcp(user_config_tools, wrapped) if user_config_tools else None
    )
    child_mcp = (
        create_server(
            name=SUBAGENT_MCP_NAME, version="1.0.0", tools=child_subagent_tools
        )
        if child_subagent_tools
        else None
    )

    mcp_allowed = [MCP_TOOL_PREFIX + n for n in user_config_tools]
    # Subagent tools (SUBAGENT_TOOL_PREFIX + child name) are intentionally NOT
    # pre-approved in allowed_tools below; Claude decides whether to call them
    # and the SDK handles permission in non-interactive mode.

    mcp_servers: dict[str, Any] = {}
    if tool_mcp:
        mcp_servers[TOOL_MCP_NAME] = tool_mcp
    if child_mcp:
        mcp_servers[SUBAGENT_MCP_NAME] = child_mcp

    hooks = _build_hooks(native_tool_map)

    params = _options_parameters(node.config)
    model_id = _model_id(node.config)

    options = ClaudeAgentOptions(
        **params,
        **({"model": model_id} if model_id is not None else {}),
        # Explicitly set the available built-in tools (empty list disables all).
        # When no native tools are needed, disable built-in tools so Claude
        # cannot call WebSearch/Bash/etc. and get stuck waiting for permission
        # approval (mirrors TypeScript's `tools: nativeToolNames.length > 0 ? nativeToolNames : []`).
        tools=native_tool_names if native_tool_names else [],
        # Only auto-approve user-defined MCP tools and native tools; do NOT
        # auto-approve subagent tools (child_allowed). This matches TypeScript's
        # `allowedTools: allAllowedTools.length > 0 ? allAllowedTools : undefined`
        # behaviour where child subagent tools are not pre-approved — Claude decides
        # whether to call them and the SDK handles permission in non-interactive mode.
        allowed_tools=(mcp_allowed + native_tool_names)
        if (mcp_allowed or native_tool_names)
        else [],
        mcp_servers=mcp_servers,
        hooks=hooks or {},
        # `setting_sources` always, `[]` unless the application gave sources: the Agent SDK reads
        # `None` as "load every source", which would put the host's plugins, skills, hooks and
        # CLAUDE.md into every node's run. `cwd` only if given.
        **(host_options or _host_query_options(None, None)),
        **({"system_prompt": system_prompt} if system_prompt else {}),
    )

    output = ""
    raw_usage: dict[str, Any] = {}
    # Per-response usage, summed once per response: the blocks of one response share a
    # message_id and repeat the same usage bag.
    response_usage: dict[str, int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    seen_responses: set[str] = set()

    # Hold an explicit reference so we can call aclose() in the finally block.
    # Bare `return` inside `async for` abandons the generator — Python's asyncio
    # finalizer later tries to aclose() it and may raise RuntimeError if the
    # generator is suspended inside a real await in the SDK (AIC-2950).
    gen = query_fn(prompt=query_prompt, options=options)
    try:
        async for message in gen:
            if (
                spent is not None
                and isinstance(AssistantMessage, type)
                and isinstance(message, AssistantMessage)
                and getattr(message, "usage", None)
            ):
                response_id = getattr(message, "message_id", None)
                if response_id is None or response_id not in seen_responses:
                    if response_id is not None:
                        seen_responses.add(response_id)
                    usage = getattr(message, "usage", None) or {}
                    for key in response_usage:
                        response_usage[key] += int(usage.get(key, 0) or 0)
                    spent["usage"] = _node_usage(response_usage)
            if isinstance(message, ResultMessage):
                if spent is not None and message.usage:
                    spent["usage"] = _node_usage(message.usage)
                # Raising fails the graph at the root, and fails the tool call at a sub-agent,
                # instead of answering with an empty string or with the API's error text.
                _raise_if_run_failed(message)
                output = message.result or ""
                raw_usage = message.usage or {}
                break
    finally:
        await gen.aclose()

    return {"output": output, "usage": _node_usage(raw_usage)}


def _node_usage(raw_usage: Mapping[str, Any]) -> dict[str, int]:
    """A node's ``{input, output, total}``, the same on success and on failure."""
    # The CLI's input_tokens excludes the cache buckets; fold them in as every handler does.
    usage = add_cached_tokens_to_input(dict(raw_usage))
    return {
        "input": usage.input,
        "output": usage.output,
        "total": usage.input + usage.output,
    }


def _track_node_tokens(
    client: Any, ld_context: Any, td: dict[str, Any], usage: Mapping[str, int]
) -> None:
    if usage["total"] > 0:
        client.track("$ld:ai:tokens:total", ld_context, td, usage["total"])
    if usage["input"] > 0:
        client.track("$ld:ai:tokens:input", ld_context, td, usage["input"])
    if usage["output"] > 0:
        client.track("$ld:ai:tokens:output", ld_context, td, usage["output"])


class ClaudeNativeGraphOptions(TypedDict, total=False):
    """Options for :func:`to_claude_agents`."""

    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool]
    context: LDContext
    """LaunchDarkly context used for tracking events. Required for LD telemetry."""
    cwd: str | os.PathLike[str]
    setting_sources: list[SettingSource]


def to_claude_agents(
    def_promise: Awaitable[GraphDefinition],
    opts: ClaudeNativeGraphOptions | None = None,
) -> NativeGraphRunner:
    """
    Converts a resolved ``GraphDefinition`` into a nested query() multi-agent
    execution where each child node becomes a sub-agent tool.

    *opts* takes ``context``, ``tool_handlers``, and the host options ``cwd`` and
    ``setting_sources``, which behave as on ``create_claude_agents_handler`` and are sent to
    every node's ``query()``, root and sub-agents alike.

    Returns an object with a ``.invoke(input, variables)`` coroutine.
    """
    report_usage("claude-agents.toClaudeAgents", PACKAGE_NAME, __version__)
    _opts = opts or {}
    # Resolved once, so a caller mutating its list afterwards does not change later runs.
    host_options = _host_query_options(_opts.get("cwd"), _opts.get("setting_sources"))

    async def invoke(
        input_text: str = "",
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        import importlib

        sdk = importlib.import_module("claude_agent_sdk")
        tool_fn = sdk.tool

        vs = variables or {}
        def_obj: GraphDefinition = await def_promise

        if not def_obj.enabled:
            raise ValueError(f'Agent graph "{def_obj.key}" is disabled')
        root = def_obj.root
        if not root:
            raise ValueError(f'Graph "{def_obj.key}" has no root node')

        raw_ld_context = _opts.get("context")
        ld_context = (
            to_ld_context(get_client(), raw_ld_context)
            if raw_ld_context is not None
            else None
        )
        raw_handlers: Mapping[str, Any] = _opts.get("tool_handlers") or {}

        start_time = time.monotonic()
        run_id = str(uuid.uuid4())
        tracer_name = "@launchdarkly/ai-claude-agents"
        if _HAS_OTEL:
            span = trace.get_tracer(tracer_name).start_span("launchdarkly.graph")
        else:
            span = None
        path: list[str] = []
        total_usage = {"input": 0, "output": 0, "total": 0}
        subagent_tool_ctx: dict[str, Any] = {}

        def _track_node_failure(
            node: GraphNode,
            node_run_id: str,
            node_start: float,
            spent: dict[str, Any],
        ) -> None:
            """A node entry that ended by an exception or a cancellation: its duration and
            ``$ld:ai:generation:error`` under the entry's run id, then the tokens it had
            spent, if its result reported any."""
            if not ld_context:
                return
            td = make_track_data(node, def_obj.key, node_run_id)
            client = get_client()
            dur = int((time.monotonic() - node_start) * 1000)
            client.track("$ld:ai:duration:total", ld_context, td, dur)
            client.track("$ld:ai:generation:error", ld_context, td, 1)
            usage = spent.get("usage")
            if usage:
                _track_node_tokens(client, ld_context, td, usage)

        # One try covers setup and the run, so a setup error (a sub-agent tool
        # that fails to build) is recorded on the span and tracked as an
        # invocation failure, like a run error. The span ends exactly once, in
        # the finally.
        try:
            if span:
                set_ld_span_attributes(
                    span,
                    {
                        "__ld": make_graph_track_data(def_obj.key, run_id),
                        "ldContext": raw_ld_context,
                    },
                )

            async def _build_node(node: GraphNode) -> None:
                if node.key == root.key:
                    return

                node_key = _sanitize_name(node.key)
                child_tools = []
                for e in node.edges:
                    if e.target_key not in subagent_tool_ctx:
                        # The root is never a tool, so only an edge back to the root or into a cycle lands here.
                        logger.warning(
                            'Dropping cyclic edge "%s" -> "%s"', node.key, e.target_key
                        )
                        continue
                    child_tools.append(subagent_tool_ctx[e.target_key])

                async def _subagent_execute(
                    args: Any, _node: GraphNode = node
                ) -> dict[str, Any]:
                    sub_input = (
                        args.get("input", "") if isinstance(args, dict) else str(args)
                    )
                    if ld_context:
                        td = make_track_data(_node, def_obj.key, run_id)
                        get_client().track(
                            "$ld:ai:graph:handoff_success", ld_context, td, 1
                        )

                    if _node.key not in path:
                        index = len(path)
                        path.append(_node.key)
                        if ld_context:
                            node_td = make_track_data(_node, def_obj.key, run_id)
                            get_client().track(
                                "$ld:ai:graph:node",
                                ld_context,
                                {**node_td, "nodeKey": _node.key, "index": index},
                                1,
                            )
                    # Each entry into a node is its own model call, so it is
                    # tracked under its own run id; graph-level events keep the
                    # graph's.
                    node_run_id = str(uuid.uuid4())
                    node_start = time.monotonic()
                    node_spent: dict[str, Any] = {}
                    try:
                        result = await _run_query(
                            _node,
                            sub_input,
                            vs,
                            raw_handlers,
                            ld_context,
                            def_obj.key,
                            node_run_id,
                            child_tools,
                            host_options=host_options,
                            spent=node_spent,
                        )
                    except (Exception, asyncio.CancelledError):
                        _track_node_failure(_node, node_run_id, node_start, node_spent)
                        raise
                    total_usage["input"] += result["usage"]["input"]
                    total_usage["output"] += result["usage"]["output"]
                    total_usage["total"] += result["usage"]["total"]

                    if ld_context:
                        td = make_track_data(_node, def_obj.key, node_run_id)
                        dur = int((time.monotonic() - node_start) * 1000)
                        client = get_client()
                        client.track("$ld:ai:duration:total", ld_context, td, dur)
                        client.track("$ld:ai:generation:success", ld_context, td, 1)
                        _track_node_tokens(client, ld_context, td, result["usage"])

                    return {"content": [{"type": "text", "text": result["output"]}]}

                instructions_desc = (node.config.get("instructions") or node.key)[:120]
                subagent_mcp_tool = tool_fn(
                    node_key,
                    instructions_desc,
                    {"input": str},
                )(_subagent_execute)
                subagent_tool_ctx[node.key] = subagent_mcp_tool

            await _reverse_traverse(def_obj, _build_node)

            root_child_tools = [
                subagent_tool_ctx[e.target_key]
                for e in root.edges
                if e.target_key in subagent_tool_ctx
            ]

            if root.key not in path:
                root_index = len(path)
                path.append(root.key)
                if ld_context:
                    root_node_td = make_track_data(root, def_obj.key, run_id)
                    get_client().track(
                        "$ld:ai:graph:node",
                        ld_context,
                        {**root_node_td, "nodeKey": root.key, "index": root_index},
                        1,
                    )
            root_run_id = str(uuid.uuid4())
            root_start = time.monotonic()
            root_spent: dict[str, Any] = {}

            try:
                result = await _run_query(
                    root,
                    input_text,
                    vs,
                    raw_handlers,
                    ld_context,
                    def_obj.key,
                    root_run_id,
                    root_child_tools,
                    history,
                    host_options=host_options,
                    spent=root_spent,
                )
            except (Exception, asyncio.CancelledError):
                _track_node_failure(root, root_run_id, root_start, root_spent)
                raise

            final_output = result["output"]
            root_usage = result["usage"]
            total_usage["input"] += root_usage["input"]
            total_usage["output"] += root_usage["output"]
            total_usage["total"] += root_usage["total"]

            if ld_context:
                td = make_track_data(root, def_obj.key, root_run_id)
                client = get_client()
                dur = int((time.monotonic() - root_start) * 1000)
                client.track("$ld:ai:duration:total", ld_context, td, dur)
                client.track("$ld:ai:generation:success", ld_context, td, 1)
                _track_node_tokens(client, ld_context, td, root_usage)

            graph_dur = int((time.monotonic() - start_time) * 1000)

            if span:
                span.set_attribute("launchdarkly.graph.path", "->".join(path))
                span.set_attribute("gen_ai.usage.input_tokens", total_usage["input"])
                span.set_attribute("gen_ai.usage.output_tokens", total_usage["output"])
                span.set_attribute("gen_ai.usage.total_tokens", total_usage["total"])

            if ld_context:
                graph_td = make_graph_track_data(def_obj.key, run_id)
                client = get_client()
                client.track(
                    "$ld:ai:graph:duration:total", ld_context, graph_td, graph_dur
                )
                client.track(
                    "$ld:ai:graph:total_tokens",
                    ld_context,
                    graph_td,
                    total_usage["total"],
                )
                client.track("$ld:ai:graph:invocation_success", ld_context, graph_td, 1)

            if span:
                span.set_status(SpanStatusCode.OK)
            return {"response": final_output, "usage": total_usage}
        except (Exception, asyncio.CancelledError) as exc:
            # A cancelled run is a failed run: the same invocation_failure, and the span ends
            # ERROR with error.type cancelled and launchdarkly.run.cancelled. The
            # CancelledError still propagates.
            if span:
                if isinstance(exc, Exception):
                    span.record_exception(exc)
                _set_error_attributes(span, exc)
                span.set_status(SpanStatusCode.ERROR, str(exc) or "cancelled")
            if ld_context:
                # Duration then failure, as core graph() and the other runners send them.
                failed_td = make_graph_track_data(def_obj.key, run_id)
                client = get_client()
                client.track(
                    "$ld:ai:graph:duration:total",
                    ld_context,
                    failed_td,
                    int((time.monotonic() - start_time) * 1000),
                )
                client.track(
                    "$ld:ai:graph:invocation_failure", ld_context, failed_td, 1
                )
            raise
        finally:
            if span:
                span.end()

    # A class, not a SimpleNamespace, so mypy checks invoke against NativeGraphRunner.
    _invoke = invoke

    class _Runner:
        invoke = staticmethod(_invoke)

    return _Runner()
