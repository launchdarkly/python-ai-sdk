from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypedDict

import ai
from ai.types.tools import ToolSpec
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from launchdarkly_ai_server import (
    GraphDefinition,
    GraphNode,
    LDContext,
    NativeGraphRunner,
    NativeTool,
    _config_with_skill_tools,
    _set_error_attributes,
    get_client,
    make_track_data,
    report_usage,
    set_ld_span_attributes,
    to_ld_context,
)
from launchdarkly_ai_server.utils import make_graph_track_data

from ._version import PACKAGE_NAME, __version__
from .handler import (
    ModelSource,
    build_agent_tools,
    build_messages,
    build_request_params,
    output_of,
    resolve_model,
    usage_of,
)


def _handoff_tool(
    source: str,
    target: str,
    description: str | None,
    selected: dict[str, str | None],
) -> Any:
    async def transfer(**_kwargs: Any) -> str:
        selected[source] = target
        return target

    model_tool = ai.Tool(
        kind="function",
        name=f"transfer_to_{target}",
        spec=ToolSpec(
            description=description, params={"type": "object", "properties": {}}
        ),
    )
    agent_tool = ai.AgentTool(model_tool, transfer)
    try:
        object.__setattr__(agent_tool, "name", f"transfer_to_{target}")
        object.__setattr__(agent_tool, "execute", transfer)
    except (AttributeError, TypeError):
        pass
    return agent_tool


def _track(
    name: str,
    context: Any,
    node: GraphNode | None,
    definition: GraphDefinition,
    run_id: str,
    value: int | float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Tracks a node event, or a graph-level event when ``node`` is ``None``."""
    data = (
        make_track_data(node, definition.key, run_id)
        if node is not None
        else make_graph_track_data(definition.key, run_id)
    )
    if extra:
        data.update(extra)
    client = get_client()
    client.track(name, to_ld_context(client, context), data, value)


def _fail_open_entry(
    context: Any,
    node: GraphNode,
    definition: GraphDefinition,
    node_run_id: str,
    stream: Any,
) -> None:
    """Ends the node entry that was running when the run failed or was cancelled:
    ``$ld:ai:generation:error`` once under the entry's run id, then the tokens the
    messages it had completed already spent, when any reported usage."""
    _track("$ld:ai:generation:error", context, node, definition, node_run_id, 1)
    if stream is None:
        return
    try:
        usage = usage_of(stream)
    except Exception:
        return
    spent_in, spent_out = usage["input_tokens"], usage["output_tokens"]
    for key, value in (
        ("$ld:ai:tokens:total", spent_in + spent_out),
        ("$ld:ai:tokens:input", spent_in),
        ("$ld:ai:tokens:output", spent_out),
    ):
        if value > 0:
            _track(key, context, node, definition, node_run_id, value)


class VercelNativeGraphOptions(TypedDict, total=False):
    """Options for :func:`to_vercel_agents`."""

    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool]
    context: LDContext
    """LaunchDarkly context used for tracking events. Required for LD telemetry."""
    model: ModelSource
    """A model, or a factory building one from a node's config."""
    model_factory: ModelSource
    """Read when ``model`` is absent."""


def to_vercel_agents(
    definition_promise: Awaitable[GraphDefinition],
    opts: VercelNativeGraphOptions | None = None,
) -> NativeGraphRunner:
    report_usage("vercel-agents.toVercelAgents", PACKAGE_NAME, __version__)
    options = opts or {}

    async def invoke(
        input_text: str = "",
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        definition: GraphDefinition = await definition_promise
        if not definition.enabled:
            raise ValueError(f'Agent graph "{definition.key}" is disabled')
        if definition.root is None:
            raise ValueError(f'Graph "{definition.key}" has no root node')

        vs = variables or {}
        tool_handlers = options.get("tool_handlers") or {}
        model_source: ModelSource | None = options.get(
            "model", options.get("model_factory")
        )
        selected: dict[str, str | None] = {}
        agents: dict[str, Any] = {}
        models: dict[str, Any] = {}
        reachable: list[GraphNode] = []
        visited: set[str] = set()

        async def build(node: GraphNode) -> None:
            if node.key in visited:
                return
            visited.add(node.key)
            reachable.append(node)
            selected[node.key] = None
            model = await resolve_model(model_source, node.config, ai)
            models[node.key] = model
            tools = build_agent_tools(
                _config_with_skill_tools(node.key, node.config).get("tools"),
                tool_handlers,
                ai,
            )
            for edge in definition.edges_from(node.key):
                tools.append(
                    _handoff_tool(
                        node.key,
                        edge.target_key,
                        (edge.handoff or {}).get("description"),
                        selected,
                    )
                )
            agents[node.key] = ai.Agent(tools=tools)
            for edge in definition.edges_from(node.key):
                child = definition.get_node(edge.target_key)
                if child is not None:
                    await build(child)

        span = trace.get_tracer("@launchdarkly/ai-vercel-agents").start_span(
            "launchdarkly.graph"
        )
        span.set_attribute("launchdarkly.graph.key", definition.key)
        context = options.get("context")
        run_id = str(uuid.uuid4())
        start = time.monotonic()
        path: list[str] = []
        input_tokens = 0
        output_tokens = 0
        current = definition.root
        current_input = input_text
        final_text = ""
        # The node entry running now, its run id, and its agent stream, so a run that
        # fails or is cancelled mid-node can end that entry with what it had spent.
        open_node: GraphNode | None = None
        open_run_id = ""
        open_stream: Any = None
        try:
            set_ld_span_attributes(
                span,
                {
                    "__ld": make_graph_track_data(definition.key, run_id),
                    "ldContext": context,
                },
            )
            await build(definition.root)
            while current is not None and current.key not in path:
                index = len(path)
                path.append(current.key)
                if context is not None:
                    _track(
                        "$ld:ai:graph:node",
                        context,
                        current,
                        definition,
                        run_id,
                        1,
                        {"nodeKey": current.key, "index": index},
                    )
                # Each entry into a node is its own model call, so it is tracked
                # under its own run id; graph-level events keep the graph's.
                node_run_id = str(uuid.uuid4())
                open_node, open_run_id, open_stream = current, node_run_id, None
                selected[current.key] = None
                node_history = history if current.key == definition.root.key else None
                messages = build_messages(
                    current.config,
                    current_input,
                    vs,
                    node_history,
                    runtime=ai,
                )
                async with agents[current.key].run(
                    model=models[current.key],
                    messages=messages,
                    params=build_request_params(
                        current.config, ai, model=models[current.key]
                    ),
                ) as stream:
                    open_stream = stream
                    async for _ in stream:
                        pass
                usage = usage_of(stream)
                input_tokens += usage["input_tokens"]
                output_tokens += usage["output_tokens"]
                final_text = output_of(stream)
                if context is not None:
                    _track(
                        "$ld:ai:generation:success",
                        context,
                        current,
                        definition,
                        node_run_id,
                        1,
                    )
                open_node = None
                target = selected[current.key]
                if target is None:
                    break
                if context is not None:
                    _track(
                        "$ld:ai:graph:handoff_success",
                        context,
                        current,
                        definition,
                        run_id,
                        1,
                    )
                next_node = definition.get_node(target)
                if next_node is None:
                    break
                current = next_node
                current_input = final_text

            total = input_tokens + output_tokens
            span.set_attribute("launchdarkly.graph.path", "->".join(path))
            span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
            span.set_attribute("gen_ai.usage.total_tokens", total)
            span.set_status(StatusCode.OK)
            if context is not None:
                _track(
                    "$ld:ai:graph:invocation_success",
                    context,
                    None,
                    definition,
                    run_id,
                    1,
                )
                _track(
                    "$ld:ai:graph:duration:total",
                    context,
                    None,
                    definition,
                    run_id,
                    (time.monotonic() - start) * 1000,
                )
                _track(
                    "$ld:ai:graph:total_tokens",
                    context,
                    None,
                    definition,
                    run_id,
                    total,
                )
            return {
                "response": final_text,
                "usage": {
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total,
                },
            }
        except (Exception, asyncio.CancelledError) as exc:
            # A cancelled run is a failed run, the same as for config(). The
            # CancelledError still propagates.
            if isinstance(exc, Exception):
                span.record_exception(exc)
            _set_error_attributes(span, exc)
            span.set_status(StatusCode.ERROR, str(exc) or type(exc).__name__)
            if context is not None:
                if open_node is not None:
                    _fail_open_entry(
                        context, open_node, definition, open_run_id, open_stream
                    )
                _track(
                    "$ld:ai:graph:duration:total",
                    context,
                    None,
                    definition,
                    run_id,
                    (time.monotonic() - start) * 1000,
                )
                _track(
                    "$ld:ai:graph:invocation_failure",
                    context,
                    None,
                    definition,
                    run_id,
                    1,
                )
            raise
        finally:
            span.end()

    # A class, not a SimpleNamespace, so mypy checks invoke against NativeGraphRunner.
    _invoke = invoke

    class _Runner:
        invoke = staticmethod(_invoke)

    return _Runner()
