"""
toLangGraph — converts a GraphDefinition into a compiled LangGraph StateGraph,
mirroring the TypeScript toLangGraph implementation.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated, Any, TypedDict

from langchain_core.tools import InjectedToolCallId
from pydantic import BaseModel

from launchdarkly_ai_server import (
    GraphDefinition,
    GraphNode,
    LDContext,
    NativeGraphRunner,
    NativeTool,
    _config_with_skill_tools,
    _set_error_attributes,
    compose_history,
    get_client,
    is_function_tool,
    make_track_data,
    parse_template,
    report_usage,
    set_ld_span_attributes,
    to_ld_context,
    tool_result_string,
)
from launchdarkly_ai_server.utils import make_graph_track_data

from ._version import PACKAGE_NAME, __version__
from .handler import _make_default_chat_model
from .messages import to_lang_chain_messages
from .tool_names import nova_tool_aliases, offered_tool_keys

try:
    from opentelemetry import trace
    from opentelemetry.trace import StatusCode as SpanStatusCode

    _HAS_OTEL = True
except ImportError:
    _HAS_OTEL = False

try:
    from langgraph.graph.message import add_messages as add_messages

    _HAS_LANGGRAPH = True
except ImportError:
    # langgraph is an optional peer dependency; the symbol is only needed when
    # to_lang_graph() is actually called, at which point the dynamic import
    # inside invoke() will raise ImportError with a clear message.
    add_messages = None  # type: ignore[assignment]
    _HAS_LANGGRAPH = False


_HANDOFF_IGNORED = "Ignored: only the first transfer in a turn routes."


class _HandoffArgs(BaseModel):
    """Hand-off tool schema: the model passes no arguments, and LangChain injects
    the call id (a dict schema would skip the injection)."""

    tool_call_id: Annotated[str, InjectedToolCallId]


def _content_text(content: Any) -> str:
    """The text parts of a message's content, joined with no separator."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text") or ""
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


# Message `type` values, chunks included (an AIMessageChunk's type is not "ai").
_AI_TYPES = frozenset({"ai", "AIMessageChunk"})
_TOOL_TYPES = frozenset({"tool", "ToolMessageChunk"})


def _to_neutral_history(
    messages: list[Any],
    ai_message: Any,
    human_message: Any,
    tool_keys_by_message_id: Mapping[str, Mapping[str, str]] | None = None,
) -> list[Any]:
    """Rewrite the history a node finds when it is entered as provider-neutral
    text, so a target on another provider never sees the previous node's tool
    or reasoning blocks. Human and system messages pass through."""
    out: list[Any] = []
    calls: list[dict[str, Any]] = []
    results: list[Any] = []
    keys: Mapping[str, str] = {}
    keys_by_message_id = tool_keys_by_message_id or {}

    def _flush() -> None:
        if not results:
            return
        order = {c.get("id"): i for i, c in enumerate(calls)}
        lines = []
        for r in sorted(results, key=lambda r: order.get(r.tool_call_id, len(calls))):
            i = order.get(r.tool_call_id)
            name = calls[i]["name"] if i is not None else getattr(r, "name", "") or ""
            lines.append(
                f"[Tool result] {keys.get(name, name)}: {_content_text(r.content)}"
            )
        out.append(human_message("\n".join(lines)))
        results.clear()

    for m in messages:
        if m.type in _TOOL_TYPES:
            results.append(m)
            continue
        _flush()
        if m.type not in _AI_TYPES:
            calls = []
            keys = {}
            out.append(m)
            continue
        calls = list(getattr(m, "tool_calls", None) or [])
        keys = keys_by_message_id.get(m.id or "", {})
        text = _content_text(m.content)
        lines = [text] if text else []
        lines += [
            "[Tool call] {} {}".format(
                keys.get(c["name"], c["name"]),
                json.dumps(
                    c.get("args") or {}, separators=(",", ":"), ensure_ascii=False
                ),
            )
            for c in calls
        ]
        if lines:
            out.append(ai_message("\n".join(lines)))
    _flush()
    return out


def _sanitize_name(key: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "_", key, flags=re.IGNORECASE)


def _build_system_prompt(node: GraphNode, variables: dict[str, Any]) -> str | None:
    config = node.config
    if config.get("instructions"):
        return parse_template(config["instructions"], variables)
    if config.get("messages"):
        sys_msgs = [m for m in config["messages"] if m.get("role") == "system"]
        if sys_msgs:
            return parse_template("\n".join(m["content"] for m in sys_msgs), variables)
    return None


def _build_node_tools(
    node: GraphNode,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    aliases: Mapping[str, str] | None = None,
) -> list[Any]:
    import importlib

    lc_tools = importlib.import_module("langchain_core.tools")
    tool_fn = lc_tools.tool

    config_tools = _config_with_skill_tools(node.key, node.config).get("tools")
    if not config_tools:
        return []

    result = []
    for name, tool_cfg in config_tools.items():
        # Only a config tool with a function handler is offered: a missing handler or a
        # NativeTool never reaches the model.
        if not is_function_tool(tool_handlers.get(name), name):
            continue
        schema = tool_cfg.get("parameters") or {}

        async def _handler(_name: str = name, **kwargs: Any) -> str:
            fn = tool_handlers.get(_name)
            if not fn or isinstance(fn, NativeTool):
                raise ValueError(f'No handler registered for tool "{_name}"')
            # Handlers may be sync or async. Same rule as handler._build_agent_tools
            # and tracking.wrap_tool_handlers — awaiting a plain return raises.
            result = fn(kwargs)
            if inspect.isawaitable(result):
                result = await result
            return tool_result_string(result)

        t = tool_fn(
            aliases.get(name, name) if aliases else name,
            _handler,
            description=tool_cfg.get("description", ""),
            args_schema=schema,
        )
        result.append(t)
    return result


def _track_node_tokens(
    client: Any, ld_context: Any, td: Any, usage: Mapping[str, int]
) -> None:
    if usage["total"] > 0:
        client.track("$ld:ai:tokens:total", ld_context, td, usage["total"])
    if usage["input"] > 0:
        client.track("$ld:ai:tokens:input", ld_context, td, usage["input"])
    if usage["output"] > 0:
        client.track("$ld:ai:tokens:output", ld_context, td, usage["output"])


def _extract_usage(msg: Any) -> dict[str, int]:
    meta = getattr(msg, "usage_metadata", None)
    if not meta:
        return {"input": 0, "output": 0, "total": 0}
    input_t = (
        meta.get("input_tokens", 0)
        if isinstance(meta, dict)
        else getattr(meta, "input_tokens", 0)
    )
    output_t = (
        meta.get("output_tokens", 0)
        if isinstance(meta, dict)
        else getattr(meta, "output_tokens", 0)
    )
    return {"input": input_t, "output": output_t, "total": input_t + output_t}


class LangChainNativeGraphOptions(TypedDict, total=False):
    """Options for :func:`to_lang_graph`."""

    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool]
    model_factory: Callable[[GraphNode], Any]
    """Builds the chat model for a node. Without one, each node gets the model
    ``create_langchain_agents_handler()`` builds for the node config's ``provider.name``,
    with ``ChatOpenAI`` for a provider it does not recognise."""
    context: LDContext
    """LaunchDarkly context used for tracking events. Required for LD telemetry."""


def to_lang_graph(
    def_promise: Awaitable[GraphDefinition],
    opts: LangChainNativeGraphOptions | None = None,
) -> NativeGraphRunner:
    """
    Converts a resolved ``GraphDefinition`` into a compiled LangGraph
    ``StateGraph`` and returns a caller that runs it via ``compiled.invoke``.

    Example::

        from launchdarkly_ai_server import resolve_graph
        from launchdarkly_ai_langchain_agents import to_lang_graph

        result = await to_lang_graph(
            resolve_graph("support-graph", context=ctx),
            {"context": ctx},
        ).invoke("I was double charged")
    """
    report_usage("langchain-agents.toLangGraph", PACKAGE_NAME, __version__)
    _opts = opts or {}

    async def invoke(
        input_text: str = "",
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        import importlib

        langgraph_mod = importlib.import_module("langgraph.graph")
        langgraph_prebuilt = importlib.import_module("langgraph.prebuilt")
        lc_msgs = importlib.import_module("langchain_core.messages")

        StateGraph = langgraph_mod.StateGraph
        START = langgraph_mod.START
        END = langgraph_mod.END
        ToolNode = langgraph_prebuilt.ToolNode
        tools_condition = langgraph_prebuilt.tools_condition

        HumanMessage = lc_msgs.HumanMessage
        SystemMessage = lc_msgs.SystemMessage
        ToolMessage = lc_msgs.ToolMessage
        AIMessage = lc_msgs.AIMessage

        vs = variables or {}
        def_obj: GraphDefinition = await def_promise

        if not def_obj.enabled:
            raise ValueError(f'Agent graph "{def_obj.key}" is disabled')
        root = def_obj.root
        if not root:
            raise ValueError(f'Graph "{def_obj.key}" has no root node')

        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] = (
            _opts.get("tool_handlers") or {}
        )
        model_factory = _opts.get("model_factory")
        raw_ld_context = _opts.get("context")
        ld_context = (
            to_ld_context(get_client(), raw_ld_context)
            if raw_ld_context is not None
            else None
        )

        start_time = time.monotonic()
        run_id = str(uuid.uuid4())
        tracer_name = "@launchdarkly/ai-langchain-agents"
        if _HAS_OTEL:
            span = trace.get_tracer(tracer_name).start_span("launchdarkly.graph")
        else:
            span = None

        # One try covers setup and the run, so a setup error (a graph that
        # fails to compile) is recorded on the span and tracked as an invocation
        # failure, like a run error. The span ends exactly once, in the finally.
        try:
            if span:
                set_ld_span_attributes(
                    span,
                    {
                        "__ld": make_graph_track_data(def_obj.key, run_id),
                        "ldContext": raw_ld_context,
                    },
                )
            path: list[str] = []
            tool_keys_by_message_id: dict[str, Mapping[str, str]] = {}
            total_usage = {"input": 0, "output": 0, "total": 0}
            edges_from = def_obj.edges_from

            def _track_node_failure(
                node: GraphNode,
                node_run_id: str | None,
                node_start: float,
                spent: Mapping[str, int] | None,
            ) -> None:
                """A node entry whose model call ended by an exception or a cancellation:
                its duration and ``$ld:ai:generation:error`` under the entry's run id,
                then the tokens it had spent, if its call had returned usage."""
                if not ld_context or node_run_id is None:
                    return
                td = make_track_data(node, def_obj.key, node_run_id)
                client = get_client()
                dur = int((time.monotonic() - node_start) * 1000)
                client.track("$ld:ai:duration:total", ld_context, td, dur)
                client.track("$ld:ai:generation:error", ld_context, td, 1)
                if spent:
                    _track_node_tokens(client, ld_context, td, spent)

            # WorkflowState must reference add_messages from module-level scope.
            # With `from __future__ import annotations`, LangGraph resolves annotations
            # via get_type_hints() in the *module* global namespace — a local variable
            # would cause NameError at StateGraph(WorkflowState) time.
            class WorkflowState(TypedDict):
                messages: Annotated[list[Any], add_messages]

            builder = StateGraph(WorkflowState)

            async def _traverse_node(node: GraphNode) -> None:
                node_key = _sanitize_name(node.key)
                outgoing = edges_from(node.key)
                is_terminal = node.is_terminal
                is_multi_child = len(outgoing) > 1

                # The caller's factory wins. Otherwise the node gets the model the
                # handler would build for the same config: the class follows
                # provider.name, with that class's forwarded parameters and the
                # install hint for a missing extra.
                if model_factory:
                    chat_model = model_factory(node)
                else:
                    chat_model = _make_default_chat_model(node.config)

                handoff_keys = {
                    f"transfer_to_{_sanitize_name(edge.target_key)}"
                    for edge in outgoing
                }
                handoff_aliases = nova_tool_aliases(node.config, names=handoff_keys)
                handoff_names = {handoff_aliases.get(key, key) for key in handoff_keys}
                aliases = nova_tool_aliases(
                    node.config,
                    handoff_names,
                    names=offered_tool_keys(node.config, tool_handlers),
                )
                tool_keys = {alias: key for key, alias in aliases.items()}
                tool_keys.update({alias: key for key, alias in handoff_aliases.items()})
                regular_tools = _build_node_tools(node, tool_handlers, aliases)

                # Handoff tools (return Command to route)
                lc_tools = importlib.import_module("langchain_core.tools")
                tool_fn = lc_tools.tool
                langgraph_types = importlib.import_module("langgraph.types")
                Command = langgraph_types.Command

                # The node's last model call sets "first" (its first hand-off call
                # id) and "call_ids"; the tools step sets "handed_off" when that
                # call routes. "start" is where the node's current visit began, and
                # "run_id" is that visit's own run id: each entry into a node is its
                # own model call, so its events are tracked under their own run.
                routing: dict[str, Any] = {
                    "first": None,
                    "handed_off": False,
                    "call_ids": set(),
                    "start": 0,
                    "run_id": None,
                }

                handoff_tools = []
                for edge in outgoing:
                    target_key = _sanitize_name(edge.target_key)
                    handoff_key = f"transfer_to_{target_key}"
                    handoff_name = handoff_aliases.get(handoff_key, handoff_key)

                    async def _handoff_exec(
                        tool_call_id: Annotated[str, InjectedToolCallId],
                        _target: str = target_key,
                        _target_raw: str = edge.target_key,
                        _node: GraphNode = node,
                        _handoff_name: str = handoff_name,
                    ) -> Any:
                        # Only the first hand-off in a model message routes, as in graph().
                        if tool_call_id != routing["first"]:
                            return _HANDOFF_IGNORED
                        routing["handed_off"] = True
                        if ld_context:
                            td = make_track_data(_node, def_obj.key, run_id)
                            get_client().track(
                                "$ld:ai:graph:handoff_success", ld_context, td, 1
                            )
                        # The ToolMessage answers the call, so the next model call
                        # never sees an unanswered tool call.
                        return Command(
                            goto=_target,
                            update={
                                "messages": [
                                    ToolMessage(
                                        content=f"Handed off to {_target_raw}.",
                                        tool_call_id=tool_call_id,
                                        name=_handoff_name,
                                    )
                                ]
                            },
                        )

                    ht = tool_fn(
                        handoff_name,
                        _handoff_exec,
                        description=f"Transfer control to the {edge.target_key} agent",
                        args_schema=_HandoffArgs,
                    )
                    handoff_tools.append(ht)

                all_tools = regular_tools + handoff_tools

                async def _node_fn(
                    state: WorkflowState, _node: GraphNode = node
                ) -> dict[str, Any]:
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
                    node_start = time.monotonic()

                    system_prompt = _build_system_prompt(_node, vs)
                    state_messages: list[Any] = state.get("messages", [])
                    last = state_messages[-1] if state_messages else None
                    # A tool result for this node's own last call continues its
                    # tool loop; anything else means the node was just entered.
                    if not (
                        last is not None
                        and last.type in _TOOL_TYPES
                        and last.tool_call_id in routing["call_ids"]
                    ):
                        routing["start"] = len(state_messages)
                        routing["run_id"] = str(uuid.uuid4())
                    conv_messages = [
                        *_to_neutral_history(
                            state_messages[: routing["start"]],
                            AIMessage,
                            HumanMessage,
                            tool_keys_by_message_id,
                        ),
                        *state_messages[routing["start"] :],
                    ]
                    full_messages = (
                        [SystemMessage(system_prompt), *conv_messages]
                        if system_prompt
                        else list(conv_messages)
                    )

                    # No parallel_tool_calls: Bedrock Converse rejects it. The
                    # hand-off tools keep only the first hand-off instead.
                    bound = (
                        chat_model.bind_tools(all_tools) if all_tools else chat_model
                    )

                    # Read as soon as the call returns, so a node that fails after the
                    # provider billed it still reports what it spent.
                    spent: dict[str, int] | None = None
                    try:
                        result_msg = await bound.ainvoke(full_messages)
                        usage = _extract_usage(result_msg)
                        spent = usage
                        tool_calls = getattr(result_msg, "tool_calls", None) or []
                        aliased_calls = [
                            call for call in tool_calls if call.get("name") in tool_keys
                        ]
                        if aliased_calls:
                            result_msg.id = result_msg.id or str(uuid.uuid4())
                            tool_keys_by_message_id[result_msg.id] = tool_keys
                            for call in aliased_calls:
                                if not call.get("id"):
                                    call["id"] = str(uuid.uuid4())
                        elif result_msg.id:
                            tool_keys_by_message_id.pop(result_msg.id, None)
                        routing["first"] = next(
                            (
                                tc.get("id")
                                for tc in tool_calls
                                if tc.get("name") in handoff_names
                            ),
                            None,
                        )
                        routing["handed_off"] = False
                        routing["call_ids"] = {tc.get("id") for tc in tool_calls}
                    except (Exception, asyncio.CancelledError):
                        _track_node_failure(_node, routing["run_id"], node_start, spent)
                        raise
                    total_usage["input"] += usage["input"]
                    total_usage["output"] += usage["output"]
                    total_usage["total"] += usage["total"]

                    if ld_context:
                        td = make_track_data(_node, def_obj.key, routing["run_id"])
                        dur = int((time.monotonic() - node_start) * 1000)
                        client = get_client()
                        client.track("$ld:ai:duration:total", ld_context, td, dur)
                        client.track("$ld:ai:generation:success", ld_context, td, 1)
                        _track_node_tokens(client, ld_context, td, usage)

                    return {"messages": [result_msg]}

                builder.add_node(node_key, _node_fn)

                if all_tools:
                    builder.add_node(f"{node_key}_tools", ToolNode(all_tools))

                # Edge wiring
                if node.key == root.key:
                    builder.add_edge(START, node_key)

                if is_terminal:
                    if all_tools:
                        builder.add_conditional_edges(
                            node_key,
                            tools_condition,
                            {"tools": f"{node_key}_tools", "__end__": END},
                        )
                        builder.add_edge(f"{node_key}_tools", node_key)
                    else:
                        builder.add_edge(node_key, END)
                else:
                    # A non-terminal node always has hand-off tools. Ending the turn
                    # without one ends the run (multi-child) or moves to the child.
                    builder.add_conditional_edges(
                        node_key,
                        tools_condition,
                        {
                            "tools": f"{node_key}_tools",
                            "__end__": END
                            if is_multi_child
                            else _sanitize_name(outgoing[0].target_key),
                        },
                    )
                    # No static edge back to the node: after a hand-off the Command
                    # routes to the target and the node must not run again.
                    builder.add_conditional_edges(
                        f"{node_key}_tools",
                        lambda _s, _r=routing, _k=node_key: (
                            END if _r["handed_off"] else _k
                        ),
                        [node_key, END],
                    )

            # Pre-order traversal (root first, to mirror TS traverse)
            pre_visited: set[str] = set()

            async def _pre_visit(node_key: str) -> None:
                if node_key in pre_visited:
                    return
                pre_visited.add(node_key)
                node = def_obj.get_node(node_key)
                if node:
                    await _traverse_node(node)
                for edge in edges_from(node_key):
                    await _pre_visit(edge.target_key)

            await _pre_visit(root.key)

            compiled = builder.compile()

            # History is a root-only concern: it seeds the initial message state the
            # entry node reads. Downstream nodes are reached through handoffs and see
            # the accumulated graph state, never the original `history` array.
            initial_messages = (
                to_lang_chain_messages(
                    compose_history(history=history, user_input=input_text)
                )
                if history
                else [HumanMessage(input_text)]
            )

            result = await compiled.ainvoke({"messages": initial_messages})

            duration = int((time.monotonic() - start_time) * 1000)

            # Extract final output from last AI message
            result_messages = (
                result.get("messages", []) if isinstance(result, dict) else []
            )
            last_msg = result_messages[-1] if result_messages else None

            def _content_str(msg: Any) -> str:
                return "" if msg is None else _content_text(msg.content)

            final_output = _content_str(last_msg)

            if span:
                span.set_attribute("launchdarkly.graph.path", "->".join(path))
                span.set_attribute("gen_ai.usage.input_tokens", total_usage["input"])
                span.set_attribute("gen_ai.usage.output_tokens", total_usage["output"])
                span.set_attribute("gen_ai.usage.total_tokens", total_usage["total"])

            if ld_context:
                graph_td = make_graph_track_data(def_obj.key, run_id)
                client = get_client()
                client.track(
                    "$ld:ai:graph:duration:total", ld_context, graph_td, duration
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
