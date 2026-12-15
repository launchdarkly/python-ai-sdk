"""
toOpenAIAgents — converts a GraphDefinition into an OpenAI Agents SDK agent
tree and runs it via Runner.run, mirroring the TypeScript toOpenAIAgents.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypedDict

from launchdarkly_ai_server import (
    GraphDefinition,
    GraphNode,
    LDContext,
    NativeGraphRunner,
    NativeTool,
    RunUsage,
    SpanUsage,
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
from launchdarkly_ai_server.utils import make_graph_track_data, model_parameters

from ._version import PACKAGE_NAME, __version__
from .handler import (
    _model_settings_parameters,
    _parse_message_content,
    _to_openai_agent_items,
)

try:
    from opentelemetry import trace
    from opentelemetry.trace import StatusCode as SpanStatusCode

    _HAS_OTEL = True
except ImportError:
    _HAS_OTEL = False

logger = logging.getLogger(__name__)


def _fail_open_entries(
    client: Any,
    ld_context: Any,
    graph: GraphDefinition,
    node_run_ids: Mapping[str, str],
    entry_usage: Mapping[str, RunUsage],
) -> None:
    """Ends every node entry still open when the run failed or was cancelled.

    Each one tracks ``$ld:ai:generation:error`` once under that entry's own run id,
    then the tokens its model calls had already spent, when any reported usage. An
    entry that already ended is not here, so it keeps its success."""
    for node_key, node_run_id in node_run_ids.items():
        node = graph.get_node(node_key)
        if node is None:
            continue
        td = make_track_data(node, graph.key, node_run_id)
        client.track("$ld:ai:generation:error", ld_context, td, 1)
        usage = entry_usage.get(node_key)
        if usage is None or not usage.reported:
            continue
        spent = usage.total
        if spent.input + spent.output > 0:
            client.track(
                "$ld:ai:tokens:total", ld_context, td, spent.input + spent.output
            )
        if spent.input > 0:
            client.track("$ld:ai:tokens:input", ld_context, td, spent.input)
        if spent.output > 0:
            client.track("$ld:ai:tokens:output", ld_context, td, spent.output)


def _sanitize_name(key: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "_", key, flags=re.IGNORECASE)[:64]


def _build_instructions(node: GraphNode, variables: dict[str, Any]) -> str | None:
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
) -> list[Any]:
    import importlib

    agents_mod = importlib.import_module("agents")
    # Not `agents.tool`, which is a submodule. Same class as handler._build_agent_tools.
    FunctionTool = agents_mod.FunctionTool

    if not node.config.get("tools"):
        return []

    result = []
    for name, tool_cfg in node.config["tools"].items():
        # Only a config tool with a function handler is offered: a missing handler or a
        # NativeTool never reaches the model.
        if not is_function_tool(tool_handlers.get(name), name):
            continue

        # on_invoke_tool receives (ToolContext, json_args_str); decode and dispatch.
        async def _execute(_ctx: Any, args_str: str, _name: str = name) -> str:
            handler = tool_handlers.get(_name)
            if not handler or isinstance(handler, NativeTool):
                raise ValueError(f'No handler registered for tool "{_name}"')
            try:
                args = json.loads(args_str) if args_str else {}
            except (json.JSONDecodeError, ValueError):
                args = {}
            # Handlers may be sync or async. Same rule as handler._build_agent_tools
            # and tracking.wrap_tool_handlers — awaiting a plain return raises.
            result = handler(args)
            if inspect.isawaitable(result):
                result = await result
            return tool_result_string(result)

        t = FunctionTool(
            name=name,
            description=tool_cfg.get("description", "") or "",
            params_json_schema=tool_cfg.get("parameters")
            or {"type": "object", "properties": {}},
            on_invoke_tool=_execute,
            # Send the config's schema as given, like the TypeScript graph's `strict: false`.
            # Strict mode would make every property required and reject additionalProperties.
            strict_json_schema=False,
        )
        result.append(t)
    return result


class OpenAINativeGraphOptions(TypedDict, total=False):
    """Options for :func:`to_openai_agents`."""

    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool]
    context: LDContext
    """LaunchDarkly context used for tracking events. Required for LD telemetry."""


def to_openai_agents(
    def_promise: Awaitable[GraphDefinition],
    opts: OpenAINativeGraphOptions | None = None,
) -> NativeGraphRunner:
    """
    Converts a resolved ``GraphDefinition`` into an OpenAI Agents SDK agent tree
    and returns a caller that runs the graph natively via ``Runner.run``.

    Example::

        from launchdarkly_ai_server import resolve_graph
        from launchdarkly_ai_openai_agents import to_openai_agents

        result = await to_openai_agents(
            resolve_graph("support-graph", context=ctx),
            {"context": ctx},
        ).invoke("I was double charged")
    """
    report_usage("openai-agents.toOpenAIAgents", PACKAGE_NAME, __version__)
    _opts = opts or {}

    async def invoke(
        input_text: str = "",
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        import importlib

        agents_mod = importlib.import_module("agents")
        Agent = agents_mod.Agent
        Runner = agents_mod.Runner
        handoff_fn = agents_mod.handoff
        RunHooks = agents_mod.RunHooks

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
        raw_ld_context = _opts.get("context")
        ld_context = (
            to_ld_context(get_client(), raw_ld_context)
            if raw_ld_context is not None
            else None
        )

        start_time = time.monotonic()
        run_id = str(uuid.uuid4())
        tracer_name = "@launchdarkly/ai-openai-agents"
        if _HAS_OTEL:
            span = trace.get_tracer(tracer_name).start_span("launchdarkly.graph")
        else:
            span = None

        # Declared outside the try so the failure path can end the node entries
        # still open when the run stopped, with what each had already spent.
        node_run_ids: dict[str, str] = {}
        entry_usage: dict[str, RunUsage] = {}
        run_started = False

        # One try covers setup and the run, so a setup error (an agent that
        # fails to build) is recorded on the span and tracked as an invocation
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
            agent_name_to_key: dict[str, str] = {}
            agent_ctx: dict[str, Any] = {}
            # Each entry into a node is its own model call, so it is tracked
            # under its own run id. The id is minted when the run enters the
            # node: at the start of the run for the root, else at the handoff
            # or the start hook, whichever fires first (a handoff target can
            # start without its own start hook); a start hook after the handoff
            # is the same entry. The entry ends at on_agent_end or at a handoff
            # out, which clear the id, so a later entry gets a new one.
            # Graph-level events keep the graph's run id.
            node_run_ids[root.key] = str(uuid.uuid4())
            edges_from = def_obj.edges_from

            # Post-order traversal (leaves first) using the edges_from function
            visited: set[str] = set()

            async def _visit(node_key: str) -> None:
                if node_key in visited:
                    return
                visited.add(node_key)
                for edge in edges_from(node_key):
                    await _visit(edge.target_key)

                node = def_obj.get_node(node_key)
                if node is None:
                    return

                child_handoffs = []
                for edge in edges_from(node_key):
                    child_agent = agent_ctx.get(edge.target_key)
                    if child_agent is None:
                        # Unbuilt only when the edge closes a cycle; drop it so the graph still builds.
                        logger.warning(
                            'Dropping cyclic edge "%s" -> "%s"',
                            node_key,
                            edge.target_key,
                        )
                        continue
                    child_handoffs.append(handoff_fn(child_agent))

                instructions = _build_instructions(node, vs)
                tools = _build_node_tools(node, tool_handlers)
                agent_name = _sanitize_name(node.key)
                agent_name_to_key[agent_name] = node.key

                node_model_settings_params = _model_settings_parameters(node.config)
                agent = Agent(
                    name=agent_name,
                    model=node.config.get("model", {}).get("name", "gpt-4o"),
                    **(
                        {
                            "model_settings": agents_mod.ModelSettings(
                                **node_model_settings_params
                            )
                        }
                        if node_model_settings_params
                        else {}
                    ),
                    **({"instructions": instructions} if instructions else {}),
                    **({"tools": tools} if tools else {}),
                    **({"handoffs": child_handoffs} if child_handoffs else {}),
                )
                agent_ctx[node.key] = agent

            await _visit(root.key)

            root_agent = agent_ctx.get(root.key)
            if root_agent is None:
                raise ValueError(f'Root agent "{root.key}" was not built')

            # Lifecycle hooks for LD tracking
            def _end_entry(node_key: str) -> None:
                """Ends the node's current entry: tracks its generation under the
                entry's run id and clears the id."""
                node_run_id = node_run_ids.pop(node_key, None)
                entry_usage.pop(node_key, None)
                if node_run_id is None:
                    logger.warning(
                        'Node "%s" ended without being entered; not tracking it',
                        node_key,
                    )
                    return
                if ld_context:
                    node = def_obj.get_node(node_key)
                    if node:
                        td = make_track_data(node, def_obj.key, node_run_id)
                        get_client().track(
                            "$ld:ai:generation:success", ld_context, td, 1
                        )

            class _LDHooks(RunHooks):  # type: ignore[misc, valid-type]
                # The Agents SDK calls on_agent_end only for the agent that gives
                # the final output. An agent that hands off gets on_handoff
                # instead, so the handoff ends its entry.
                async def on_agent_end(
                    self, context: Any, agent: Any, output: Any
                ) -> None:
                    node_key = agent_name_to_key.get(agent.name)
                    if node_key:
                        _end_entry(node_key)

                async def on_handoff(
                    self, context: Any, from_agent: Any, to_agent: Any
                ) -> None:
                    from_key = agent_name_to_key.get(from_agent.name)
                    if from_key:
                        _end_entry(from_key)
                    to_key = agent_name_to_key.get(to_agent.name)
                    if to_key:
                        # A handoff always enters its target anew.
                        node_run_ids[to_key] = str(uuid.uuid4())
                        entry_usage.pop(to_key, None)
                    if from_key and ld_context:
                        from_node = def_obj.get_node(from_key)
                        if from_node:
                            td = make_track_data(from_node, def_obj.key, run_id)
                            get_client().track(
                                "$ld:ai:graph:handoff_success", ld_context, td, 1
                            )

                async def on_llm_end(
                    self, context: Any, agent: Any, response: Any
                ) -> None:
                    # Each model call's usage, kept per node entry so a run that
                    # fails mid-node can still report what that node spent.
                    node_key = agent_name_to_key.get(agent.name)
                    usage = getattr(response, "usage", None)
                    if node_key is None or usage is None:
                        return
                    entry_usage.setdefault(node_key, RunUsage()).add(
                        SpanUsage(
                            input=int(getattr(usage, "input_tokens", 0) or 0),
                            output=int(getattr(usage, "output_tokens", 0) or 0),
                        )
                    )

                async def on_agent_start(self, context: Any, agent: Any) -> None:
                    node_key = agent_name_to_key.get(agent.name)
                    if not node_key:
                        return
                    # Keeps the id the handoff (or the run's start) minted for
                    # this entry.
                    node_run_ids.setdefault(node_key, str(uuid.uuid4()))
                    if node_key in path:
                        return
                    index = len(path)
                    path.append(node_key)
                    if not ld_context:
                        return
                    node = def_obj.get_node(node_key)
                    if node:
                        td = make_track_data(node, def_obj.key, run_id)
                        get_client().track(
                            "$ld:ai:graph:node",
                            ld_context,
                            {**td, "nodeKey": node_key, "index": index},
                            1,
                        )

            hooks = _LDHooks()

            root_prompt: str | list[dict[str, Any]] = input_text
            if history:
                # config.instructions takes priority over config.messages, so skip
                # config conversation turns when instructions are set (parity with the
                # single-node handler's history composition order).
                config_messages = (
                    []
                    if root.config.get("instructions")
                    else [
                        {
                            **message,
                            "content": _parse_message_content(
                                message.get("content", ""), vs
                            ),
                        }
                        for message in (root.config.get("messages") or [])
                        if message.get("role") != "system"
                    ]
                )
                turns = compose_history(
                    history=history,
                    user_input=input_text,
                    config_messages=config_messages,
                )
                root_prompt = _to_openai_agent_items(turns)

            # Only the root node's `max_turns` applies. The whole graph is one `Runner.run`, and
            # the Agents SDK counts turns once for that run, across every handoff: `max_turns` is
            # a `Runner.run` argument, and `Agent` has no per-agent turn limit to set from a
            # child node's config.
            root_max_turns = model_parameters(root.config).get("max_turns")
            root_run_kwargs = (
                {"max_turns": root_max_turns} if root_max_turns is not None else {}
            )
            # From here the root's entry is open, so a failure ends it as failed.
            run_started = True
            result = await Runner.run(
                root_agent, root_prompt, hooks=hooks, **root_run_kwargs
            )

            final_output = str(result.final_output or "")
            # Sum usage across all raw_responses
            input_tokens = sum(
                getattr(r.usage, "input_tokens", 0)
                for r in result.raw_responses
                if hasattr(r, "usage")
            )
            output_tokens = sum(
                getattr(r.usage, "output_tokens", 0)
                for r in result.raw_responses
                if hasattr(r, "usage")
            )
            total_tokens = sum(
                getattr(r.usage, "total_tokens", 0)
                for r in result.raw_responses
                if hasattr(r, "usage")
            )

            total_usage = {
                "input": input_tokens,
                "output": output_tokens,
                "total": total_tokens,
            }
            duration = int((time.monotonic() - start_time) * 1000)

            if span:
                span.set_attribute("launchdarkly.graph.path", "->".join(path))
                span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
                span.set_attribute("gen_ai.usage.total_tokens", total_tokens)

            if ld_context:
                graph_td = make_graph_track_data(def_obj.key, run_id)
                client = get_client()
                client.track(
                    "$ld:ai:graph:duration:total", ld_context, graph_td, duration
                )
                client.track(
                    "$ld:ai:graph:total_tokens", ld_context, graph_td, total_tokens
                )
                client.track("$ld:ai:graph:invocation_success", ld_context, graph_td, 1)

            if span:
                span.set_status(SpanStatusCode.OK)
            return {"response": final_output, "usage": total_usage}
        except (Exception, asyncio.CancelledError) as exc:
            # A cancelled run is a failed run, the same as for config(). The
            # CancelledError still propagates.
            if span:
                if isinstance(exc, Exception):
                    span.record_exception(exc)
                _set_error_attributes(span, exc)
                span.set_status(SpanStatusCode.ERROR, str(exc) or type(exc).__name__)
            if ld_context:
                client = get_client()
                if run_started:
                    _fail_open_entries(
                        client, ld_context, def_obj, node_run_ids, entry_usage
                    )
                graph_td = make_graph_track_data(def_obj.key, run_id)
                client.track(
                    "$ld:ai:graph:duration:total",
                    ld_context,
                    graph_td,
                    int((time.monotonic() - start_time) * 1000),
                )
                client.track("$ld:ai:graph:invocation_failure", ld_context, graph_td, 1)
            raise
        finally:
            if span:
                span.end()

    # A class, not a SimpleNamespace, so mypy checks invoke against NativeGraphRunner.
    _invoke = invoke

    class _Runner:
        invoke = staticmethod(_invoke)

    return _Runner()
