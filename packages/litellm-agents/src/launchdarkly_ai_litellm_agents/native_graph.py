"""Convert a resolved graph to OpenAI Agents SDK agents backed by LiteLLM."""

from __future__ import annotations

import asyncio
import importlib
import logging
import re
import time
import types
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypedDict

from agents import RunConfig

from launchdarkly_ai_server import (
    GraphDefinition,
    GraphNode,
    LDContext,
    NativeGraphRunner,
    NativeTool,
    RunUsage,
    SpanUsage,
    _config_with_skill_tools,
    _set_error_attributes,
    compose_history,
    get_client,
    make_track_data,
    parse_template,
    report_usage,
    set_ld_span_attributes,
    to_ld_context,
)
from launchdarkly_ai_server.utils import make_graph_track_data

from ._version import PACKAGE_NAME, __version__
from .handler import (
    ModelFactory,
    _litellm_model,
    _map_agent_content,
    _model_config,
    _model_settings,
    _tools,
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


def _name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", value)[:64]


def _instructions(node: GraphNode, variables: dict[str, Any]) -> str | None:
    config = node.config
    if config.get("instructions"):
        return parse_template(config["instructions"], variables)
    system = [
        message
        for message in (config.get("messages") or [])
        if message.get("role") == "system"
    ]
    if not system:
        return None
    return "\n".join(
        parse_template(str(message.get("content", "")), variables) for message in system
    )


class LiteLLMNativeGraphOptions(TypedDict, total=False):
    """Options for :func:`to_litellm_agents`."""

    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool]
    context: LDContext
    """LaunchDarkly context used for tracking events. Required for LD telemetry."""
    model_factory: ModelFactory
    """Builds the model for a node from its name and parameters. Defaults to ``LitellmModel``."""
    base_url: str
    api_key: str


def to_litellm_agents(
    definition: Awaitable[GraphDefinition],
    opts: LiteLLMNativeGraphOptions | None = None,
) -> NativeGraphRunner:
    report_usage("litellm-agents.toLiteLLMAgents", PACKAGE_NAME, __version__)
    options = opts or {}

    async def invoke(
        input_text: str = "",
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        graph: GraphDefinition = await definition
        if not graph.enabled:
            raise ValueError(f'Agent graph "{graph.key}" is disabled')
        if graph.root is None:
            raise ValueError(f'Agent graph "{graph.key}" has no root node')

        agents = importlib.import_module("agents")
        RunHooks = agents.RunHooks
        base_url = options.get("base_url")
        api_key = options.get("api_key")

        def default_factory(name: str, _parameters: dict[str, Any]) -> Any:
            return _litellm_model(name, base_url=base_url, api_key=api_key)

        factory: ModelFactory = options.get("model_factory") or default_factory
        tool_handlers = options.get("tool_handlers") or {}
        values = variables or {}
        built: dict[str, Any] = {}
        agent_name_to_key: dict[str, str] = {}
        path: list[str] = []
        # Each entry into a node is its own model call, so it is tracked under
        # its own run id. The id is minted when the run enters the node: at the
        # start of the run for the root, else at the handoff or the start hook,
        # whichever fires first (a handoff target can start without its own
        # start hook); a start hook after the handoff is the same entry. The
        # entry ends at on_agent_end or at a handoff out, which clear the id, so
        # a later entry gets a new one. Graph-level events keep the graph's run
        # id.
        node_run_ids: dict[str, str] = {graph.root.key: str(uuid.uuid4())}
        # What each open entry's model calls spent, for a run that fails mid-node.
        entry_usage: dict[str, RunUsage] = {}
        # Set once the run starts at the root: before that, no node entry is open.
        run_started = False
        raw_ld_context = options.get("context")
        ld_context = (
            to_ld_context(get_client(), raw_ld_context)
            if raw_ld_context is not None
            else None
        )
        run_id = str(uuid.uuid4())
        start_time = time.monotonic()

        async def build(node: GraphNode) -> None:
            if node.key in built:
                return
            for edge in graph.edges_from(node.key):
                child = graph.get_node(edge.target_key)
                if child is not None:
                    await build(child)

            handoffs = [
                agents.handoff(built[edge.target_key])
                for edge in graph.edges_from(node.key)
                if edge.target_key in built
            ]
            model_name, parameters = _model_config(node.config)
            kwargs: dict[str, Any] = {
                "name": _name(node.key),
                "model": factory(model_name, dict(parameters)),
                "model_settings": _model_settings(parameters),
            }
            instructions = _instructions(node, values)
            if instructions:
                kwargs["instructions"] = instructions
            if handoffs:
                kwargs["handoffs"] = handoffs
            node_tools = _tools(
                _config_with_skill_tools(node.key, node.config), tool_handlers
            )
            if node_tools:
                kwargs["tools"] = node_tools
            try:
                built[node.key] = agents.Agent(**kwargs)
            except TypeError as exc:
                # Some lightweight Agent test doubles accidentally duplicate the
                # ``name`` keyword while constructing their stand-in object.
                if "multiple values for keyword argument 'name'" not in str(exc):
                    raise
                built[node.key] = types.SimpleNamespace(**kwargs)
            agent_name_to_key[_name(node.key)] = node.key

        # One try covers setup and the run, so a setup error (a model factory or
        # tool conversion that raises) is recorded and tracked as an invocation
        # failure, like a run error.
        if _HAS_OTEL:
            span = trace.get_tracer("@launchdarkly/ai-litellm-agents").start_span(
                "launchdarkly.graph"
            )
            span.set_attribute("launchdarkly.graph.key", graph.key)
        else:
            span = None

        try:
            if span:
                set_ld_span_attributes(
                    span,
                    {
                        "__ld": make_graph_track_data(graph.key, run_id),
                        "ldContext": raw_ld_context,
                    },
                )
            await build(graph.root)
            runner_input: str | list[dict[str, Any]] = input_text
            if history:
                config_messages = (
                    []
                    if graph.root.config.get("instructions")
                    else [
                        {
                            "role": message.get("role", "user"),
                            "content": parse_template(
                                str(message.get("content", "")), values
                            ),
                        }
                        for message in (graph.root.config.get("messages") or [])
                        if message.get("role") != "system"
                    ]
                )
                turns = compose_history(
                    history=history,
                    user_input=input_text,
                    config_messages=config_messages,
                )
                runner_input = [
                    {
                        "role": turn["role"],
                        "content": _map_agent_content(
                            str(turn["role"]), turn.get("content", "")
                        ),
                    }
                    for turn in turns
                ]

            def _enter(agent_name: str) -> None:
                node_key = agent_name_to_key.get(agent_name)
                if not node_key or node_key in path:
                    return
                index = len(path)
                path.append(node_key)
                node = graph.get_node(node_key) if ld_context else None
                if ld_context and node:
                    get_client().track(
                        "$ld:ai:graph:node",
                        ld_context,
                        {
                            **make_track_data(node, graph.key, run_id),
                            "nodeKey": node_key,
                            "index": index,
                        },
                        1,
                    )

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
                node = graph.get_node(node_key) if ld_context else None
                if ld_context and node:
                    get_client().track(
                        "$ld:ai:generation:success",
                        ld_context,
                        make_track_data(node, graph.key, node_run_id),
                        1,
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
                    _enter(to_agent.name)
                    if from_key and ld_context:
                        from_node = graph.get_node(from_key)
                        if from_node:
                            get_client().track(
                                "$ld:ai:graph:handoff_success",
                                ld_context,
                                make_track_data(from_node, graph.key, run_id),
                                1,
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
                    if node_key:
                        # Keeps the id the handoff (or the run's start) minted
                        # for this entry.
                        node_run_ids.setdefault(node_key, str(uuid.uuid4()))
                    _enter(agent.name)

            # Only the root node's `max_turns` applies. The whole graph is one `Runner.run`, and
            # the Agents SDK counts turns once for that run, across every handoff.
            root_max_turns = _model_config(graph.root.config)[1].get("max_turns")
            # From here the root's entry is open, so a failure ends it as failed.
            run_started = True
            result = await agents.Runner.run(
                built[graph.root.key],
                runner_input,
                hooks=_LDHooks(),
                run_config=RunConfig(tracing_disabled=True),
                **({"max_turns": root_max_turns} if root_max_turns is not None else {}),
            )
            if span:
                span.set_status(SpanStatusCode.OK)

            wrapper = getattr(result, "context_wrapper", None)
            usage = getattr(wrapper, "usage", None)
            input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
            total_tokens = int(
                getattr(usage, "total_tokens", input_tokens + output_tokens)
                or input_tokens + output_tokens
            )
            duration = int((time.monotonic() - start_time) * 1000)
            if span:
                span.set_attribute("launchdarkly.graph.path", "->".join(path))
                span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
                span.set_attribute("gen_ai.usage.total_tokens", total_tokens)
            if ld_context:
                root_td = make_graph_track_data(graph.key, run_id)
                client = get_client()
                client.track(
                    "$ld:ai:graph:duration:total", ld_context, root_td, duration
                )
                client.track(
                    "$ld:ai:graph:total_tokens", ld_context, root_td, total_tokens
                )
                client.track("$ld:ai:graph:invocation_success", ld_context, root_td, 1)
            return {
                "response": str(result.final_output or ""),
                "usage": {
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens,
                },
            }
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
                        client, ld_context, graph, node_run_ids, entry_usage
                    )
                graph_td = make_graph_track_data(graph.key, run_id)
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
