"""Native ADK agent adapter for a LaunchDarkly agent graph."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypedDict

from launchdarkly_ai_server import (
    GraphDefinition,
    NativeGraphRunner,
    NativeTool,
    _set_error_attributes,
    get_client,
    make_track_data,
    report_usage,
    set_input_content_attributes,
    set_ld_span_attributes,
    set_output_content_attributes,
    text_message,
    to_ld_context,
    wrap_tool_handlers,
)
from launchdarkly_ai_server.lifecycle import effective_capture_content
from launchdarkly_ai_server.utils import make_graph_track_data

from . import spans as spanlib
from ._adk_tracing import suppressed
from ._version import PACKAGE_NAME, __version__
from .handler import (
    AdkErrorEvent,
    LaunchDarklyTelemetryPlugin,
    _config_turns,
    _detect_error_event,
    _generate_content_config,
    _history_contents,
    _instruction,
    _resolve_model,
    _session_event,
    _user_message,
    builtin_tool,
    event_text,
    make_function_tool,
    native_of,
    require_adk,
    vertex_target,
)
from .spans import usage_counts

try:
    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.plugins.base_plugin import BasePlugin
    from google.adk.runners import InMemoryRunner
    from google.adk.tools.function_tool import FunctionTool
except ImportError:  # pragma: no cover - unit tests patch these names

    class BasePlugin:  # type: ignore[no-redef]
        def __init__(self, name: str) -> None:
            self.name = name

    LlmAgent = None
    InMemoryRunner = None
    FunctionTool = None

try:
    from opentelemetry import trace
    from opentelemetry.trace import StatusCode as SpanStatusCode
except ImportError:  # pragma: no cover
    trace = None  # type: ignore[assignment]
    SpanStatusCode = None  # type: ignore[assignment,misc]

_TRACER = "@launchdarkly/ai-google-adk-agents"
_APP = "launchdarkly"


class GoogleAdkNativeGraphOptions(TypedDict, total=False):
    """Options for :func:`to_adk_agents`."""

    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool]
    context: Any
    """LaunchDarkly context used for tracking events. Required for LD telemetry."""
    api_key: str
    use_vertexai: bool
    project: str
    location: str
    model: Any
    capture_content: bool


class _Handoff:
    """The next node for one node run. The first transfer call decides it.

    ADK runs a response's function calls concurrently, so finish order says nothing about
    which call came first. ``observe`` records the transfer calls of each model response in
    response order, before any of its tools start; ``claim`` then ranks a call by its turn
    and its position in that response, so an earlier turn beats a later one and, within a
    turn, the lowest position wins whatever finishes first.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.target: str | None = None
        self._turn = 0
        self._calls: list[str] = []
        self._claimed: set[int] = set()
        self._best: tuple[int, float] | None = None

    def observe(self, call_names: list[str]) -> None:
        self._turn += 1
        self._calls = call_names
        self._claimed = set()

    def claim(self, tool_name: str, target_key: str) -> None:
        # A call is matched to a position by tool name, taking the earliest position of that
        # name not yet claimed, so a repeated call ([c, b, c]) keeps its earliest slot. A call
        # with no recorded position ranks last, so the first to run wins among those.
        position = float("inf")
        for index, name in enumerate(self._calls):
            if name == tool_name and index not in self._claimed:
                self._claimed.add(index)
                position = index
                break
        rank = (self._turn, position)
        if self._best is None or rank < self._best:
            self._best = rank
            self.target = target_key


class _HandoffOrderPlugin(BasePlugin):  # type: ignore[misc]
    """Tells the handoff the order of a response's function calls before its tools run."""

    def __init__(self, handoff: _Handoff) -> None:
        super().__init__(name="ld_handoff_order")
        self._handoff = handoff

    async def after_model_callback(
        self, *, callback_context: Any, llm_response: Any
    ) -> None:
        if getattr(llm_response, "partial", False):
            return
        parts = getattr(getattr(llm_response, "content", None), "parts", None) or []
        self._handoff.observe(
            [
                str(getattr(call, "name", ""))
                for part in parts
                if (call := getattr(part, "function_call", None)) is not None
            ]
        )


class _AdkGraphRunner:
    """Satisfies :class:`NativeGraphRunner`: ``invoke(input_text=..., variables=..., history=...)``."""

    def __init__(self, definition: Any, options: dict[str, Any]) -> None:
        self._definition = definition
        self._options = options

    async def invoke(
        self,
        input_text: str = "",
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        graph_def: GraphDefinition = (
            await self._definition
            if inspect.isawaitable(self._definition)
            else self._definition
        )
        context = self._options.get("context")
        if not getattr(graph_def, "enabled", True):
            raise RuntimeError(f"Graph {graph_def.key} is disabled")
        if getattr(graph_def, "root", None) is None:
            raise RuntimeError("Graph has no root")

        ld_context = None
        if context is not None:
            ld_context = to_ld_context(get_client(), context)
        span = _graph_span(graph_def.key)
        start = time.monotonic()
        run_id = str(uuid.uuid4())
        path: list[str] = []
        usage = {"input": 0, "output": 0, "total": 0}
        output = ""
        capture = effective_capture_content(self._options.get("capture_content"))
        # The node running now and the run id its node-level events carry, so a run that
        # fails or is cancelled can end that entry.
        open_node: Any = None
        open_run_id = ""
        open_node_start = 0.0
        open_plugin: LaunchDarklyTelemetryPlugin | None = None
        spent = {"input": 0, "output": 0, "total": 0}
        try:
            if span is not None:
                set_ld_span_attributes(
                    span,
                    {
                        "__ld": make_graph_track_data(graph_def.key, run_id),
                        "ldContext": context,
                    },
                )
                if capture:
                    set_input_content_attributes(
                        span,
                        True,
                        messages=[text_message("user", input_text or "")],
                    )
            variables = variables or {}
            tool_handlers = self._options.get("tool_handlers") or {}
            # Same wrapper the handler path uses via execute_and_track, so node tools
            # emit ``$ld:ai:tool_call``. Transfer tools are built locally and stay unwrapped.
            if ld_context is not None:
                tool_handlers = wrap_tool_handlers(
                    tool_handlers,
                    ld_context,
                    make_graph_track_data(graph_def.key, run_id),
                )
            handoff = _Handoff()
            names = _NodeNames()
            agents = _build_agents(
                graph_def, variables, tool_handlers, handoff, names, self._options
            )

            current = graph_def.root
            seen: set[str] = set()
            seed = history
            current_input = input_text or ""
            original_input = current_input
            while current is not None and current.key not in seen:
                seen.add(current.key)
                if ld_context is not None:
                    get_client().track(
                        "$ld:ai:graph:node",
                        ld_context,
                        {
                            **make_track_data(current, graph_def.key, run_id),
                            "nodeKey": current.key,
                            "index": len(path),
                        },
                        1,
                    )
                path.append(current.key)
                handoff.reset()
                # Each entry into a node is its own model call, tracked under its own run id;
                # graph-level events keep the graph's.
                node_run_id = str(uuid.uuid4())
                open_node, open_run_id = current, node_run_id
                node_start = time.monotonic()
                open_node_start = node_start
                spent = {"input": 0, "output": 0, "total": 0}
                node_config = current.config or {}
                plugin = LaunchDarklyTelemetryPlugin(
                    node_config,
                    spanlib.parent_context_of(span),
                    capture,
                )
                plugin.bind_turn(
                    _instruction(node_config, variables),
                    current_input,
                    tool_handlers,
                )
                open_plugin = plugin
                output = await _run_agent(
                    agents[current.key],
                    current_input,
                    _config_turns(node_config, variables) + list(seed or []),
                    spent,
                    plugin=plugin,
                    handoff=handoff,
                )
                open_plugin = None
                plugin.abandon_open_spans()
                open_node = None
                seed = None
                for key in usage:
                    usage[key] += spent[key]
                if ld_context is not None:
                    td = make_track_data(current, graph_def.key, node_run_id)
                    client = get_client()
                    dur = int((time.monotonic() - node_start) * 1000)
                    client.track("$ld:ai:duration:total", ld_context, td, dur)
                    client.track(
                        "$ld:ai:generation:success",
                        ld_context,
                        td,
                        1,
                    )
                    _track_node_tokens(client, ld_context, td, spent)
                target = handoff.target
                if target and ld_context is not None:
                    get_client().track(
                        "$ld:ai:graph:handoff_success",
                        ld_context,
                        make_track_data(current, graph_def.key, run_id),
                        1,
                    )
                # Same threading as client.graph: keep the original request when handing off.
                current_input = (
                    f"[Original request]\n{original_input}\n\n"
                    f"[Previous agent response]\n{output}"
                    if target
                    else output
                )
                current = graph_def.get_node(target) if target else None
            if span is not None:
                if capture:
                    set_output_content_attributes(
                        span, True, [text_message("assistant", output)]
                    )
                span.set_attribute("launchdarkly.graph.path", "->".join(path))
                span.set_attribute("gen_ai.usage.input_tokens", usage["input"])
                span.set_attribute("gen_ai.usage.output_tokens", usage["output"])
                span.set_attribute("gen_ai.usage.total_tokens", usage["total"])
                if SpanStatusCode is not None:
                    span.set_status(SpanStatusCode.OK)
            if ld_context is not None:
                _track_success(graph_def.key, run_id, ld_context, usage, start)
            return {"response": output, "usage": usage}
        except (Exception, asyncio.CancelledError) as exc:
            # A cancelled run is a failed run, the same as for config(). The CancelledError
            # still propagates.
            if open_plugin is not None:
                open_plugin.close_open_spans(exc)
            if span is not None:
                if isinstance(exc, Exception):
                    span.record_exception(exc)
                _set_error_attributes(span, exc)
                if SpanStatusCode is not None:
                    span.set_status(SpanStatusCode.ERROR, str(exc))
            if ld_context is not None:
                if open_node is not None:
                    _fail_open_entry(
                        ld_context,
                        open_node,
                        graph_def.key,
                        open_run_id,
                        spent,
                        open_node_start,
                    )
                graph_td = make_graph_track_data(graph_def.key, run_id)
                client = get_client()
                client.track(
                    "$ld:ai:graph:duration:total",
                    ld_context,
                    graph_td,
                    int((time.monotonic() - start) * 1000),
                )
                client.track(
                    "$ld:ai:graph:invocation_failure",
                    ld_context,
                    graph_td,
                    1,
                )
            raise
        finally:
            if span is not None:
                span.end()


def to_adk_agents(
    definition: Awaitable[GraphDefinition] | GraphDefinition,
    opts: GoogleAdkNativeGraphOptions | None = None,
) -> NativeGraphRunner:
    """Builds one ADK agent per graph node from a ``resolve_graph()`` result.

    ``definition`` may be the awaitable from ``resolve_graph()`` or the resolved definition.
    ``opts`` takes ``tool_handlers``, ``context``, and the handler factory's model options:
    ``api_key``, ``use_vertexai``, ``project``, ``location``, ``model`` and ``capture_content``.
    """
    report_usage("google-adk-agents.toAdkAgents", PACKAGE_NAME, __version__)
    options: dict[str, Any] = dict(opts or {})
    options["project"], options["location"] = vertex_target(
        bool(options.get("use_vertexai")),
        options.get("project"),
        options.get("location"),
    )
    return _AdkGraphRunner(definition, options)


def _graph_span(key: str) -> Any:
    if trace is None:
        return None
    span = trace.get_tracer(_TRACER).start_span("launchdarkly.graph")
    span.set_attribute("launchdarkly.graph.key", key)
    return span


def _track_success(
    graph_key: str,
    run_id: str,
    ld_context: Any,
    usage: dict[str, int],
    start: float,
) -> None:
    client = get_client()
    data = make_graph_track_data(graph_key, run_id)
    duration = int((time.monotonic() - start) * 1000)
    client.track("$ld:ai:graph:duration:total", ld_context, data, duration)
    client.track("$ld:ai:graph:total_tokens", ld_context, data, usage["total"])
    client.track("$ld:ai:graph:invocation_success", ld_context, data, 1)


def _track_node_tokens(
    client: Any, ld_context: Any, td: dict[str, Any], usage: dict[str, int]
) -> None:
    total = usage.get("input", 0) + usage.get("output", 0)
    if total > 0:
        client.track("$ld:ai:tokens:total", ld_context, td, total)
    if usage.get("input", 0) > 0:
        client.track("$ld:ai:tokens:input", ld_context, td, usage["input"])
    if usage.get("output", 0) > 0:
        client.track("$ld:ai:tokens:output", ld_context, td, usage["output"])


def _fail_open_entry(
    ld_context: Any,
    node: Any,
    graph_key: str,
    node_run_id: str,
    spent: dict[str, int],
    node_start: float,
) -> None:
    """Ends the node entry that was running when the run failed or was cancelled:
    duration, ``$ld:ai:generation:error`` once under the entry's run id, then the tokens
    it spent, when any."""
    client = get_client()
    data = make_track_data(node, graph_key, node_run_id)
    dur = int((time.monotonic() - node_start) * 1000)
    client.track("$ld:ai:duration:total", ld_context, data, dur)
    client.track("$ld:ai:generation:error", ld_context, data, 1)
    _track_node_tokens(client, ld_context, data, spent)


class _NodeNames:
    """Unique ADK agent names, so two keys that sanitize the same stay distinct."""

    def __init__(self) -> None:
        self._by_key: dict[str, str] = {}
        self._used: set[str] = set()

    def name_for(self, key: str) -> str:
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        base = _agent_name(key)
        name = base
        suffix = 2
        while name in self._used:
            name = f"{base}_{suffix}"
            suffix += 1
        self._used.add(name)
        self._by_key[key] = name
        return name


def _build_agents(
    graph_def: Any,
    variables: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    handoff: _Handoff,
    names: _NodeNames,
    options: dict[str, Any],
) -> dict[str, Any]:
    require_adk(LlmAgent, InMemoryRunner, FunctionTool)
    agents: dict[str, Any] = {}
    _visit(
        graph_def,
        graph_def.root,
        agents,
        variables,
        tool_handlers,
        handoff,
        names,
        options,
    )
    return agents


def _handoff_description(edge: Any, graph_def: Any, target_key: str) -> str:
    """``Transfer control to <key>. <detail>``, the same prefix the core graph builds."""
    handoff = getattr(edge, "handoff", None)
    detail = None
    if isinstance(handoff, dict):
        detail = handoff.get("description")
    elif handoff is not None:
        detail = getattr(handoff, "description", None)
    if not detail:
        target = graph_def.get_node(target_key)
        instructions = (getattr(target, "config", None) or {}).get("instructions") or ""
        detail = str(instructions)[:120]
    description = f"Transfer control to {target_key}."
    return f"{description} {detail}" if detail else description


def _visit(
    graph_def: Any,
    node: Any,
    agents: dict[str, Any],
    variables: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    handoff: _Handoff,
    names: _NodeNames,
    options: dict[str, Any],
) -> None:
    if node is None or node.key in agents:
        return
    targets: list[str] = []
    tools: list[Any] = []
    for edge in node.edges or []:
        target_key = getattr(edge, "target_key", None) or getattr(
            edge, "targetKey", None
        )
        if not target_key:
            continue
        targets.append(str(target_key))
        tools.append(
            _transfer_tool(
                str(target_key),
                handoff,
                names,
                _handoff_description(edge, graph_def, str(target_key)),
            )
        )
    config = node.config or {}
    tools = _node_tools(config, tool_handlers) + tools
    agent_kwargs: dict[str, Any] = {
        "name": names.name_for(node.key),
        "model": _resolve_model(
            config,
            options.get("model"),
            api_key=options.get("api_key"),
            use_vertexai=bool(options.get("use_vertexai")),
            project=options.get("project"),
            location=options.get("location"),
        ),
        "instruction": _instruction(config, variables),
        "tools": tools,
    }
    generate_content_config = _generate_content_config(config)
    if generate_content_config is not None:
        agent_kwargs["generate_content_config"] = generate_content_config
    agents[node.key] = LlmAgent(**agent_kwargs)
    for target_key in targets:
        _visit(
            graph_def,
            graph_def.get_node(target_key),
            agents,
            variables,
            tool_handlers,
            handoff,
            names,
            options,
        )


def _node_tools(
    config: dict[str, Any], handlers: Mapping[str, Callable[..., Any] | NativeTool]
) -> list[Any]:
    built: list[Any] = []
    for key, spec in (config.get("tools") or {}).items():
        info = spec if isinstance(spec, dict) else {}
        name = str(info.get("name") or key)
        func = handlers.get(name) if name in handlers else handlers.get(key)
        if func is None:
            continue
        native = native_of(func)
        if native is not None:
            builtin = builtin_tool(native.tool_name)
            if builtin is not None:
                built.append(builtin)
            continue
        built.append(
            make_function_tool(
                FunctionTool,
                func,
                name=name,
                description=str(info.get("description") or ""),
                parameters=info.get("parameters"),
            )
        )
    return built


def _transfer_tool(
    target_key: str,
    handoff: _Handoff,
    names: _NodeNames,
    description: str,
) -> Any:
    tool_name = f"transfer_to_{names.name_for(target_key)}"

    def _select(_arguments: dict[str, Any] | None = None) -> str:
        handoff.claim(tool_name, target_key)
        return str(handoff.target)

    return make_function_tool(
        FunctionTool,
        _select,
        name=f"transfer_to_{names.name_for(target_key)}",
        description=description,
    )


def _agent_name(key: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in key)
    return cleaned or "agent"


async def _run_agent(
    agent: Any,
    user_input: str,
    history: list[dict[str, Any]] | None,
    spent: dict[str, int],
    *,
    plugin: LaunchDarklyTelemetryPlugin | None = None,
    handoff: _Handoff | None = None,
) -> str:
    runner_kwargs: dict[str, Any] = {"app_name": _APP}
    plugins = [
        p for p in (plugin, _HandoffOrderPlugin(handoff) if handoff else None) if p
    ]
    if plugins:
        runner_kwargs["plugins"] = plugins
    runner = InMemoryRunner(agent, **runner_kwargs)
    session = await runner.session_service.create_session(app_name=_APP, user_id="user")
    if history:
        for content in _history_contents(history):
            await runner.session_service.append_event(
                session, _session_event(content, agent.name)
            )
    output = ""
    adk_error: AdkErrorEvent | asyncio.CancelledError | None = None
    async for event in suppressed(
        runner.run_async(
            user_id="user",
            session_id=session.id,
            new_message=_user_message(user_input),
        )
    ):
        if getattr(event, "partial", False):
            continue
        checker = getattr(event, "is_final_response", None)
        if not callable(checker) or checker():
            output = event_text(event)
        adk_error = _detect_error_event(event) or adk_error
        prompt, candidates, total = usage_counts(getattr(event, "usage_metadata", None))
        spent["input"] += prompt
        spent["output"] += candidates
        spent["total"] += total
    if adk_error is not None:
        raise adk_error
    return output
