"""Native ADK agent adapter for a LaunchDarkly agent graph."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from launchdarkly_ai_server import (
    NativeTool,
    get_client,
    make_track_data,
    report_usage,
    set_ld_span_attributes,
    to_ld_context,
)
from launchdarkly_ai_server.utils import make_graph_track_data

from ._version import PACKAGE_NAME, __version__
from .handler import (
    _config_turns,
    _generate_content_config,
    _instruction,
    _resolve_model,
    _session_event,
    _user_message,
    builtin_tool,
    event_text,
    history_contents,
    make_function_tool,
    native_of,
    vertex_target,
)
from .spans import usage_counts

try:
    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.runners import InMemoryRunner
    from google.adk.tools.function_tool import FunctionTool
except ImportError:  # pragma: no cover - unit tests patch these names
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


class _AdkAgents:
    def __init__(self, definition: Any, options: dict[str, Any]) -> None:
        self._definition = definition
        self._options = options

    async def invoke(
        self,
        user_input: str | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        graph_def = await self._definition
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
        try:
            if span is not None:
                set_ld_span_attributes(
                    span,
                    {
                        "__ld": make_graph_track_data(graph_def.key, run_id),
                        "ldContext": context,
                    },
                )
            variables = variables or {}
            tool_handlers = self._options.get("tool_handlers") or {}
            handoff: dict[str, str | None] = {"target": None}
            agents = _build_agents(
                graph_def, variables, tool_handlers, handoff, self._options
            )

            current = graph_def.root
            seen: set[str] = set()
            seed = history
            current_input = user_input or ""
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
                handoff["target"] = None
                output, step = await _run_agent(
                    agents[current.key],
                    current_input,
                    _config_turns(current.config or {}, variables) + list(seed or []),
                )
                seed = None
                current_input = output
                for key in usage:
                    usage[key] += step[key]
                target = handoff["target"]
                if target and ld_context is not None:
                    get_client().track(
                        "$ld:ai:graph:handoff_success",
                        ld_context,
                        make_track_data(current, graph_def.key, run_id),
                        1,
                    )
                current = graph_def.get_node(target) if target else None
            if span is not None:
                span.set_attribute("launchdarkly.graph.path", "->".join(path))
                if SpanStatusCode is not None:
                    span.set_status(SpanStatusCode.OK)
            if ld_context is not None:
                _track_success(graph_def.key, run_id, ld_context, usage, start)
            return {"response": output, "usage": usage}
        except Exception as exc:
            if span is not None:
                span.record_exception(exc)
                if SpanStatusCode is not None:
                    span.set_status(SpanStatusCode.ERROR, str(exc))
            if ld_context is not None:
                get_client().track(
                    "$ld:ai:graph:invocation_failure",
                    ld_context,
                    make_graph_track_data(graph_def.key, run_id),
                    1,
                )
            raise
        finally:
            if span is not None:
                span.end()


def to_adk_agents(definition: Any, opts: dict[str, Any] | None = None) -> Any:
    """Builds one ADK agent per graph node from an awaitable ``resolve_graph()`` result.

    ``opts`` takes ``tool_handlers``, ``context``, and the handler factory's model options:
    ``api_key``, ``use_vertexai``, ``project``, ``location`` and ``model``.
    """
    report_usage("google-adk-agents.toAdkAgents", PACKAGE_NAME, __version__)
    options = dict(opts or {})
    options["project"], options["location"] = vertex_target(
        bool(options.get("use_vertexai")),
        options.get("project"),
        options.get("location"),
    )
    return _AdkAgents(definition, options)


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


def _build_agents(
    graph_def: Any,
    variables: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    handoff: dict[str, str | None],
    options: dict[str, Any],
) -> dict[str, Any]:
    agents: dict[str, Any] = {}
    _visit(
        graph_def, graph_def.root, agents, variables, tool_handlers, handoff, options
    )
    return agents


def _visit(
    graph_def: Any,
    node: Any,
    agents: dict[str, Any],
    variables: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    handoff: dict[str, str | None],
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
        tools.append(_transfer_tool(str(target_key), handoff))
    config = node.config or {}
    tools = _node_tools(config, tool_handlers) + tools
    agent_kwargs: dict[str, Any] = {
        "name": _agent_name(node.key),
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


def _transfer_tool(target_key: str, handoff: dict[str, str | None]) -> Any:
    def _select() -> str:
        handoff["target"] = target_key
        return target_key

    return make_function_tool(
        FunctionTool,
        _select,
        name=_transfer_name(target_key),
        description=f"Transfer to {target_key}",
    )


def _transfer_name(target_key: str) -> str:
    return f"transfer_to_{_agent_name(target_key)}"


def _agent_name(key: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in key)
    return cleaned or "agent"


async def _run_agent(
    agent: Any,
    user_input: str,
    history: list[dict[str, Any]] | None,
) -> tuple[str, dict[str, int]]:
    runner = InMemoryRunner(agent, app_name=_APP)
    session = await runner.session_service.create_session(app_name=_APP, user_id="user")
    if history:
        for content in history_contents(history):
            await runner.session_service.append_event(session, _session_event(content))
    output = ""
    usage = {"input": 0, "output": 0, "total": 0}
    async for event in runner.run_async(
        user_id="user",
        session_id=session.id,
        new_message=_user_message(user_input),
    ):
        if getattr(event, "partial", False):
            continue
        checker = getattr(event, "is_final_response", None)
        if not callable(checker) or checker():
            output = event_text(event)
        prompt, candidates, total = usage_counts(getattr(event, "usage_metadata", None))
        usage = {
            "input": usage["input"] + prompt,
            "output": usage["output"] + candidates,
            "total": usage["total"] + total,
        }
    return output, usage
