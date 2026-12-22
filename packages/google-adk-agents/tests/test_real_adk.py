"""Tests that drive a real google-adk runner with a stub model and an in-memory exporter.

google-adk is not a declared dependency of this workspace (see pyproject.toml), so the whole
module is skipped where it is not installed. No test opens a network connection.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("google.adk")

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from launchdarkly_ai_google_adk_agents.handler import (
    _create_google_adk_agents_handler,
)
from launchdarkly_ai_google_adk_agents.native_graph import to_adk_agents

_EXPORTER = InMemorySpanExporter()
_PROVIDER = TracerProvider()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))
trace.set_tracer_provider(_PROVIDER)

ADK_SCOPE = "gcp.vertex.agent"
TOOLS = {
    "get_weather": {
        "name": "get_weather",
        "description": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
}
CONFIG: dict[str, Any] = {
    "key": "cfg",
    "enabled": True,
    "instructions": "Be brief.",
    "model": {"name": "fake-model"},
    "provider": {"name": "google"},
    "tools": TOOLS,
    "_ldMeta": {"variationKey": "v1", "version": 1},
}


class ScriptedLlm(BaseLlm):
    """Call 1 asks for ``get_weather``; later calls answer in text. Records each request."""

    model: str = "fake-model"
    calls: int = 0
    requests: list[Any] = []  # noqa: RUF012 - pydantic copies field defaults
    usage: Any = None

    async def generate_content_async(
        self, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls += 1
        self.requests.append(llm_request)
        usage = self.usage or types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15
        )
        if self.calls == 1 and llm_request.config.tools:
            part = types.Part(
                function_call=types.FunctionCall(
                    name="get_weather", args={"city": "Paris"}
                )
            )
        else:
            part = types.Part(text="Sunny in Paris")
        yield LlmResponse(
            content=types.Content(role="model", parts=[part]), usage_metadata=usage
        )


@pytest.fixture(autouse=True)
def _clear_exporter() -> None:
    _EXPORTER.clear()


def _get_weather(city: str) -> dict[str, str]:
    return {"temp": "20C"}


def _names(scope: str | None = None, *, prefix: str = "") -> list[str]:
    return [
        s.name
        for s in _EXPORTER.get_finished_spans()
        if s.name.startswith(prefix)
        and (scope is None or s.instrumentation_scope.name == scope)
    ]


def _assert_one_tree() -> None:
    spans = _EXPORTER.get_finished_spans()
    assert [s.name for s in spans if s.instrumentation_scope.name == ADK_SCOPE] == []
    assert len(_names(prefix="chat ")) == 2
    assert _names(prefix="execute_tool ") == ["execute_tool get_weather"]


async def test_handler_run_exports_no_adk_spans() -> None:
    handler = _create_google_adk_agents_handler(model=ScriptedLlm())
    result = await handler(CONFIG, "weather?", {"get_weather": _get_weather})
    assert result["output"] == "Sunny in Paris"
    _assert_one_tree()


async def test_graph_run_exports_no_adk_spans() -> None:
    node = SimpleNamespace(
        key="root",
        config=CONFIG,
        meta={"variationKey": "v1", "version": 1},
        edges=[],
        is_terminal=True,
    )
    graph = SimpleNamespace(enabled=True, key="g", root=node, get_node=lambda key: node)

    async def resolved() -> Any:
        return graph

    runner = to_adk_agents(
        resolved(),
        {"model": ScriptedLlm(), "tool_handlers": {"get_weather": _get_weather}},
    )
    result = await runner.invoke("weather?")
    assert result["response"] == "Sunny in Paris"
    _assert_one_tree()


async def test_adk_spans_still_export_outside_the_handler() -> None:
    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.runners import InMemoryRunner

    handler = _create_google_adk_agents_handler(model=ScriptedLlm())
    await handler(CONFIG, "weather?", {"get_weather": _get_weather})
    _EXPORTER.clear()

    runner = InMemoryRunner(
        LlmAgent(name="mine", model=ScriptedLlm(), instruction="x"), app_name="own"
    )
    session = await runner.session_service.create_session(app_name="own", user_id="u")
    async for _ in runner.run_async(
        user_id="u",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
    ):
        pass
    assert _names(ADK_SCOPE), "the user's own ADK runs must keep their spans"


async def test_streaming_run_exports_no_adk_spans() -> None:
    handler = _create_google_adk_agents_handler(model=ScriptedLlm())
    stream = await handler.stream(CONFIG, "weather?", {"get_weather": _get_weather})
    events = [event async for event in stream]
    assert events[-1]["type"] == "done"
    _assert_one_tree()


HISTORY = [
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "Paris."},
]


def _assert_assistant_turn_is_the_models_own(llm: ScriptedLlm) -> None:
    contents = llm.requests[0].contents
    assert [(c.role, c.parts[0].text) for c in contents][:3] == [
        ("user", "What is the capital of France?"),
        ("model", "Paris."),
        ("user", "And its population?"),
    ]
    assert not any(
        "For context:" in (p.text or "") for c in contents for p in c.parts or []
    )


async def test_handler_seeded_assistant_turn_stays_a_model_turn() -> None:
    llm = ScriptedLlm()
    handler = _create_google_adk_agents_handler(model=llm)
    await handler({**CONFIG, "tools": {}}, "And its population?", None, None, HISTORY)
    _assert_assistant_turn_is_the_models_own(llm)


async def test_graph_seeded_assistant_turn_stays_a_model_turn() -> None:
    llm = ScriptedLlm()
    node = SimpleNamespace(
        key="root",
        config={**CONFIG, "tools": {}},
        meta={"variationKey": "v1", "version": 1},
        edges=[],
        is_terminal=True,
    )
    graph = SimpleNamespace(enabled=True, key="g", root=node, get_node=lambda k: node)

    async def resolved() -> Any:
        return graph

    await to_adk_agents(resolved(), {"model": llm}).invoke(
        "And its population?", history=HISTORY
    )
    _assert_assistant_turn_is_the_models_own(llm)


@pytest.mark.parametrize("api_key", [None, "an-api-key"])
def test_default_path_stays_on_the_gemini_api_when_the_vertex_env_is_set(
    monkeypatch: pytest.MonkeyPatch, api_key: str | None
) -> None:
    from launchdarkly_ai_google_adk_agents.handler import _resolve_model

    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    model = _resolve_model(
        CONFIG,
        None,
        api_key=api_key,
        use_vertexai=False,
        project=None,
        location=None,
    )
    assert model.api_client.vertexai is False


def test_explicit_vertex_opt_in_still_uses_vertex() -> None:
    from launchdarkly_ai_google_adk_agents.handler import _resolve_model

    model = _resolve_model(
        CONFIG,
        None,
        api_key=None,
        use_vertexai=True,
        project="p",
        location="us-central1",
    )
    assert model.api_client.vertexai is True


async def test_thinking_tokens_count_as_output_on_the_run_and_the_chat_span() -> None:
    llm = ScriptedLlm(
        usage=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=5,
            thoughts_token_count=20,
            total_token_count=35,
        )
    )
    handler = _create_google_adk_agents_handler(model=llm)
    result = await handler({**CONFIG, "tools": {}}, "hi")
    assert result["usage"] == {"input": 10, "output": 25, "total": 35}
    chat = next(s for s in _EXPORTER.get_finished_spans() if s.name.startswith("chat "))
    assert chat.attributes["gen_ai.usage.output_tokens"] == 25


THINKING = types.GenerateContentResponseUsageMetadata(
    prompt_token_count=10,
    candidates_token_count=5,
    thoughts_token_count=20,
    total_token_count=35,
)


async def test_thinking_tokens_count_as_output_when_streaming() -> None:
    handler = _create_google_adk_agents_handler(model=ScriptedLlm(usage=THINKING))
    stream = await handler.stream({**CONFIG, "tools": {}}, "hi")
    events = [event async for event in stream]
    assert events[-1]["usage"] == {"input": 10, "output": 25, "total": 35}


async def test_thinking_tokens_count_in_graph_node_and_graph_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    import launchdarkly_ai_google_adk_agents.native_graph as native_mod

    tracker = MagicMock()
    monkeypatch.setattr(native_mod, "get_client", lambda: tracker)
    monkeypatch.setattr(native_mod, "to_ld_context", lambda client, ctx: ctx)
    node = SimpleNamespace(
        key="root",
        config={**CONFIG, "tools": {}},
        meta={"variationKey": "v1", "version": 1},
        edges=[],
        is_terminal=True,
    )
    graph = SimpleNamespace(enabled=True, key="g", root=node, get_node=lambda k: node)

    async def resolved() -> Any:
        return graph

    result = await to_adk_agents(
        resolved(),
        {"model": ScriptedLlm(usage=THINKING), "context": {"kind": "user", "key": "u"}},
    ).invoke("hi")
    assert result["usage"] == {"input": 10, "output": 25, "total": 35}
    tracked = {c.args[0]: c.args[3] for c in tracker.track.call_args_list}
    assert tracked["$ld:ai:tokens:output"] == 25
    assert tracked["$ld:ai:tokens:input"] == 10


TOOL_USE = types.GenerateContentResponseUsageMetadata(
    prompt_token_count=10,
    tool_use_prompt_token_count=7,
    candidates_token_count=5,
    thoughts_token_count=20,
    total_token_count=42,
)
TOOL_USE_USAGE = {"input": 17, "output": 25, "total": 42}


async def test_tool_use_prompt_tokens_count_as_input_when_blocking() -> None:
    handler = _create_google_adk_agents_handler(model=ScriptedLlm(usage=TOOL_USE))
    result = await handler({**CONFIG, "tools": {}}, "hi")
    assert result["usage"] == TOOL_USE_USAGE
    chat = next(s for s in _EXPORTER.get_finished_spans() if s.name.startswith("chat "))
    assert chat.attributes["gen_ai.usage.input_tokens"] == 17
    assert chat.attributes["gen_ai.usage.output_tokens"] == 25
    root = next(s for s in _EXPORTER.get_finished_spans() if s.name == "invoke_agent")
    assert root.attributes["gen_ai.usage.input_tokens"] == 17
    assert root.attributes["gen_ai.usage.total_tokens"] == 42


async def test_tool_use_prompt_tokens_count_as_input_when_streaming() -> None:
    handler = _create_google_adk_agents_handler(model=ScriptedLlm(usage=TOOL_USE))
    stream = await handler.stream({**CONFIG, "tools": {}}, "hi")
    events = [event async for event in stream]
    assert events[-1]["usage"] == TOOL_USE_USAGE


def _graph_of(nodes: list[Any]) -> Any:
    by_key = {n.key: n for n in nodes}
    return SimpleNamespace(
        enabled=True, key="g", root=nodes[0], get_node=lambda k: by_key[k]
    )


def _graph_node(key: str, targets: list[str] | None = None) -> Any:
    return SimpleNamespace(
        key=key,
        config={**CONFIG, "tools": {}},
        meta={"variationKey": "v1", "version": 1},
        edges=[
            SimpleNamespace(target_key=t, key=f"{key}-{t}", source_key=key)
            for t in targets or []
        ],
        is_terminal=not targets,
    )


async def _run_graph(
    monkeypatch: pytest.MonkeyPatch, graph: Any, llm: ScriptedLlm
) -> tuple[Any, Any]:
    from unittest.mock import MagicMock

    import launchdarkly_ai_google_adk_agents.native_graph as native_mod

    tracker = MagicMock()
    monkeypatch.setattr(native_mod, "get_client", lambda: tracker)
    monkeypatch.setattr(native_mod, "to_ld_context", lambda client, ctx: ctx)

    async def resolved() -> Any:
        return graph

    runner = to_adk_agents(
        resolved(), {"model": llm, "context": {"kind": "user", "key": "u"}}
    )
    return await runner.invoke("hi"), tracker


async def test_tool_use_prompt_tokens_count_in_graph_node_and_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _graph_of([_graph_node("root")])
    result, tracker = await _run_graph(monkeypatch, graph, ScriptedLlm(usage=TOOL_USE))
    assert result["usage"] == TOOL_USE_USAGE
    tracked = {c.args[0]: c.args[3] for c in tracker.track.call_args_list}
    assert tracked["$ld:ai:tokens:input"] == 17
    assert tracked["$ld:ai:tokens:output"] == 25
    assert tracked["$ld:ai:tokens:total"] == 42


class TransferTwiceLlm(ScriptedLlm):
    """First turn calls transfer_to_b then transfer_to_c in the same response."""

    async def generate_content_async(
        self, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls += 1
        if self.calls == 1:
            parts = [
                types.Part(
                    function_call=types.FunctionCall(name=f"transfer_to_{t}", args={})
                )
                for t in ("b", "c")
            ]
        else:
            parts = [types.Part(text="done")]
        yield LlmResponse(content=types.Content(role="model", parts=parts))


async def test_first_handoff_in_a_turn_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _graph_of(
        [_graph_node("a", ["b", "c"]), _graph_node("b"), _graph_node("c")]
    )
    _, tracker = await _run_graph(monkeypatch, graph, TransferTwiceLlm())
    nodes = [
        c.args[2]["nodeKey"]
        for c in tracker.track.call_args_list
        if c.args[0] == "$ld:ai:graph:node"
    ]
    assert nodes == ["a", "b"]


class ScriptedTransfersLlm(ScriptedLlm):
    """First turn calls the named transfer tools, in order, in one response."""

    order: list[str] = []  # noqa: RUF012 - pydantic copies field defaults

    async def generate_content_async(
        self, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls += 1
        if self.calls == 1:
            parts = [
                types.Part(
                    function_call=types.FunctionCall(name=f"transfer_to_{t}", args={})
                )
                for t in self.order
            ]
        else:
            parts = [types.Part(text="done")]
        yield LlmResponse(content=types.Content(role="model", parts=parts))


async def _visited_with_delay(
    monkeypatch: pytest.MonkeyPatch, order: list[str], delayed: str
) -> list[str]:
    import asyncio

    from google.adk.tools.function_tool import FunctionTool

    original = FunctionTool.run_async

    async def slowed(self: Any, *, args: Any, tool_context: Any) -> Any:
        if self.name == f"transfer_to_{delayed}":
            await asyncio.sleep(0.2)
        return await original(self, args=args, tool_context=tool_context)

    monkeypatch.setattr(FunctionTool, "run_async", slowed)
    graph = _graph_of(
        [_graph_node("a", ["b", "c"]), _graph_node("b"), _graph_node("c")]
    )
    _, tracker = await _run_graph(monkeypatch, graph, ScriptedTransfersLlm(order=order))
    return [
        c.args[2]["nodeKey"]
        for c in tracker.track.call_args_list
        if c.args[0] == "$ld:ai:graph:node"
    ]


async def test_earlier_position_transfer_wins_even_when_it_finishes_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await _visited_with_delay(monkeypatch, ["b", "c"], delayed="b") == [
        "a",
        "b",
    ]


async def test_repeated_transfer_call_keeps_its_earliest_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # [c, b, c]: the first c is at position 0 and wins although b finishes first.
    assert await _visited_with_delay(monkeypatch, ["c", "b", "c"], delayed="c") == [
        "a",
        "c",
    ]


class ChainLlm(ScriptedLlm):
    """Model call 1 (node a) transfers to b, call 3 (node b) transfers to c; the rest answer."""

    async def generate_content_async(
        self, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls += 1
        target = {1: "b", 3: "c"}.get(self.calls)
        part = (
            types.Part(
                function_call=types.FunctionCall(name=f"transfer_to_{target}", args={})
            )
            if target
            else types.Part(text="done")
        )
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


async def test_a_node_reached_by_handoff_can_hand_off_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _graph_of(
        [_graph_node("a", ["b"]), _graph_node("b", ["c"]), _graph_node("c")]
    )
    _, tracker = await _run_graph(monkeypatch, graph, ChainLlm())
    nodes = [
        c.args[2]["nodeKey"]
        for c in tracker.track.call_args_list
        if c.args[0] == "$ld:ai:graph:node"
    ]
    assert nodes == ["a", "b", "c"]


class ErrorResponseLlm(ScriptedLlm):
    """Answers every call with an error response instead of content."""

    error_code: str = "SAFETY"
    error_message: str = "blocked"

    async def generate_content_async(
        self, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls += 1
        yield LlmResponse(error_code=self.error_code, error_message=self.error_message)


def _chat_span() -> Any:
    return next(s for s in _EXPORTER.get_finished_spans() if s.name.startswith("chat "))


@pytest.mark.parametrize(
    ("code", "message"),
    [("CANCELLED", "stopped"), ("canceled", "stopped"), ("UNKNOWN", "Request Aborted")],
)
async def test_cancelled_model_response_ends_the_chat_span_cancelled(
    code: str, message: str
) -> None:
    import asyncio

    handler = _create_google_adk_agents_handler(
        model=ErrorResponseLlm(error_code=code, error_message=message)
    )
    with pytest.raises(asyncio.CancelledError):
        await handler({**CONFIG, "tools": {}}, "hi")
    chat = _chat_span()
    assert chat.attributes["error.type"] == "cancelled"
    assert chat.attributes["launchdarkly.run.cancelled"] is True
    root = next(s for s in _EXPORTER.get_finished_spans() if s.name == "invoke_agent")
    assert root.attributes["error.type"] == "cancelled"


@pytest.mark.parametrize(
    ("code", "message"),
    [("SAFETY", "blocked"), ("cancelled", "stopped"), ("CANCELED", "stopped")],
)
async def test_other_error_responses_still_fail_the_chat_span(
    code: str, message: str
) -> None:
    from launchdarkly_ai_google_adk_agents import AdkErrorEvent

    handler = _create_google_adk_agents_handler(
        model=ErrorResponseLlm(error_code=code, error_message=message)
    )
    with pytest.raises(AdkErrorEvent):
        await handler({**CONFIG, "tools": {}}, "hi")
    chat = _chat_span()
    assert chat.attributes["error.type"] == "AdkErrorEvent"
    assert "launchdarkly.run.cancelled" not in chat.attributes


async def test_cancelled_model_response_in_a_graph_node_is_a_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    graph = _graph_of([_graph_node("root")])
    with pytest.raises(asyncio.CancelledError):
        await _run_graph(monkeypatch, graph, ErrorResponseLlm(error_code="CANCELLED"))
    assert _chat_span().attributes["error.type"] == "cancelled"
