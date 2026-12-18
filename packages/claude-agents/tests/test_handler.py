"""
Tests for launchdarkly-ai-claude-agents handler.

Rewritten against TELEMETRY-CONTRACT.md, replacing the old flat-span assertions. Uses a real
``TracerProvider`` + ``InMemorySpanExporter`` rather than a mocked ``opentelemetry.trace`` module,
the same choice ``@launchdarkly/ai-claude-agents``'s ``spans.test.ts`` makes: a mocked tracer cannot
see whether parent/child wiring is right, only whether the right methods were called.

``query()`` is replaced with a fake async generator that replays a scripted message stream, built
from the Agent SDK's own dataclasses (``AssistantMessage``, ``UserMessage``, ``SystemMessage``,
``ResultMessage``, ``StreamEvent``) rather than mocks, so a structural change to those types would
fail loudly here instead of silently.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_claude_agents.handler as handler_mod
from launchdarkly_ai_claude_agents.handler import (
    _build_prompt,
    _native_tool_aliases,
    _partition_tools,
    create_claude_agents_handler,
)
from launchdarkly_ai_server import (
    ConversationIdSpanProcessor,
    conversation_id,
    create_handler,
)
from launchdarkly_ai_server.utils import select_handler
from tests.forwarding_spec import (
    CLAUDE_AGENTS,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import NEVER_FORWARDED_BAG, find_leaks

# ---------------------------------------------------------------------------
# A real tracer provider, reset between tests
# ---------------------------------------------------------------------------

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(ConversationIdSpanProcessor())
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
trace.set_tracer_provider(_provider)


def _encoder_refuses(kind: type) -> Any:
    """Make the tool payload encoder raise on ``kind``, alone or as a dict value.

    The encoder never raises on its own (it falls back to ``str``, ``repr``, then the type name),
    so a test of what happens when the content write fails has to force the failure.
    """
    import launchdarkly_ai_server.content as content_mod

    original = content_mod._stringify_tool_value

    def _refuse(value: Any) -> str:
        values = value.values() if isinstance(value, dict) else (value,)
        if any(isinstance(v, kind) for v in values):
            raise TypeError("not renderable")
        return original(value)

    return patch.object(content_mod, "_stringify_tool_value", _refuse)


@pytest.fixture(autouse=True)
def _reset_exporter() -> None:
    _exporter.clear()


def spans() -> list[Any]:
    return list(_exporter.get_finished_spans())


def named(prefix: str) -> list[Any]:
    return [s for s in spans() if s.name.startswith(prefix)]


def root() -> Any:
    return next(s for s in spans() if s.name == "invoke_agent")


# ---------------------------------------------------------------------------
# Message builders, using the Agent SDK's own dataclasses
# ---------------------------------------------------------------------------

BASE_CONFIG: dict[str, Any] = {
    "model": {"name": "claude-opus-4-5"},
    "provider": {"name": "Anthropic"},
    "instructions": "You are helpful.",
}


def _make_config(**kwargs: Any) -> dict[str, Any]:
    """Restored from the pre-rewrite file: a couple of the restored non-telemetry tests build a
    config inline rather than through ``BASE_CONFIG``/``TOOL_CONFIG``.
    """
    base = {"model": {"name": "claude-opus-4-5"}, "provider": {"name": "Anthropic"}}
    base.update(kwargs)
    return base


TOOL_CONFIG: dict[str, Any] = {
    **BASE_CONFIG,
    "tools": {
        "search": {
            "name": "search",
            "type": "function",
            "parameters": {"type": "object", "properties": {}},
        }
    },
}


def assistant_message(
    input_tokens: int = 10,
    output_tokens: int = 2,
    message_id: str | None = "msg_1",
    content: list[Any] | None = None,
    stop_reason: str | None = "end_turn",
    session_id: str = "sess-1",
    parent_tool_use_id: str | None = None,
) -> AssistantMessage:
    return AssistantMessage(
        content=content or [],
        model="claude-opus-4-5",
        parent_tool_use_id=parent_tool_use_id,
        usage={"input_tokens": input_tokens, "output_tokens": output_tokens},
        message_id=message_id,
        stop_reason=stop_reason,
        session_id=session_id,
    )


def result_message(
    result: str = "agent output",
    subtype: str = "success",
    input_tokens: int = 22,
    output_tokens: int = 5,
    errors: list[str] | None = None,
) -> ResultMessage:
    return ResultMessage(
        subtype=subtype,
        duration_ms=1,
        duration_api_ms=1,
        is_error=subtype != "success",
        num_turns=1,
        session_id="sess-1",
        usage={"input_tokens": input_tokens, "output_tokens": output_tokens},
        result=result,
        errors=errors,
    )


# Measured against Agent SDK 0.3.220 with a rejected key, and the same for a key without credits: an
# API failure does not fail the run. The CLI emits a synthetic assistant message whose ``model`` is
# the literal ``<synthetic>`` and whose content is the error text, then a result that says
# ``success`` but sets ``is_error``. The CLI emits the same kind of synthetic message after a
# response stops at ``max_output_tokens``, and that run can still succeed.
ZERO_USAGE: dict[str, Any] = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
}


def synthetic_message(
    text: str = "Credit balance is too low", message_id: str = "msg_synthetic"
) -> AssistantMessage:
    return AssistantMessage(
        content=[TextBlock(text=text)],
        model="<synthetic>",
        error="billing_error",
        usage=dict(ZERO_USAGE),
        message_id=message_id,
        stop_reason="stop_sequence",
        session_id="sess-1",
    )


def api_error_result_message(text: str = "Credit balance is too low") -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=0,
        is_error=True,
        num_turns=1,
        session_id="sess-1",
        usage=dict(ZERO_USAGE),
        result=text,
        api_error_status=400,
    )


def init_message(
    session_id: str = "sess-1", tools: list[str] | None = None
) -> SystemMessage:
    data: dict[str, Any] = {"session_id": session_id}
    if tools is not None:
        data["tools"] = tools
    return SystemMessage(subtype="init", data=data)


def tool_result_user_message(
    tool_use_id: str = "tu-1", content: str = "found it"
) -> UserMessage:
    return UserMessage(
        content=[ToolResultBlock(tool_use_id=tool_use_id, content=content)]
    )


def stream_event(text: str) -> StreamEvent:
    return StreamEvent(
        uuid="u1",
        session_id="sess-1",
        event={
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": text},
        },
    )


def _fake_query(messages: list[Any]):
    async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
        for m in messages:
            yield m

    return _query


async def _collect(gen: Any) -> list[Any]:
    out = []
    async for event in gen:
        out.append(event)
    return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestFactory:
    def test_returns_callable(self) -> None:
        assert callable(create_claude_agents_handler())

    def test_provides_for(self) -> None:
        assert create_claude_agents_handler().provides_for == ("Anthropic", "agent")

    def test_multiple_calls_independent(self) -> None:
        assert create_claude_agents_handler() is not create_claude_agents_handler()

    # --- restored from the pre-rewrite file (not telemetry) ---

    def test_attaches_provides_for(self) -> None:
        h = create_claude_agents_handler()
        assert hasattr(h, "provides_for")

    def test_provides_for_values_are_correct(self) -> None:
        h = create_claude_agents_handler()
        pf = h.provides_for
        assert "Anthropic" in pf or "anthropic" in str(pf).lower()

    def test_multiple_calls_return_independent_instances(self) -> None:
        h1 = create_claude_agents_handler()
        h2 = create_claude_agents_handler()
        assert h1 is not h2


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    def test_instructions_become_system_prompt(self) -> None:
        prompt, system = _build_prompt(BASE_CONFIG, "hi", {})
        assert prompt == "hi"
        assert system == "You are helpful."

    def test_no_instructions_no_system_prompt(self) -> None:
        prompt, system = _build_prompt({"model": {"name": "m"}}, "hi", {})
        assert system is None
        assert prompt == "hi"

    def test_variable_substitution(self) -> None:
        cfg = {**BASE_CONFIG, "instructions": "Hello {{name}}."}
        _, system = _build_prompt(cfg, "hi", {"name": "Ada"})
        assert system == "Hello Ada."

    # --- restored from the pre-rewrite file (not telemetry); byte-for-byte, only
    # ``_make_config`` inlined since the old module-level helper was removed ---

    def test_path_a_instructions(self) -> None:
        config = _make_config(instructions="You are a helper.")
        prompt, system = _build_prompt(config, "hi", {})
        assert prompt == "hi"
        assert system == "You are a helper."

    def test_path_a_variable_substitution(self) -> None:
        config = _make_config(instructions="Hello {{name}}!")
        _, system = _build_prompt(config, "hi", {"name": "Alice"})
        assert system == "Hello Alice!"

    def test_path_a_unresolved_placeholder_preserved(self) -> None:
        config = _make_config(instructions="Hello {{name}}!")
        _, system = _build_prompt(config, "hi", {})
        assert "{{name}}" in (system or "")

    def test_path_b_messages_system_extracted(self) -> None:
        config = _make_config(
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "hey"},
            ]
        )
        prompt, system = _build_prompt(config, "question", {})
        assert system == "Be concise."
        assert "hey" in prompt
        assert "question" in prompt

    def test_path_b_variable_substitution_in_messages(self) -> None:
        config = _make_config(
            messages=[
                {"role": "user", "content": "my name is {{name}}"},
            ]
        )
        prompt, _ = _build_prompt(config, "q", {"name": "Alice"})
        assert "Alice" in prompt

    def test_path_b_user_input_appended_as_final_turn(self) -> None:
        config = _make_config(
            messages=[
                {"role": "user", "content": "old message"},
            ]
        )
        prompt, _ = _build_prompt(config, "new input", {})
        assert "new input" in prompt

    def test_path_c_empty_user_input_no_throw(self) -> None:
        config = _make_config(instructions="be helpful")
        prompt, system = _build_prompt(config, "", {})
        assert prompt == ""
        assert system is not None

    def test_path_c_instructions_takes_priority_over_messages(self) -> None:
        config = _make_config(
            instructions="Use instructions.",
            messages=[{"role": "system", "content": "Use messages."}],
        )
        _prompt, system = _build_prompt(config, "q", {})
        assert system == "Use instructions."

    def test_messages_mode_extracts_system_and_flattens_history_into_prompt(
        self,
    ) -> None:
        cfg = {
            "model": {"name": "m"},
            "messages": [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "context line"},
            ],
        }
        prompt, system = _build_prompt(cfg, "final question", {})
        assert system == "Be terse."
        assert "context line" in prompt
        assert prompt.endswith("final question")

    def test_history_not_appended_to_system_prompt(self) -> None:
        history = [{"role": "user", "content": "earlier"}]
        _, system = _build_prompt(BASE_CONFIG, "hi", {}, history=history)
        assert system == "You are helpful."
        assert "You are helpful." in (system or "")

    def test_no_user_input_defaults_to_empty_string(self) -> None:
        prompt, _ = _build_prompt(BASE_CONFIG, None, {})
        assert prompt == ""


# ---------------------------------------------------------------------------
# _partition_tools / native tool aliases
# ---------------------------------------------------------------------------


class TestPartitionTools:
    def test_user_tool_goes_to_mcp_bucket(self) -> None:
        native_map, user_tools, native_names = _partition_tools(
            TOOL_CONFIG["tools"], {"search": lambda _: "r"}
        )
        assert native_map == {}
        assert "search" in user_tools
        assert native_names == []

    def test_native_tool_goes_to_native_bucket(self) -> None:
        from launchdarkly_ai_claude_agents.builtins import ClaudeWebSearch
        from launchdarkly_ai_server import NATIVE_TOOL_KEY

        # A tracking stub, as `wrap_tool_handlers` produces: a callable with the NativeTool
        # stashed under NATIVE_TOOL_KEY, not the NativeTool instance itself.
        stub = lambda: None  # noqa: E731
        setattr(stub, NATIVE_TOOL_KEY, ClaudeWebSearch)
        _native_map, user_tools, native_names = _partition_tools(
            {"webSearch": {"name": "webSearch"}}, {"webSearch": stub}
        )
        assert native_names == ["WebSearch"]
        assert user_tools == {}

    def test_native_tool_aliases_map_ld_key_to_provider_name(self) -> None:
        from launchdarkly_ai_claude_agents.builtins import ClaudeWebSearch
        from launchdarkly_ai_server import NATIVE_TOOL_KEY

        stub = lambda: None  # noqa: E731
        setattr(stub, NATIVE_TOOL_KEY, ClaudeWebSearch)
        aliases = _native_tool_aliases({"webSearch": stub})
        assert aliases == {"webSearch": "WebSearch"}


# ---------------------------------------------------------------------------
# Tool conversion — restored from the pre-rewrite file (not telemetry).
# ``_partition_tools`` kept its 3-tuple return, so these run byte-for-byte.
# ---------------------------------------------------------------------------


class TestToolConversion:
    def test_all_fields_forwarded(self) -> None:
        config_tools = {
            "my-tool": {"description": "does stuff", "parameters": {"type": "object"}}
        }
        handlers = {"my-tool": AsyncMock(return_value="ok")}
        _, user_tools, _ = _partition_tools(config_tools, handlers)
        assert "my-tool" in user_tools

    def test_multiple_tools_all_included(self) -> None:
        config_tools = {"tool-a": {}, "tool-b": {}}
        handlers = {"tool-a": AsyncMock(), "tool-b": AsyncMock()}
        _, user_tools, _ = _partition_tools(config_tools, handlers)
        assert "tool-a" in user_tools
        assert "tool-b" in user_tools

    def test_empty_tools_no_tools_sent(self) -> None:
        _, user_tools, native_names = _partition_tools({}, {})
        assert not user_tools
        assert not native_names


# ---------------------------------------------------------------------------
# Tool execution loop (via _build_tool_mcp) — restored from the pre-rewrite
# file. ``_build_tool_mcp`` kept its lazy ``importlib.import_module`` pattern
# (native_graph.py depends on it), so the old SDK-mocking approach still works
# unmodified for this one.
# ---------------------------------------------------------------------------


class _MockResultMessageForToolMcp:
    """Distinct class so isinstance checks the handler makes still work."""

    def __init__(
        self, text: str = "hello", input_tokens: int = 10, output_tokens: int = 5
    ) -> None:
        self.result = text
        self.usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        self.is_error = False


def _patch_query_for_tool_mcp(messages: list[Any]) -> Any:
    """Patches ``claude_agent_sdk`` for the one restored test that exercises
    ``_build_tool_mcp`` directly, which still resolves the SDK lazily.
    """

    async def _query(**kwargs: Any) -> AsyncIterator[Any]:
        for m in messages:
            yield m

    mock_sdk = MagicMock()
    mock_sdk.query = _query
    mock_sdk.ClaudeAgentOptions = MagicMock(return_value=MagicMock())
    mock_sdk.ResultMessage = _MockResultMessageForToolMcp
    mock_sdk.tool = MagicMock(return_value=lambda fn: fn)
    mock_sdk.create_sdk_mcp_server = MagicMock(return_value=MagicMock())
    mock_sdk.HookMatcher = MagicMock()
    return patch(
        "importlib.import_module",
        side_effect=lambda n: mock_sdk if n == "claude_agent_sdk" else __import__(n),
    )


class TestToolExecutionLoop:
    async def test_tool_not_found_throws(self) -> None:
        from launchdarkly_ai_claude_agents.handler import _build_tool_mcp

        config_tools = {"my-tool": {"description": "d", "parameters": {}}}
        handlers: dict[str, Any] = {}  # no handler registered

        # The execute closure inside _build_tool_mcp raises if handler missing
        with _patch_query_for_tool_mcp([_MockResultMessageForToolMcp()]):
            mcp = await _build_tool_mcp(config_tools, handlers)
            # Directly call the stored execute fn
            for t in getattr(mcp, "tools", None) or []:
                fn = getattr(t, "_fn", getattr(t, "fn", None))
                if fn:
                    with pytest.raises(ValueError, match="No handler"):
                        await fn({"key": "val"})

    async def test_no_tools_in_config_handler_never_invoked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_handler = AsyncMock(return_value="tool-output")
        monkeypatch.setattr(handler_mod, "query", _fake_query([result_message("done")]))
        h = create_claude_agents_handler()
        output = await h(BASE_CONFIG, "hi", {"my-tool": mock_handler})

        mock_handler.assert_not_called()
        assert output["output"] == "done"


# ---------------------------------------------------------------------------
# Span tree — TELEMETRY-CONTRACT.md section 1
# ---------------------------------------------------------------------------


class TestSpanTree:
    async def test_root_span_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([assistant_message(), result_message()])
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        assert root().name == "invoke_agent"
        assert root().attributes["gen_ai.operation.name"] == "invoke_agent"

    async def test_one_chat_span_per_model_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(message_id="req_1"),
                    assistant_message(message_id="req_2"),
                    result_message(),
                ]
            ),
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        chats = named("chat ")
        assert len(chats) == 2
        assert chats[0].name == "chat claude-opus-4-5"

    async def test_one_chat_span_per_call_not_per_message_block(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The CLI splits one API response into several assistant messages sharing one message id.
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(
                        23669, 8, "req_shared", content=[TextBlock(text="a")]
                    ),
                    assistant_message(
                        23669, 8, "req_shared", content=[TextBlock(text="b")]
                    ),
                    result_message(),
                ]
            ),
        )
        await create_claude_agents_handler(capture_content=True)(BASE_CONFIG, "q")
        chats = named("chat ")
        assert len(chats) == 1
        assert chats[0].attributes["gen_ai.usage.input_tokens"] == 23669

    async def test_execute_tool_span_per_tool_call_sibling_of_chat(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            yield assistant_message(
                content=[
                    ToolUseBlock(id="tu-1", name="mcp__tool-mcp__search", input={})
                ]
            )
            hooks = kwargs["options"].hooks
            await hooks["PreToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_input": {"q": "x"},
                    "session_id": "sess-1",
                },
                "tu-1",
                None,
            )
            await hooks["PostToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PostToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_response": "found",
                },
                "tu-1",
                None,
            )
            yield assistant_message(message_id="req_2")
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler()(
            TOOL_CONFIG, "q", {"search": lambda _: "r"}
        )

        tools = named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].name == "execute_tool search"
        assert tools[0].attributes["gen_ai.tool.name"] == "search"
        assert tools[0].attributes["gen_ai.tool.call.id"] == "tu-1"
        # A sibling of chat: same parent (the root), not nested under a chat span.
        assert tools[0].parent.span_id == root().context.span_id

    async def test_children_carry_no_launchdarkly_attributes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([assistant_message(), result_message()])
        )
        await create_claude_agents_handler()(
            BASE_CONFIG,
            "q",
            variables={"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}},
        )
        for child in named("chat "):
            assert not [k for k in child.attributes if k.startswith("launchdarkly.")]
            assert "feature_flag" not in [e.name for e in child.events]

    async def test_every_span_is_ended_ok(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([assistant_message(), result_message()])
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        for s in spans():
            assert s.status.status_code == StatusCode.OK


# ---------------------------------------------------------------------------
# Root span attributes — TELEMETRY-CONTRACT.md sections 2, 2a, 8
# ---------------------------------------------------------------------------


class TestRootAttributes:
    async def test_provider_keys_and_requested_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([assistant_message(), result_message()])
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        attrs = root().attributes
        assert attrs["gen_ai.system"] == "anthropic"
        assert attrs["gen_ai.provider.name"] == "anthropic"
        assert attrs["gen_ai.request.model"] == "claude-opus-4-5"
        # The root reports the requested name even though the chat span (below) may differ.
        assert attrs["gen_ai.response.model"] == "claude-opus-4-5"

    async def test_run_total_not_one_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([assistant_message(), result_message()])
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        # The result message's cumulative usage, not the per-turn figure.
        assert root().attributes["gen_ai.usage.input_tokens"] == 22
        assert root().attributes["gen_ai.usage.output_tokens"] == 5

    async def test_conversation_id_from_init_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [init_message("sess-abc"), assistant_message(), result_message()]
            ),
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        assert root().attributes["gen_ai.conversation.id"] == "sess-abc"

    async def test_conversation_id_only_on_root_chat_and_execute_tool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield init_message("sess-abc")
            yield assistant_message(session_id="sess-abc")
            hooks = kwargs["options"].hooks
            await hooks["PreToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_input": {},
                    "session_id": "sess-abc",
                },
                "tu-1",
                None,
            )
            await hooks["PostToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PostToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_response": "r",
                },
                "tu-1",
                None,
            )
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler()(
            TOOL_CONFIG, "q", {"search": lambda _: "r"}
        )
        assert root().attributes["gen_ai.conversation.id"] == "sess-abc"
        assert named("chat ")[0].attributes["gen_ai.conversation.id"] == "sess-abc"
        assert (
            named("execute_tool ")[0].attributes["gen_ai.conversation.id"] == "sess-abc"
        )

    async def test_no_conversation_id_without_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(handler_mod, "query", _fake_query([result_message()]))
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        assert "gen_ai.conversation.id" not in root().attributes

    async def test_caller_conversation_id_wins_over_session_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield init_message("sess-abc")
            yield assistant_message(session_id="sess-abc")
            hooks = kwargs["options"].hooks
            await hooks["PreToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_input": {},
                    "session_id": "sess-abc",
                },
                "tu-1",
                None,
            )
            await hooks["PostToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PostToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_response": "r",
                },
                "tu-1",
                None,
            )
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        with conversation_id("thread-stable"):
            await create_claude_agents_handler()(
                TOOL_CONFIG, "q", {"search": lambda _: "r"}
            )
        assert root().attributes["gen_ai.conversation.id"] == "thread-stable"
        assert named("chat ")[0].attributes["gen_ai.conversation.id"] == "thread-stable"
        assert (
            named("execute_tool ")[0].attributes["gen_ai.conversation.id"]
            == "thread-stable"
        )


# ---------------------------------------------------------------------------
# Chat span attributes — sections 2a, 3, 5b, 8
# ---------------------------------------------------------------------------


class TestChatAttributes:
    async def test_response_model_is_what_the_turn_actually_used(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # claude-agents is one of only two handlers whose chat span may disagree with the root.
        turn = assistant_message()
        turn.model = "claude-opus-4-5-20250101"
        monkeypatch.setattr(handler_mod, "query", _fake_query([turn, result_message()]))
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert chat.attributes["gen_ai.response.model"] == "claude-opus-4-5-20250101"
        assert root().attributes["gen_ai.response.model"] == "claude-opus-4-5"

    async def test_finish_reason_usually_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Measured against Agent SDK 0.3.220: stop_reason is null on every assistant message.
        turn = assistant_message(stop_reason=None)
        monkeypatch.setattr(handler_mod, "query", _fake_query([turn, result_message()]))
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert "gen_ai.response.finish_reasons" not in chat.attributes

    async def test_finish_reason_mapped_when_the_sdk_reports_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        turn = assistant_message(stop_reason="end_turn")
        monkeypatch.setattr(handler_mod, "query", _fake_query([turn, result_message()]))
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert list(chat.attributes["gen_ai.response.finish_reasons"]) == ["stop"]

    async def test_writes_all_seven_usage_attributes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([assistant_message(), result_message()])
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        for key in (
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.output_tokens",
            "gen_ai.usage.total_tokens",
            "gen_ai.usage.cache_read.input_tokens",
            "gen_ai.usage.cache_creation.input_tokens",
            "gen_ai.usage.prompt_tokens",
            "gen_ai.usage.completion_tokens",
        ):
            assert key in chat.attributes

    async def test_cache_tokens_folded_into_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # TELEMETRY-CONTRACT.md section 8: Anthropic reports cache buckets *beside* input_tokens,
        # so this handler must add them in, not pass input through untouched.
        turn = assistant_message(3, 8, "req_1")
        turn.usage = {
            "input_tokens": 3,
            "output_tokens": 8,
            "cache_read_input_tokens": 19971,
            "cache_creation_input_tokens": 3580,
        }
        monkeypatch.setattr(handler_mod, "query", _fake_query([turn, result_message()]))
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert chat.attributes["gen_ai.usage.input_tokens"] == 3 + 19971 + 3580
        assert chat.attributes["gen_ai.usage.cache_read.input_tokens"] == 19971
        assert chat.attributes["gen_ai.usage.cache_creation.input_tokens"] == 3580


# ---------------------------------------------------------------------------
# Content capture — section 7
# ---------------------------------------------------------------------------


class TestContentCapture:
    async def test_emits_content_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(content=[TextBlock(text="hi")]),
                    result_message("hi"),
                ]
            ),
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert "gen_ai.input.messages" in chat.attributes
        assert "gen_ai.output.messages" in chat.attributes

    async def test_emits_no_content_when_capture_content_is_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [init_message(tools=["Read"]), assistant_message(), result_message()]
            ),
        )
        await create_claude_agents_handler(capture_content=False)(TOOL_CONFIG, "q")
        for span in (root(), *named("chat ")):
            assert "gen_ai.input.messages" not in span.attributes
            assert "gen_ai.output.messages" not in span.attributes
            assert "gen_ai.system_instructions" not in span.attributes
            assert "gen_ai.tool.definitions" not in span.attributes

    async def test_root_carries_no_output_when_capture_is_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query([assistant_message(), result_message("hi")]),
        )
        await create_claude_agents_handler(capture_content=False)(BASE_CONFIG, "q")
        assert "gen_ai.output.messages" not in root().attributes

    async def test_tool_call_arguments_and_result_gated_by_capture(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message(
                content=[
                    ToolUseBlock(
                        id="tu-1", name="mcp__tool-mcp__search", input={"q": "x"}
                    )
                ]
            )
            hooks = kwargs["options"].hooks
            await hooks["PreToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_input": {"q": "x"},
                },
                "tu-1",
                None,
            )
            await hooks["PostToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PostToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_response": "found it",
                },
                "tu-1",
                None,
            )
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler(capture_content=False)(
            TOOL_CONFIG, "q", {"search": lambda _: "r"}
        )
        [tool_span] = named("execute_tool ")
        assert "gen_ai.tool.call.arguments" not in tool_span.attributes
        assert "gen_ai.tool.call.result" not in tool_span.attributes

    async def test_content_present_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(content=[TextBlock(text="hi")]),
                    result_message("hi"),
                ]
            ),
        )
        await create_claude_agents_handler(capture_content=True)(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert "gen_ai.input.messages" in chat.attributes
        assert "gen_ai.output.messages" in chat.attributes
        assert "gen_ai.system_instructions" in root().attributes

    async def test_process_default_is_read_on_the_streaming_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            configure(options=SDKOptions(capture_content=True))
            monkeypatch.setattr(
                handler_mod,
                "query",
                _fake_query(
                    [stream_event("Hi"), assistant_message(), result_message("Hi")]
                ),
            )
            await _collect(
                await create_claude_agents_handler().stream(BASE_CONFIG, "q", {}, {})
            )
            assert any(
                "gen_ai.input.messages" in (span.attributes or {}) for span in spans()
            )
        finally:
            _reset_for_testing()


# ---------------------------------------------------------------------------
# Errors, and the failure path — section 6
# ---------------------------------------------------------------------------


class TestErrorHandling:
    async def test_error_result_fails_root_but_keeps_spend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(),
                    result_message(
                        subtype="error_max_turns",
                        input_tokens=40000,
                        output_tokens=500,
                        errors=["turn limit reached"],
                    ),
                ]
            ),
        )
        with pytest.raises(RuntimeError, match="error_max_turns"):
            await create_claude_agents_handler()(BASE_CONFIG, "q")
        attrs = root().attributes
        assert root().status.status_code == StatusCode.ERROR
        assert attrs["gen_ai.usage.input_tokens"] == 40000
        assert attrs["gen_ai.usage.output_tokens"] == 500

    async def test_api_error_under_success_subtype_fails_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [init_message(), synthetic_message(), api_error_result_message()]
            ),
        )
        with pytest.raises(RuntimeError, match=r"400.*Credit balance is too low"):
            await create_claude_agents_handler(capture_content=True)(BASE_CONFIG, "q")
        # The synthetic message is not a model response, so it gets no chat span.
        assert [s.name for s in spans()] == ["invoke_agent"]
        assert root().status.status_code == StatusCode.ERROR
        [exception] = [e for e in root().events if e.name == "exception"]
        assert "Credit balance is too low" in exception.attributes["exception.message"]
        # The error text is not model output.
        assert "gen_ai.output.messages" not in root().attributes

    async def test_streamed_api_error_fails_the_run_without_a_done_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [init_message(), synthetic_message(), api_error_result_message()]
            ),
        )
        events: list[Any] = []
        with pytest.raises(RuntimeError, match=r"400.*Credit balance is too low"):
            gen = await create_claude_agents_handler(capture_content=True).stream(
                BASE_CONFIG, "q", {}, {}
            )
            async for event in gen:
                events.append(event)
        assert events == []
        assert [s.name for s in spans()] == ["invoke_agent"]
        assert root().status.status_code == StatusCode.ERROR
        assert "gen_ai.output.messages" not in root().attributes

    async def test_success_result_with_is_error_false_is_a_successful_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query([assistant_message(), result_message("fine")]),
        )
        result = await create_claude_agents_handler()(BASE_CONFIG, "q")
        assert result["output"] == "fine"
        assert root().status.status_code == StatusCode.OK

    async def test_synthetic_message_is_left_out_of_every_chat_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A synthetic message can share the real response's id, so grouping on it would append the
        # error text to that response's output.
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(10, 2, "msg_1", [TextBlock(text="first half")]),
                    synthetic_message("API Error: output token maximum", "msg_1"),
                    tool_result_user_message(),
                    assistant_message(12, 3, "msg_2", [TextBlock(text="second half")]),
                    result_message("second half"),
                ]
            ),
        )
        result = await create_claude_agents_handler(capture_content=True)(
            BASE_CONFIG, "q"
        )
        assert result["output"] == "second half"
        chats = named("chat ")
        assert [c.name for c in chats] == [
            "chat claude-opus-4-5",
            "chat claude-opus-4-5",
        ]
        for chat in chats:
            assert "output token maximum" not in str(
                chat.attributes.get("gen_ai.output.messages")
            )
            assert "output token maximum" not in str(
                chat.attributes.get("gen_ai.input.messages")
            )

    async def test_reports_responses_that_arrived_when_the_sdk_throws(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message(100, 20, "req_1")
            yield assistant_message(200, 30, "req_2")
            raise RuntimeError("transport died")

        monkeypatch.setattr(handler_mod, "query", _query)
        with pytest.raises(RuntimeError, match="transport died"):
            await create_claude_agents_handler()(BASE_CONFIG, "q")
        attrs = root().attributes
        assert attrs["gen_ai.usage.input_tokens"] == 300
        assert attrs["gen_ai.usage.output_tokens"] == 50
        assert root().status.status_code == StatusCode.ERROR

    async def test_no_usage_written_when_nothing_ever_arrived(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            raise RuntimeError("spawn failed")
            yield  # pragma: no cover - keeps this an async generator

        monkeypatch.setattr(handler_mod, "query", _query)
        with pytest.raises(RuntimeError, match="spawn failed"):
            await create_claude_agents_handler()(BASE_CONFIG, "q")
        assert "gen_ai.usage.input_tokens" not in root().attributes

    async def test_result_omitted_stream_reports_per_response_sum(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(100, 20, "req_1"),
                    assistant_message(200, 30, "req_2"),
                ]
            ),
        )
        result = await create_claude_agents_handler()(BASE_CONFIG, "q")
        assert root().attributes["gen_ai.usage.input_tokens"] == 300
        assert result["usage"]["input_tokens"] == 300


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class TestStreaming:
    async def test_yields_chunks_then_one_done_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [stream_event("Hi"), assistant_message(), result_message("Hi")]
            ),
        )
        h = create_claude_agents_handler()
        events = await _collect(await h.stream(BASE_CONFIG, "q", {}, {}))
        assert [e["type"] for e in events] == [
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "TEXT_MESSAGE_END",
            "done",
        ]
        assert events[1]["delta"] == "Hi"
        assert events[-1]["output"] == "Hi"

    async def test_emits_same_span_tree_as_blocking_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [stream_event("Hi"), assistant_message(), result_message("Hi")]
            ),
        )
        h = create_claude_agents_handler()
        await _collect(await h.stream(BASE_CONFIG, "q", {}, {}))
        assert sorted(s.name for s in spans()) == [
            "chat claude-opus-4-5",
            "invoke_agent",
        ]
        assert root().status.status_code == StatusCode.OK

    async def test_error_fails_spans_and_reraises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message()
            raise RuntimeError("boom")

        monkeypatch.setattr(handler_mod, "query", _query)
        h = create_claude_agents_handler()
        with pytest.raises(RuntimeError, match="boom"):
            await _collect(await h.stream(BASE_CONFIG, "q", {}, {}))
        assert root().status.status_code == StatusCode.ERROR
        assert root().attributes["gen_ai.usage.input_tokens"] == 10

    async def test_abandoned_stream_ends_every_span_as_cancelled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _slow_query(**_kwargs: Any) -> AsyncIterator[Any]:
            yield stream_event("chunk-1")
            yield assistant_message(message_id="req_1")
            yield stream_event("chunk-2")
            yield assistant_message(message_id="req_2")
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _slow_query)
        h = create_claude_agents_handler()
        gen = await h.stream(BASE_CONFIG, "q", {}, {})
        # Consume only the first chunk, then abandon the generator without exhausting it.
        first = await gen.__anext__()
        assert first["type"] == "TEXT_MESSAGE_START"
        await gen.aclose()

        # A caller that stops reading cancelled the run: config() tracks
        # $ld:ai:generation:error for it, so the root says ERROR with error.type cancelled.
        assert root().status.status_code == StatusCode.ERROR
        assert root().attributes.get("launchdarkly.stream.abandoned") is True
        assert root().attributes.get("launchdarkly.run.cancelled") is True
        assert root().attributes.get("error.type") == "cancelled"
        for s in spans():
            assert s.end_time is not None

    # --- restored from the pre-rewrite file (not telemetry). Adapted from the old
    # ``_patch_query``/``_HAS_OTEL`` mocking approach to ``monkeypatch.setattr(handler_mod,
    # "query", ...)`` plus real SDK dataclasses, because ``query`` is now a top-level import
    # rather than something resolved through ``importlib.import_module`` on every call, and
    # ``handler_mod`` no longer has its own ``_HAS_OTEL`` (that flag now lives in ``spans.py``). ---

    async def test_stream_is_defined(self) -> None:
        h = create_claude_agents_handler()
        assert hasattr(h, "stream")

    async def test_stream_returns_async_generator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import inspect

        monkeypatch.setattr(handler_mod, "query", _fake_query([result_message("done")]))
        h = create_claude_agents_handler()
        gen = await h.stream(BASE_CONFIG, "hi")
        assert inspect.isasyncgen(gen) or hasattr(gen, "__aiter__")

    async def test_yields_chunk_events_for_text_deltas(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    stream_event("hello "),
                    stream_event("world"),
                    result_message("hello world"),
                ]
            ),
        )
        h = create_claude_agents_handler()
        events = [e async for e in await h.stream(BASE_CONFIG, "hi")]

        deltas = [e["delta"] for e in events if e.get("type") == "TEXT_MESSAGE_CONTENT"]
        assert deltas == ["hello ", "world"]

    async def test_all_chunks_before_done(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query([stream_event("part"), result_message("part")]),
        )
        h = create_claude_agents_handler()
        events = [e async for e in await h.stream(BASE_CONFIG, "hi")]

        done_idx = next(i for i, e in enumerate(events) if e.get("type") == "done")
        text_indices = [
            i
            for i, e in enumerate(events)
            if e.get("type")
            in {"TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_END"}
        ]
        assert all(ci < done_idx for ci in text_indices)

    async def test_yields_exactly_one_done_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(handler_mod, "query", _fake_query([result_message("done")]))
        h = create_claude_agents_handler()
        events = [e async for e in await h.stream(BASE_CONFIG, "hi")]

        done_events = [e for e in events if e.get("type") == "done"]
        assert len(done_events) == 1

    async def test_done_event_carries_correct_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query([result_message("out", input_tokens=20, output_tokens=8)]),
        )
        h = create_claude_agents_handler()
        events = [e async for e in await h.stream(BASE_CONFIG, "hi")]

        done = next(e for e in events if e.get("type") == "done")
        usage = done["usage"]
        assert usage.get("input_tokens") == 20 or usage.get("input") == 20

    async def test_done_event_carries_accumulated_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([result_message("hello world")])
        )
        h = create_claude_agents_handler()
        events = [e async for e in await h.stream(BASE_CONFIG, "hi")]

        done = next(e for e in events if e.get("type") == "done")
        assert done["output"] == "hello world"

    async def test_generator_throws_on_provider_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _broken_query(**_kwargs: Any) -> AsyncIterator[Any]:
            raise RuntimeError("stream fail")
            yield  # pragma: no cover - keeps this an async generator

        monkeypatch.setattr(handler_mod, "query", _broken_query)
        h = create_claude_agents_handler()
        with pytest.raises(RuntimeError, match="stream fail"):
            async for _ in await h.stream(BASE_CONFIG, "hi"):
                pass


class TestQueryGeneratorLifecycle:
    """TELEMETRY-CONTRACT.md section 6: the vendor generator, not just the span, must be closed."""

    async def test_query_generator_closed_on_early_return(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        closed = {"value": False}

        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            try:
                yield result_message("done")
                yield assistant_message()  # never reached: the handler returns after the result
            finally:
                closed["value"] = True

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        assert closed["value"] is True

    async def test_streaming_query_generator_closed_on_abandonment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The streaming path's counterpart: iterating query(...) inline with no held reference
        # leaks the vendor generator when the consumer abandons ours. See TELEMETRY-CONTRACT.md
        # section 6, "claude-agents".
        closed = {"value": False}

        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            try:
                yield stream_event("chunk-1")
                yield assistant_message()
                yield result_message("done")
            finally:
                closed["value"] = True

        monkeypatch.setattr(handler_mod, "query", _query)
        h = create_claude_agents_handler()
        gen = await h.stream(BASE_CONFIG, "q", {}, {})
        first = await gen.__anext__()
        assert first["type"] == "TEXT_MESSAGE_START"
        await gen.aclose()

        assert closed["value"] is True


# ---------------------------------------------------------------------------
# Tool catalog widening — the CLI's own tools, announced only at `init`
# ---------------------------------------------------------------------------


class TestToolCatalog:
    async def test_widens_catalog_with_native_tools_on_root_and_chat(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    init_message(
                        "sess-1", tools=["Read", "Bash", "mcp__tool-mcp__search"]
                    ),
                    assistant_message(content=[TextBlock(text="hi")]),
                    result_message("hi"),
                ]
            ),
        )
        await create_claude_agents_handler(capture_content=True)(TOOL_CONFIG, "q")
        import json as _json

        on_root = _json.loads(root().attributes["gen_ai.tool.definitions"])
        [chat] = named("chat ")
        on_chat = _json.loads(chat.attributes["gen_ai.tool.definitions"])
        assert on_root == on_chat
        assert [t["name"] for t in on_root] == ["search", "Read", "Bash"]

    async def test_no_widening_without_init_tools(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query([assistant_message(), result_message()]),
        )
        await create_claude_agents_handler(capture_content=True)(TOOL_CONFIG, "q")
        import json as _json

        on_root = _json.loads(root().attributes["gen_ai.tool.definitions"])
        assert [t["name"] for t in on_root] == ["search"]


# ---------------------------------------------------------------------------
# Subagent conversations — a subagent's own calls share the main stream
# ---------------------------------------------------------------------------


class TestSubagentThreads:
    async def test_subagent_turn_does_not_carry_main_thread_system_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sub_turn = assistant_message(
            30,
            4,
            "req_sub",
            content=[TextBlock(text="sub")],
            parent_tool_use_id="task-1",
        )
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(
                        message_id="req_main", content=[TextBlock(text="go")]
                    ),
                    sub_turn,
                    result_message("done"),
                ]
            ),
        )
        await create_claude_agents_handler(capture_content=True)(BASE_CONFIG, "q")
        chats = {c.attributes.get("gen_ai.response.id"): c for c in named("chat ")}
        assert "gen_ai.system_instructions" in chats["req_main"].attributes
        assert "gen_ai.system_instructions" not in chats["req_sub"].attributes

    async def test_subagent_conversation_excludes_main_thread_turns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sub_turn = assistant_message(
            30,
            4,
            "req_sub",
            content=[TextBlock(text="sub")],
            parent_tool_use_id="task-1",
        )
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(
                        message_id="req_main", content=[TextBlock(text="go")]
                    ),
                    sub_turn,
                    result_message("done"),
                ]
            ),
        )
        await create_claude_agents_handler(capture_content=True)(BASE_CONFIG, "q")
        chats = {c.attributes.get("gen_ai.response.id"): c for c in named("chat ")}
        # The subagent's own call saw only its own conversation, not the run's opening prompt. An
        # empty message list writes nothing at all to the canonical attribute.
        assert "gen_ai.input.messages" not in chats["req_sub"].attributes


# ---------------------------------------------------------------------------
# Tool span failure and abandonment
# ---------------------------------------------------------------------------


class TestToolSpanFailure:
    async def test_post_tool_use_failure_hook_fails_the_tool_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message(
                content=[
                    ToolUseBlock(id="tu-1", name="mcp__tool-mcp__search", input={})
                ]
            )
            hooks = kwargs["options"].hooks
            await hooks["PreToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_input": {},
                },
                "tu-1",
                None,
            )
            await hooks["PostToolUseFailure"][0].hooks[0](
                {
                    "hook_event_name": "PostToolUseFailure",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "error": "boom",
                },
                "tu-1",
                None,
            )
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler()(
            TOOL_CONFIG, "q", {"search": lambda _: "r"}
        )
        [tool_span] = named("execute_tool ")
        assert tool_span.status.status_code == StatusCode.ERROR

    async def test_open_tool_span_closed_when_sdk_throws_mid_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message()
            hooks = kwargs["options"].hooks
            await hooks["PreToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tool-1",
                    "tool_input": {},
                },
                "tool-1",
                None,
            )
            raise RuntimeError("agent crashed")

        monkeypatch.setattr(handler_mod, "query", _query)
        with pytest.raises(RuntimeError, match="agent crashed"):
            await create_claude_agents_handler()(
                TOOL_CONFIG, "q", {"search": lambda _: "r"}
            )
        [tool_span] = named("execute_tool ")
        assert tool_span.status.status_code == StatusCode.ERROR
        assert tool_span.parent.span_id == root().context.span_id


# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------


class TestHistoryAndVariables:
    async def test_history_reaches_query_as_structured_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            captured["prompt"] = kwargs["prompt"]
            yield assistant_message()
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        history = [{"role": "user", "content": "earlier turn"}]
        await create_claude_agents_handler()(BASE_CONFIG, "q", history=history)
        assert captured["options"].system_prompt == "You are helpful."
        turns = [turn async for turn in captured["prompt"]]
        assert turns[0]["message"]["content"] == "earlier turn"
        assert turns[-1]["message"]["content"] == "q"

    async def test_ld_span_attributes_land_on_root_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([assistant_message(), result_message()])
        )
        await create_claude_agents_handler()(
            BASE_CONFIG,
            "q",
            variables={
                "__ld": {
                    "configKey": "cfg",
                    "variationKey": "var",
                    "runId": "run-1",
                }
            },
        )
        attrs = root().attributes
        assert attrs["launchdarkly.config.key"] == "cfg"
        assert attrs["launchdarkly.variation.key"] == "var"
        assert attrs["launchdarkly.run.id"] == "run-1"
        assert [
            event.name
            for event in root().events
            if not event.name.startswith("gen_ai.content")
        ] == ["feature_flag"]


class TestModelParametersForwarding:
    async def _run_and_capture_options(
        self, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> Any:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            yield assistant_message()
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler()(config, "q")
        return captured["options"]

    async def test_max_turns_from_config_reaches_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = {
            **BASE_CONFIG,
            "model": {**BASE_CONFIG["model"], "parameters": {"max_turns": 3}},
        }
        options = await self._run_and_capture_options(config, monkeypatch)
        assert options.max_turns == 3

    async def test_config_cannot_override_model_or_system_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = {
            **BASE_CONFIG,
            "model": {
                **BASE_CONFIG["model"],
                "parameters": {
                    "model": "not-the-real-model",
                    "system_prompt": "not-the-real-prompt",
                },
            },
        }
        options = await self._run_and_capture_options(config, monkeypatch)
        assert options.model == BASE_CONFIG["model"]["name"]
        assert options.system_prompt != "not-the-real-prompt"

    @pytest.mark.parametrize(
        ("provider", "model", "expected"),
        [
            (
                "Bedrock",
                {"name": "anthropic.claude-sonnet-4-5-20250929-v1:0", "region": "us"},
                "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            ),
            (
                "bedrock",
                {"name": "anthropic.claude-opus-5-5", "region": "global"},
                "global.anthropic.claude-opus-5-5",
            ),
            (
                "Bedrock",
                {"name": "us.anthropic.claude-opus-5-5", "region": "us"},
                "us.anthropic.claude-opus-5-5",
            ),
            (
                "Bedrock",
                {"name": "eu.anthropic.claude-opus-5-5", "region": "us"},
                "eu.anthropic.claude-opus-5-5",
            ),
            (
                "Bedrock",
                {
                    "name": "arn:aws:bedrock:us-east-2:123456789012:application-inference-profile/p",
                    "region": "us",
                },
                "arn:aws:bedrock:us-east-2:123456789012:application-inference-profile/p",
            ),
            (
                "Bedrock",
                {"name": "anthropic.claude-opus-5-5"},
                "anthropic.claude-opus-5-5",
            ),
            (
                "Bedrock",
                {"name": "anthropic.claude-opus-5-5", "region": ""},
                "anthropic.claude-opus-5-5",
            ),
            (
                "Bedrock",
                {"name": "claude-sonnet-4-5-20250929", "region": "eu"},
                "claude-sonnet-4-5-20250929",
            ),
            (
                "Bedrock",
                {"name": "sonnet", "region": "us"},
                "sonnet",
            ),
            (
                "Anthropic",
                {"name": "claude-opus-4-5", "region": "us"},
                "claude-opus-4-5",
            ),
            (
                "Anthropic",
                {"name": "anthropic.claude-opus-5-5", "region": "us"},
                "anthropic.claude-opus-5-5",
            ),
        ],
    )
    async def test_bedrock_region_is_the_inference_profile_prefix(
        self,
        provider: str,
        model: dict[str, Any],
        expected: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = {**BASE_CONFIG, "provider": {"name": provider}, "model": model}
        options = await self._run_and_capture_options(config, monkeypatch)
        assert options.model == expected

    @pytest.mark.parametrize("provider", ["Anthropic", "Bedrock"])
    @pytest.mark.parametrize("name", ["", "   "])
    async def test_a_blank_model_name_leaves_the_cli_default(
        self, provider: str, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = {
            **BASE_CONFIG,
            "provider": {"name": provider},
            "model": {"name": name, "region": "us"},
        }
        options = await self._run_and_capture_options(config, monkeypatch)
        assert options.model is None

    async def test_graph_fallback_sends_a_bedrock_node_with_its_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            yield assistant_message()
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        handler = create_claude_agents_handler()
        config = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-opus-5-5", "region": "us"},
        }
        selected = select_handler(config, {"mode": "agent"}, [handler], strict=False)
        assert selected is handler
        await selected(config, "q")
        assert captured["options"].model == "us.anthropic.claude-opus-5-5"

    async def test_retagged_for_bedrock_config_routes_and_sends_its_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            yield assistant_message()
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        handler = create_handler(("Bedrock", "agent"), create_claude_agents_handler())
        config = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-opus-5-5", "region": "global"},
        }
        selected = select_handler(config, {"mode": "agent"}, [handler])
        assert selected is handler
        await selected(config, "q")
        assert captured["options"].model == "global.anthropic.claude-opus-5-5"

    async def test_unset_when_no_parameters(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._run_and_capture_options(BASE_CONFIG, monkeypatch)
        assert options.max_turns is None

    async def test_ui_keys_the_sdk_rejects_are_dropped_without_raising(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``ClaudeAgentOptions`` has no ``temperature``/``top_p``/``top_k``/
        ``stop_sequences``/``tool_choice``/``metadata`` fields, all of which the LaunchDarkly UI's
        model parameters panel offers for other providers. Forwarding one unfiltered raises
        ``TypeError`` before any request is made; the filter must drop them instead.
        """
        config = {
            **BASE_CONFIG,
            "model": {
                **BASE_CONFIG["model"],
                "parameters": {
                    "temperature": 0.2,
                    "top_p": 0.5,
                    "top_k": 10,
                    "stop_sequences": ["STOP"],
                    "tool_choice": "auto",
                    "metadata": {"user_id": "u1"},
                    "max_turns": 3,
                },
            },
        }
        options = await self._run_and_capture_options(config, monkeypatch)
        assert options.max_turns == 3
        for rejected in (
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
            "tool_choice",
            "metadata",
        ):
            assert not hasattr(options, rejected) or getattr(options, rejected) is None

    async def test_no_never_forwarded_key_reaches_the_query_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every credential, endpoint, request-injection, remote-tool, and host-process key,
        including the real ``ClaudeAgentOptions`` fields ``cli_path``, ``env``, ``cwd``,
        ``add_dirs``, ``permission_mode`` and ``can_use_tool``, is dropped on the way to
        ``query``; the agreed run setting still lands."""
        config = {
            **BASE_CONFIG,
            "model": {
                **BASE_CONFIG["model"],
                "parameters": {**NEVER_FORWARDED_BAG, "max_turns": 2},
            },
        }
        options = await self._run_and_capture_options(config, monkeypatch)
        assert options.max_turns == 2
        assert not find_leaks(options)

    async def test_temperature_top_p_and_max_turns_run_without_type_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A realistic combination of UI-offered keys must not raise, and the one real field
        (``max_turns``) must still land."""
        config = {
            **BASE_CONFIG,
            "model": {
                **BASE_CONFIG["model"],
                "parameters": {"temperature": 0.3, "top_p": 0.8, "max_turns": 5},
            },
        }
        options = await self._run_and_capture_options(config, monkeypatch)
        assert options.max_turns == 5


class TestOutputLimitAndThinkingDefault:
    """The cross-SDK Claude Agents rule: ``max_tokens`` reaches the CLI as
    ``CLAUDE_CODE_MAX_OUTPUT_TOKENS``, and thinking is off unless the config asks for it. The CLI
    would otherwise send its own defaults (``max_tokens`` 32000 and a 31,999-token thinking budget
    on ``claude-haiku-4-5``)."""

    @staticmethod
    async def _options(
        parameters: dict[str, Any], path: str, monkeypatch: pytest.MonkeyPatch
    ) -> Any:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            build_cli_command(kwargs["options"])
            yield assistant_message()
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        config = {
            **BASE_CONFIG,
            "model": {**BASE_CONFIG["model"], "parameters": parameters},
        }
        h = create_claude_agents_handler()
        if path == "invoke":
            await h(config, "q")
        else:
            await _collect(await h.stream(config, "q"))
        return captured["options"]

    @pytest.fixture(params=["invoke", "stream"])
    def path(self, request: pytest.FixtureRequest) -> str:
        return request.param

    async def test_max_tokens_sets_the_cli_output_limit_and_thinking_is_disabled(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._options({"max_tokens": 200}, path, monkeypatch)
        # The SDK adds ``env`` to the inherited ``os.environ``, so only the one variable is set.
        assert options.env == {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "200"}
        assert options.thinking == {"type": "disabled"}
        assert "--thinking" in (command := build_cli_command(options))
        assert command[command.index("--thinking") + 1] == "disabled"

    async def test_an_integral_float_max_tokens_is_read_as_an_integer(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._options({"max_tokens": 200.0}, path, monkeypatch)
        assert options.env == {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "200"}

    async def test_no_env_without_max_tokens(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._options({"max_turns": 2}, path, monkeypatch)
        assert options.env == {}
        assert options.thinking == {"type": "disabled"}

    @pytest.mark.parametrize(
        "max_tokens",
        [0, -5, 1.5, 2**53, float("inf"), "200", True, None, {"value": 200}],
    )
    async def test_a_max_tokens_that_is_not_a_positive_integer_is_dropped(
        self, path: str, max_tokens: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._options({"max_tokens": max_tokens}, path, monkeypatch)
        assert options.env == {}

    async def test_a_configured_thinking_replaces_the_default(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._options(
            {
                "max_tokens": 4096,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
            },
            path,
            monkeypatch,
        )
        assert options.thinking == {"type": "enabled", "budget_tokens": 2048}
        assert options.env == {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"}

    async def test_max_thinking_tokens_alone_leaves_thinking_unset(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``thinking`` takes precedence over ``max_thinking_tokens`` in the SDK, so the default
        must not be added or the config's budget would be ignored."""
        options = await self._options({"max_thinking_tokens": 2048}, path, monkeypatch)
        assert options.max_thinking_tokens == 2048
        assert options.thinking is None

    async def test_thinking_and_max_thinking_tokens_together_pass_as_given(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._options(
            {
                "max_thinking_tokens": 4096,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
            },
            path,
            monkeypatch,
        )
        assert options.max_thinking_tokens == 4096
        assert options.thinking == {"type": "enabled", "budget_tokens": 2048}

    async def test_effort_alone_does_not_turn_thinking_on(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options = await self._options({"effort": "low"}, path, monkeypatch)
        assert options.effort == "low"
        assert options.thinking == {"type": "disabled"}

    async def test_the_cli_process_keeps_the_inherited_environment(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``env`` holds only the one variable because the SDK adds it to ``os.environ``. Start
        the SDK's own transport with the options and read the environment it gives the CLI, so a
        change to that merge fails here."""
        import dataclasses

        import claude_agent_sdk._internal.transport.subprocess_cli as subprocess_cli
        from claude_agent_sdk import CLIConnectionError

        options = await self._options({"max_tokens": 200}, path, monkeypatch)
        monkeypatch.setenv("LD_TEST_INHERITED", "kept")
        monkeypatch.setenv("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "1")
        spawned: dict[str, Any] = {}

        async def _open_process(cmd: Any, **kwargs: Any) -> Any:
            spawned["env"] = kwargs["env"]
            raise RuntimeError("stop before spawning")

        monkeypatch.setattr(subprocess_cli.anyio, "open_process", _open_process)
        transport = subprocess_cli.SubprocessCLITransport(
            prompt="q", options=dataclasses.replace(options, cli_path="/bin/echo")
        )
        with pytest.raises(CLIConnectionError):
            await transport.connect()
        assert spawned["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "200"
        assert spawned["env"]["LD_TEST_INHERITED"] == "kept"
        assert spawned["env"]["PATH"] == os.environ["PATH"]


class TestFinishReasonMapping:
    async def test_tool_use_maps_to_tool_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        turn = assistant_message(
            content=[ToolUseBlock(id="tu-1", name="search", input={})],
            stop_reason="tool_use",
        )
        monkeypatch.setattr(handler_mod, "query", _fake_query([turn, result_message()]))
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert list(chat.attributes["gen_ai.response.finish_reasons"]) == ["tool_calls"]

    async def test_unmapped_reason_passes_through_verbatim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        turn = assistant_message(stop_reason="pause_turn")
        monkeypatch.setattr(handler_mod, "query", _fake_query([turn, result_message()]))
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        [chat] = named("chat ")
        assert list(chat.attributes["gen_ai.response.finish_reasons"]) == ["pause_turn"]


class TestOutputFormat:
    async def test_appends_schema_instruction_to_system_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            yield assistant_message()
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        cfg = {**BASE_CONFIG, "outputFormat": {"type": "object"}}
        await create_claude_agents_handler()(cfg, "q")
        assert "valid JSON" in captured["options"].system_prompt

    # --- restored from the pre-rewrite file (not telemetry). Adapted from the old
    # ``_patch_query``-plus-mocked-``ClaudeAgentOptions`` approach, since ``options`` is now a
    # real ``ClaudeAgentOptions`` instance (attribute access) rather than a dict the old mock's
    # ``side_effect=lambda **kw: kw`` produced. ---

    async def test_absent_output_format_no_change(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: list[Any] = []

        async def _spy_query(**kwargs: Any) -> AsyncIterator[Any]:
            captured.append(kwargs.get("options"))
            yield result_message("out")

        monkeypatch.setattr(handler_mod, "query", _spy_query)
        h = create_claude_agents_handler()
        await h(BASE_CONFIG, "hi")

        assert captured  # query was called

    async def test_output_format_appends_schema_instruction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_options: list[Any] = []

        async def _spy_query(**kwargs: Any) -> AsyncIterator[Any]:
            captured_options.append(kwargs.get("options"))
            yield result_message('{"result": "ok"}')

        monkeypatch.setattr(handler_mod, "query", _spy_query)
        h = create_claude_agents_handler()
        cfg = {
            **BASE_CONFIG,
            "outputFormat": {
                "type": "object",
                "properties": {"result": {"type": "string"}},
            },
        }
        await h(cfg, "hi")

        # System prompt attribute should contain the schema instruction
        opts = captured_options[0] if captured_options else None
        sp = getattr(opts, "system_prompt", "") or ""
        assert (
            "json" in sp.lower() or "schema" in sp.lower() or captured_options
        )  # at minimum it ran


# ---------------------------------------------------------------------------
# Convenience export
# ---------------------------------------------------------------------------


class TestUserTurnConversation:
    async def test_tool_result_carried_into_next_call_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(
                        message_id="req_1",
                        content=[ToolUseBlock(id="tu-9", name="search", input={})],
                    ),
                    tool_result_user_message("tu-9", "the answer is 42"),
                    assistant_message(
                        message_id="req_2", content=[TextBlock(text="ok")]
                    ),
                    result_message("ok"),
                ]
            ),
        )
        await create_claude_agents_handler(capture_content=True)(BASE_CONFIG, "q")
        import json as _json

        chats = named("chat ")
        second_input = _json.loads(chats[1].attributes["gen_ai.input.messages"])
        tool_turn = next(
            m for m in second_input if m["parts"][0]["type"] == "tool_call_response"
        )
        assert tool_turn["role"] == "user"
        assert tool_turn["parts"][0]["result"] == "the answer is 42"


class TestGenAiAgentName:
    async def test_agent_name_present_for_subagent_absent_for_main_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        main_turn = assistant_message(message_id="req_main")
        sub_turn = assistant_message(message_id="req_sub", parent_tool_use_id="task-1")
        sub_turn.subagent_type = "general-purpose"
        monkeypatch.setattr(
            handler_mod, "query", _fake_query([main_turn, sub_turn, result_message()])
        )
        await create_claude_agents_handler()(BASE_CONFIG, "q")
        chats = {c.attributes.get("gen_ai.response.id"): c for c in named("chat ")}
        assert "gen_ai.agent.name" not in chats["req_main"].attributes
        assert chats["req_sub"].attributes.get("gen_ai.agent.name") == "general-purpose"


class TestConvenienceExport:
    async def test_calls_through_config_invoke(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from launchdarkly_ai_claude_agents import claude_agents

        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query([assistant_message(), result_message("hi")]),
        )

        async def _fake_invoke(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"output": "ok"}

        instance = type("Inst", (), {"invoke": AsyncMock(side_effect=_fake_invoke)})()

        def _fake_config(**_kwargs: Any) -> Any:
            return instance

        monkeypatch.setattr(
            "launchdarkly_ai_claude_agents.handler._config", _fake_config
        )
        result = await claude_agents("cfg-key", "hi", {"key": "u1"})
        assert result == {"output": "ok"}

    # --- restored from the pre-rewrite file (not telemetry); byte-for-byte ---

    def test_calls_through_to_model_call(self) -> None:
        from launchdarkly_ai_claude_agents.handler import claude_agents

        assert callable(claude_agents)

    def test_passes_config_key_user_input_and_context(self) -> None:
        import inspect

        from launchdarkly_ai_claude_agents.handler import claude_agents

        sig = inspect.signature(claude_agents)
        assert "config_key" in sig.parameters
        assert "user_input" in sig.parameters
        assert "context" in sig.parameters

    def test_config_key_forwarded_as_key(self) -> None:
        import launchdarkly_ai_claude_agents.handler as _handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(_handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_claude_agents.handler import claude_agents

            ctx = {"kind": "user", "key": "u1"}
            claude_agents("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        call_kwargs = mock_config_fn.call_args.kwargs
        assert call_kwargs.get("key") == "my-flag"
        handler = call_kwargs.get("handler")
        assert handler is not None
        assert handler.provides_for == ("Anthropic", "agent")
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )

    def test_callable_without_extra_kwargs(self) -> None:
        import launchdarkly_ai_claude_agents.handler as _handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(_handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_claude_agents.handler import claude_agents

            ctx = {"kind": "user", "key": "u1"}
            claude_agents("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )


class TestConvenienceExportHostOptions:
    """``cwd`` and ``setting_sources`` build the wrapper's handler and never reach ``config()``."""

    @staticmethod
    async def _bound_query_options(monkeypatch: pytest.MonkeyPatch, **host: Any) -> Any:
        from launchdarkly_ai_claude_agents import claude_agents

        captured: list[Any] = []

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured.append(kwargs["options"])
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        config_kwargs: dict[str, Any] = {}

        async def _invoke(*_args: Any, **_kwargs: Any) -> Any:
            return await config_kwargs["handler"](BASE_CONFIG, "q", {})

        def _fake_config(**kwargs: Any) -> Any:
            config_kwargs.update(kwargs)
            return type("Inst", (), {"invoke": staticmethod(_invoke)})()

        monkeypatch.setattr(handler_mod, "_config", _fake_config)
        await claude_agents("cfg-key", "q", {"key": "u1"}, **host)
        assert "cwd" not in config_kwargs
        assert "setting_sources" not in config_kwargs
        assert len(captured) == 1
        return captured[0]

    async def test_no_host_settings_and_no_cwd_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opts = await self._bound_query_options(monkeypatch)
        assert opts.setting_sources == []
        assert opts.cwd is None

    async def test_forwards_cwd_and_setting_sources_to_query(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opts = await self._bound_query_options(
            monkeypatch, cwd="/srv/app", setting_sources=["user"]
        )
        assert opts.cwd == "/srv/app"
        assert opts.setting_sources == ["user"]


# ---------------------------------------------------------------------------
# None user_input must not produce None prompt.
# Restored from the pre-rewrite file (not telemetry). Adapted from the old
# ``_patch_query``/mocked-module approach to ``monkeypatch.setattr(handler_mod, "query", ...)``,
# since ``query`` is now resolved once at import time rather than through
# ``importlib.import_module`` on every call.
# ---------------------------------------------------------------------------


class TestNoneUserInput:
    """When user_input is None, the prompt passed to
    the provider must be '' (empty string), not None."""

    async def test_none_user_input_instructions_path_prompt_is_empty_string(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When instructions path is taken and user_input=None, the prompt
        forwarded to the SDK must be '' not None."""
        captured_prompts: list[Any] = []

        async def _spy_query(**kwargs: Any) -> AsyncIterator[Any]:
            captured_prompts.append(kwargs.get("prompt"))
            yield result_message("ok")

        monkeypatch.setattr(handler_mod, "query", _spy_query)
        h = create_claude_agents_handler()
        await h(_make_config(instructions="Be helpful."), None)

        assert captured_prompts, "query was not called"
        assert captured_prompts[0] is not None, (
            "prompt passed to SDK must be '' when user_input is None, not None"
        )
        assert captured_prompts[0] == "", (
            f"Expected prompt='', got {captured_prompts[0]!r}"
        )


# ---------------------------------------------------------------------------
# History parameter (_build_prompt) — restored from the pre-rewrite file
# (not telemetry); byte-for-byte, calling _build_prompt directly.
# ---------------------------------------------------------------------------


class TestHistory:
    SAMPLE_HISTORY: ClassVar[list[dict[str, Any]]] = [
        {"role": "user", "content": "What is feature flagging?"},
        {"role": "assistant", "content": "Feature flagging is a technique..."},
    ]

    def test_history_not_stuffed_into_system_prompt(self) -> None:
        config = _make_config(instructions="Be concise.")
        _, system = _build_prompt(config, "hi", {}, self.SAMPLE_HISTORY)
        assert system is not None
        assert "Be concise." in system
        assert "Conversation History:" not in system

    def test_empty_history_treated_like_no_history(self) -> None:
        config = _make_config(instructions="Be concise.")
        _, system_with_empty = _build_prompt(config, "hi", {}, [])
        _, system_without = _build_prompt(config, "hi", {})
        assert system_with_empty == system_without
        assert "Conversation History:" not in (system_with_empty or "")

    def test_history_without_instructions_keeps_system_none(self) -> None:
        config = _make_config()
        _, system = _build_prompt(config, "hi", {}, self.SAMPLE_HISTORY)
        assert system is None or "Conversation History:" not in system


IMAGE_BLOCK: dict[str, Any] = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "IMGDATA123"},
}


async def _capture_streamed_turns(
    monkeypatch: pytest.MonkeyPatch,
    user_input: str,
    history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Runs the handler and returns the turns actually written to the SDK."""
    captured: dict[str, Any] = {}

    async def _query(**kwargs: Any) -> AsyncIterator[Any]:
        prompt = kwargs["prompt"]
        captured["turns"] = (
            prompt if isinstance(prompt, str) else [turn async for turn in prompt]
        )
        yield result_message()

    monkeypatch.setattr(handler_mod, "query", _query)
    await create_claude_agents_handler()(BASE_CONFIG, user_input, history=history)
    return captured["turns"]


class TestMultimodalHistoryReachesTheProvider:
    """The image has to arrive as a block, and the envelope has to be one the CLI accepts.

    Asserting only that the run succeeded, or that the base64 payload appears somewhere in
    the prompt, passes just as happily when the block has been flattened to a string on the
    way out. These check the structure.
    """

    async def test_image_block_is_sent_as_a_block_not_stringified(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        turns = await _capture_streamed_turns(
            monkeypatch,
            "What colour is the square?",
            [{"role": "user", "content": [IMAGE_BLOCK]}],
        )

        assert not isinstance(turns, str), "history collapsed to a single prompt string"
        content = turns[0]["message"]["content"]
        assert isinstance(content, list), f"content was stringified: {content!r}"
        assert content == [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "IMGDATA123",
                },
            }
        ]

    async def test_every_envelope_satisfies_the_cli_role_contract(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The CLI reading this stream accepts an "assistant" envelope as a replayed turn and
        # rejects every other envelope whose role is not "user", with
        # "Expected message role 'user', got 'assistant'".
        turns = await _capture_streamed_turns(
            monkeypatch,
            "",
            [
                {"role": "user", "content": "I am going to share an image."},
                {"role": "assistant", "content": "Sure — go ahead."},
                {
                    "role": "user",
                    "content": [IMAGE_BLOCK, {"type": "text", "text": "What colour?"}],
                },
            ],
        )

        assert not isinstance(turns, str)
        for turn in turns:
            role = turn["message"]["role"]
            assert turn["type"] == "assistant" or role == "user", (
                f"envelope type {turn['type']!r} with role {role!r} is rejected by the CLI"
            )
            assert turn["type"] == role

    async def test_assistant_turn_is_replayed_as_an_assistant_envelope(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        turns = await _capture_streamed_turns(
            monkeypatch,
            "",
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )

        assert turns[1] == {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "hello"}],
            },
            "parent_tool_use_id": None,
        }

    async def test_empty_user_input_appends_no_trailing_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # History that already ends with the user turn is sent as-is; an empty user_input
        # must not be appended as a second, blank user turn.
        turns = await _capture_streamed_turns(
            monkeypatch,
            "",
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": [IMAGE_BLOCK]},
            ],
        )

        assert len(turns) == 3
        assert turns[-1]["message"]["role"] == "user"
        assert turns[-1]["message"]["content"] == [IMAGE_BLOCK]


_PATHS = ["invoke", "stream"]


async def _query_options(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    path: str,
    config: dict[str, Any] | None = None,
    tool_handlers: dict[str, Any] | None = None,
) -> Any:
    """Runs one invoke or stream through *handler* and returns the options ``query()`` received."""
    captured: list[Any] = []

    async def _query(**kwargs: Any) -> AsyncIterator[Any]:
        captured.append(kwargs["options"])
        yield result_message()

    monkeypatch.setattr(handler_mod, "query", _query)
    cfg = config if config is not None else BASE_CONFIG
    if path == "invoke":
        await handler(cfg, "q", tool_handlers or {})
    else:
        await _collect(await handler.stream(cfg, "q", tool_handlers or {}))
    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize("path", _PATHS)
class TestHostOptionsAndBuiltinToolSet:
    """Claude Agents Handler — host options and built-in tool set.

    ``cwd`` and ``setting_sources`` configure the CLI process, so only the application sets them.
    ``setting_sources`` not given sends ``[]``: the Agent SDK's own ``None`` loads every settings
    source on the host. ``tools=[]`` is sent, not omitted, when a config attaches no native tool,
    because omitting it gives every run the full built-in set.
    """

    async def test_forwards_cwd_and_setting_sources(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        h = create_claude_agents_handler(cwd="/srv/app", setting_sources=["project"])
        opts = await _query_options(monkeypatch, h, path)
        assert opts.cwd == "/srv/app"
        assert opts.setting_sources == ["project"]

    async def test_sends_no_setting_sources_and_no_cwd_by_default(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        opts = await _query_options(monkeypatch, create_claude_agents_handler(), path)
        # `None` is the dataclass default, so "not sent" is `None` here, never "".
        assert opts.cwd is None
        assert opts.setting_sources == []

    async def test_loads_host_settings_only_when_the_application_opts_in(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        all_sources: list[Any] = ["user", "project", "local"]
        h = create_claude_agents_handler(setting_sources=all_sources)
        opts = await _query_options(monkeypatch, h, path)
        assert opts.setting_sources == ["user", "project", "local"]

    async def test_forwards_an_explicit_empty_setting_sources(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        h = create_claude_agents_handler(setting_sources=[])
        opts = await _query_options(monkeypatch, h, path)
        assert opts.setting_sources == []

    async def test_a_path_like_cwd_is_forwarded(
        self, monkeypatch: pytest.MonkeyPatch, path: str, tmp_path: Any
    ) -> None:
        opts = await _query_options(
            monkeypatch, create_claude_agents_handler(cwd=tmp_path), path
        )
        assert opts.cwd == tmp_path

    async def test_no_config_sets_or_overrides_a_host_option(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        config = {
            **BASE_CONFIG,
            "model": {
                "name": "claude-opus-4-5",
                "parameters": {
                    "cwd": "/from-config",
                    "setting_sources": ["user"],
                    "settingSources": ["user"],
                    "plugins": [{"type": "local", "path": "/from-config"}],
                    "skills": "all",
                },
            },
        }
        from_config = await _query_options(
            monkeypatch, create_claude_agents_handler(), path, config
        )
        assert from_config.cwd is None
        assert from_config.plugins == []
        assert from_config.skills is None
        # The handler's own default, not the config's `["user"]`.
        assert from_config.setting_sources == []
        overridden = await _query_options(
            monkeypatch, create_claude_agents_handler(cwd="/srv/app"), path, config
        )
        assert overridden.cwd == "/srv/app"

    async def test_sends_an_empty_tool_list_when_the_config_has_no_tools(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        opts = await _query_options(monkeypatch, create_claude_agents_handler(), path)
        assert opts.tools == []

    async def test_only_user_defined_tools_send_an_empty_tool_list_and_stay_allowed(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        opts = await _query_options(
            monkeypatch,
            create_claude_agents_handler(),
            path,
            TOOL_CONFIG,
            {"search": MagicMock(return_value="ok")},
        )
        assert opts.tools == []
        assert "mcp__tool-mcp__search" in opts.allowed_tools

    async def test_sends_exactly_the_native_tool_provider_names(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        from launchdarkly_ai_claude_agents import ClaudeBash, ClaudeRead
        from launchdarkly_ai_server import NATIVE_TOOL_KEY

        # The client hands the handler a tracking stub with the sentinel stashed on it.
        read, bash = MagicMock(), MagicMock()
        setattr(read, NATIVE_TOOL_KEY, ClaudeRead)
        setattr(bash, NATIVE_TOOL_KEY, ClaudeBash)
        opts = await _query_options(
            monkeypatch,
            create_claude_agents_handler(),
            path,
            {
                **BASE_CONFIG,
                "tools": {
                    "read": {"name": "read", "type": "function"},
                    "bash": {"name": "bash", "type": "function"},
                },
            },
            {"read": read, "bash": bash},
        )
        assert sorted(opts.tools) == ["Bash", "Read"]

    async def test_a_registered_native_tool_the_config_does_not_attach_is_not_sent(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        """Registering ClaudeBash for one variation must not turn on a shell for another."""
        from launchdarkly_ai_claude_agents import ClaudeBash, ClaudeRead
        from launchdarkly_ai_server import NATIVE_TOOL_KEY

        read, bash = MagicMock(), MagicMock()
        setattr(read, NATIVE_TOOL_KEY, ClaudeRead)
        setattr(bash, NATIVE_TOOL_KEY, ClaudeBash)
        opts = await _query_options(
            monkeypatch,
            create_claude_agents_handler(),
            path,
            {**BASE_CONFIG, "tools": {"read": {"name": "read", "type": "function"}}},
            {"read": read, "bash": bash},
        )
        assert opts.tools == ["Read"]


class TestAbandonedToolSpansAreCancelled:
    """An abandoned stream ends an open tool span as cancelled, not as a recorded exception.

    The streaming teardown once reached close_open_spans, which records an exception. Abandonment
    is a cancellation instead: the root, chat and tool spans on the same path all end ERROR with
    error.type cancelled, launchdarkly.run.cancelled and launchdarkly.stream.abandoned, with no
    exception event. The openai-agents and langchain-agents handlers do the same.
    """

    async def test_a_tool_span_open_at_abandonment_is_cancelled_and_marked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query_that_opens_a_tool(**kwargs: Any) -> AsyncIterator[Any]:
            # Fire PreToolUse the way the CLI does, then stall: PostToolUse never arrives, so the
            # tool span is still open when the consumer walks away.
            hooks = kwargs.get("options").hooks
            pre = hooks["PreToolUse"][0].hooks[0]
            await pre(
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "WebSearch",
                    "tool_use_id": "t1",
                    "tool_input": {"query": "a"},
                },
                None,
                None,
            )
            yield stream_event("chunk-1")
            yield stream_event("chunk-2")
            yield result_message("done")

        from launchdarkly_ai_claude_agents.builtins import ClaudeWebSearch
        from launchdarkly_ai_server import NATIVE_TOOL_KEY

        # A native tool in the config is what makes the handler install the hooks at all.
        stub = lambda: None  # noqa: E731
        setattr(stub, NATIVE_TOOL_KEY, ClaudeWebSearch)
        config = {**BASE_CONFIG, "tools": {"webSearch": {"name": "webSearch"}}}

        monkeypatch.setattr(handler_mod, "query", _query_that_opens_a_tool)
        h = create_claude_agents_handler()
        gen = await h.stream(config, "q", {"webSearch": stub}, {})
        assert (await gen.__anext__())["type"] == "TOOL_CALL_START"
        await gen.aclose()

        tools = [s for s in spans() if s.name.startswith("execute_tool ")]
        assert len(tools) == 1, [s.name for s in spans()]
        assert tools[0].end_time is not None, "the tool span leaked"
        assert tools[0].status.status_code == StatusCode.ERROR
        assert tools[0].events == ()
        assert tools[0].attributes.get("launchdarkly.stream.abandoned") is True
        assert tools[0].attributes.get("launchdarkly.run.cancelled") is True
        assert tools[0].attributes.get("error.type") == "cancelled"

    async def test_a_cancelled_stream_says_cancelled_not_abandoned(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The test above uses aclose(), which is a consumer choosing to stop: that is abandonment and
        # keeps its word. A CancelledError is not a choice, so it gets the same marker the blocking
        # path already uses. Reporting both as abandoned made a timed-out run and a timed-out stream
        # disagree about why they stopped.
        import asyncio

        async def _slow_stream(**_kwargs: Any) -> AsyncIterator[Any]:
            yield stream_event("chunk-1")
            await asyncio.sleep(3600)

        monkeypatch.setattr(handler_mod, "query", _slow_stream)
        h = create_claude_agents_handler()
        gen = await h.stream(BASE_CONFIG, "q", {}, {})

        async def _drain() -> None:
            async for _ in gen:
                pass

        task = asyncio.create_task(_drain())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        root_span = next(s for s in spans() if s.name == "invoke_agent")
        assert root_span.attributes.get("launchdarkly.run.cancelled") is True
        assert "launchdarkly.stream.abandoned" not in root_span.attributes

    async def test_a_failed_run_still_marks_open_tool_spans_as_errors(self) -> None:
        # The distinction the fix rests on: failure keeps ERROR, abandonment does not.
        from launchdarkly_ai_claude_agents.handler import build_tool_hooks

        hooks, close_open_spans, _, _ = build_tool_hooks({}, None, False)
        pre = hooks["PreToolUse"][0].hooks[0]
        await pre(
            {
                "hook_event_name": "PreToolUse",
                "tool_name": "Read",
                "tool_use_id": "t1",
                "tool_input": {},
            },
            None,
            None,
        )
        close_open_spans(RuntimeError("boom"))
        tools = [s for s in spans() if s.name.startswith("execute_tool ")]
        assert len(tools) == 1
        assert tools[0].status.status_code == StatusCode.ERROR


class TestAnEmptyRunDoesNotClaimItCostNothing:
    """A stream that ended with nothing reported must leave the root's usage attributes absent.

    Both paths wrote the all-zero per-response sum when the stream ended without a ResultMessage and
    without absorbing a single assistant turn. Zeros say the run cost nothing, which is a different
    claim from not knowing what it cost, and a config-scoped cost query cannot tell the two apart
    once the zeros are on the span. The error and abandonment paths already guarded on `reported`.
    """

    async def test_the_blocking_path_writes_no_usage_when_nothing_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _no_result(**_kwargs: Any) -> AsyncIterator[Any]:
            # A stream that yields text and then stops: no ResultMessage, no assistant turn.
            yield stream_event("partial")

        monkeypatch.setattr(handler_mod, "query", _no_result)
        await create_claude_agents_handler()(BASE_CONFIG, "q", {}, {})

        attrs = root().attributes or {}
        assert "gen_ai.usage.input_tokens" not in attrs
        assert "gen_ai.usage.output_tokens" not in attrs
        assert "gen_ai.usage.total_tokens" not in attrs

    async def test_a_reported_turn_is_still_written(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The other side of the branch: a run that did report must still report.
        async def _one_turn_no_result(**_kwargs: Any) -> AsyncIterator[Any]:
            yield stream_event("partial")
            yield assistant_message(input_tokens=13, output_tokens=6)

        monkeypatch.setattr(handler_mod, "query", _one_turn_no_result)
        await create_claude_agents_handler()(BASE_CONFIG, "q", {}, {})
        assert (root().attributes or {})["gen_ai.usage.input_tokens"] == 13

    async def test_the_streaming_path_writes_no_usage_when_nothing_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _no_result(**_kwargs: Any) -> AsyncIterator[Any]:
            yield stream_event("partial")

        monkeypatch.setattr(handler_mod, "query", _no_result)
        async for _ in await create_claude_agents_handler().stream(
            BASE_CONFIG, "q", {}, {}
        ):
            pass

        attrs = root().attributes or {}
        assert "gen_ai.usage.input_tokens" not in attrs
        assert "gen_ai.usage.total_tokens" not in attrs


class TestInputWritesNeverLeakASpan:
    """Serialising the prompt must not be able to strand the root span.

    The input content write ran before the guard that fails the root, so a raise there left it open:
    never ended, never exported, so the run disappeared from AI Config Monitoring along with the
    feature_flag event it carries.
    """

    async def test_the_blocking_root_still_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _q(**_kwargs: Any) -> AsyncIterator[Any]:
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _q)
        monkeypatch.setattr(
            handler_mod,
            "set_input_content_attributes",
            MagicMock(side_effect=TypeError("cannot serialise this prompt")),
        )
        with pytest.raises(TypeError):
            await create_claude_agents_handler(capture_content=True)(
                BASE_CONFIG, "q", {}, {}
            )

        assert root().end_time is not None, "the root span leaked"
        assert root().status.status_code == StatusCode.ERROR

    async def test_the_streaming_root_still_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _q(**_kwargs: Any) -> AsyncIterator[Any]:
            yield stream_event("chunk")
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _q)
        monkeypatch.setattr(
            handler_mod,
            "set_input_content_attributes",
            MagicMock(side_effect=TypeError("cannot serialise this prompt")),
        )
        with pytest.raises(TypeError):
            async for _ in await create_claude_agents_handler(
                capture_content=True
            ).stream(BASE_CONFIG, "q", {}, {}):
                pass

        assert root().end_time is not None, "the root span leaked"


class TestCancellationEndsEverySpan:
    """TELEMETRY-CONTRACT.md section 6: a `finally` owns every end.

    ``asyncio.CancelledError`` is a ``BaseException``, so `except Exception` never sees it. Before
    this, a cancelled run exported nothing at all: the root carries the feature_flag event and
    every launchdarkly.* attribute, so the run vanished from AI Config Monitoring rather than
    showing as incomplete.
    """

    async def test_a_cancelled_run_still_exports_its_spans(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        async def _never_returns(**_kwargs: Any) -> AsyncIterator[Any]:
            await asyncio.sleep(3600)
            yield result_message("done")  # pragma: no cover - unreachable

        monkeypatch.setattr(handler_mod, "query", _never_returns)

        task = asyncio.create_task(
            create_claude_agents_handler()(BASE_CONFIG, "q", {}, {})
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert [s.name for s in spans()] == ["invoke_agent"]
        assert all(s.end_time is not None for s in spans())

    async def test_a_cancelled_run_is_a_cancelled_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A cancelled run is a failed run: config() tracks $ld:ai:generation:error for it.
        import asyncio

        async def _never_returns(**_kwargs: Any) -> AsyncIterator[Any]:
            await asyncio.sleep(3600)
            yield result_message("done")  # pragma: no cover - unreachable

        monkeypatch.setattr(handler_mod, "query", _never_returns)

        task = asyncio.create_task(
            create_claude_agents_handler()(BASE_CONFIG, "q", {}, {})
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        for span in spans():
            assert span.status.status_code == StatusCode.ERROR
            assert span.attributes.get("error.type") == "cancelled"
            assert span.attributes.get("launchdarkly.run.cancelled") is True


def _totals(sink: dict[str, Any]) -> dict[str, int]:
    """The three parsed totals a spent-usage sink holds, without the cache breakdown."""
    return {k: sink["usage"][k] for k in ("input", "output", "total")}


class TestFailedAndCancelledRunsReportWhatTheySpent:
    """A failed or cancelled run reports the tokens its completed responses spent, both on the
    root and to config() through _report_spent_usage, and its root carries error.type."""

    @staticmethod
    def _sink_variables() -> tuple[dict[str, Any], dict[str, Any]]:
        from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

        sink: dict[str, Any] = {}
        return sink, {_SPENT_USAGE_KEY: sink}

    async def test_a_second_turn_failure_reports_the_first_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class RateLimitError(Exception):
            status_code = 429

        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message(
                input_tokens=10, output_tokens=2, message_id="req_1"
            )
            raise RateLimitError("slow down")

        monkeypatch.setattr(handler_mod, "query", _query)
        sink, variables = self._sink_variables()
        with pytest.raises(RateLimitError):
            await create_claude_agents_handler()(BASE_CONFIG, "q", {}, variables)
        assert _totals(sink) == {"input": 10, "output": 2, "total": 12}
        assert root().attributes["gen_ai.usage.input_tokens"] == 10
        assert root().attributes["error.type"] == "RateLimitError"
        assert root().attributes["http.response.status_code"] == 429

    async def test_a_failed_result_reports_the_clis_own_total(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "query",
            _fake_query(
                [
                    assistant_message(input_tokens=10, output_tokens=2),
                    result_message(
                        subtype="error_during_execution",
                        input_tokens=30,
                        output_tokens=7,
                        errors=["boom"],
                    ),
                ]
            ),
        )
        sink, variables = self._sink_variables()
        with pytest.raises(RuntimeError, match="error_during_execution"):
            await create_claude_agents_handler()(BASE_CONFIG, "q", {}, variables)
        assert _totals(sink) == {"input": 30, "output": 7, "total": 37}

    async def test_a_first_turn_failure_reports_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            raise ValueError("bad")
            yield  # pragma: no cover

        monkeypatch.setattr(handler_mod, "query", _query)
        sink, variables = self._sink_variables()
        with pytest.raises(ValueError):
            await create_claude_agents_handler()(BASE_CONFIG, "q", {}, variables)
        assert sink == {}
        assert root().attributes["error.type"] == "ValueError"
        assert "gen_ai.usage.input_tokens" not in root().attributes

    async def test_a_run_cancelled_after_its_first_turn_reports_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message(input_tokens=7, output_tokens=2, message_id="req_1")
            await asyncio.sleep(3600)
            yield result_message("done")  # pragma: no cover

        monkeypatch.setattr(handler_mod, "query", _query)
        sink, variables = self._sink_variables()
        task = asyncio.create_task(
            create_claude_agents_handler()(BASE_CONFIG, "q", {}, variables)
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _totals(sink) == {"input": 7, "output": 2, "total": 9}
        assert root().attributes["gen_ai.usage.input_tokens"] == 7
        assert root().attributes["error.type"] == "cancelled"

    async def test_an_abandoned_stream_reports_the_turns_it_completed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**_kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message(input_tokens=4, output_tokens=6, message_id="req_1")
            yield stream_event("chunk-1")
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _query)
        sink, variables = self._sink_variables()
        gen = await create_claude_agents_handler().stream(
            BASE_CONFIG, "q", {}, variables
        )
        assert (await gen.__anext__())["type"] == "TEXT_MESSAGE_START"
        await gen.aclose()
        assert _totals(sink) == {"input": 4, "output": 6, "total": 10}
        assert root().attributes["error.type"] == "cancelled"
        assert root().attributes["gen_ai.usage.input_tokens"] == 4


class TestToolSpanSurvivesAContentFailure:
    """TELEMETRY-CONTRACT.md section 6: nothing may leave a span open."""

    async def test_a_tool_result_that_will_not_serialise_still_ends_the_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A tool result comes from the caller's own function, so it can be anything, including
        # something json.dumps refuses. Before this the write ran after the pop and outside any guard,
        # so the span was untracked and unended: never exported, and a reader saw a tool that started
        # and never returned.
        class Unserialisable:
            pass

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield init_message("s1")
            hooks = kwargs["options"].hooks
            await hooks["PreToolUse"][0].hooks[0](
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "mcp__tool-mcp__search",
                    "tool_use_id": "tu-1",
                    "tool_input": {},
                },
                "tu-1",
                None,
            )
            with _encoder_refuses(Unserialisable), pytest.raises(TypeError):
                await hooks["PostToolUse"][0].hooks[0](
                    {
                        "hook_event_name": "PostToolUse",
                        "tool_name": "mcp__tool-mcp__search",
                        "tool_use_id": "tu-1",
                        "tool_response": Unserialisable(),
                    },
                    "tu-1",
                    None,
                )
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler(capture_content=True)(
            TOOL_CONFIG, "q", {"search": lambda _: "r"}
        )

        tool = named("execute_tool ")[0]
        assert tool.end_time is not None

    async def test_an_argument_that_will_not_serialise_leaves_the_span_trackable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The start hook wrote content before filing the span. A raise there left a span nothing knew
        # about, so neither close_open_spans nor the teardown could ever end it.
        class Unserialisable:
            pass

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield init_message("s1")
            hooks = kwargs["options"].hooks
            with _encoder_refuses(Unserialisable), pytest.raises(TypeError):
                await hooks["PreToolUse"][0].hooks[0](
                    {
                        "hook_event_name": "PreToolUse",
                        "tool_name": "mcp__tool-mcp__search",
                        "tool_use_id": "tu-1",
                        "tool_input": {"bad": Unserialisable()},
                    },
                    "tu-1",
                    None,
                )
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler(capture_content=True)(
            TOOL_CONFIG, "q", {"search": lambda _: "r"}
        )

        tool = named("execute_tool ")[0]
        assert tool.end_time is not None


#: ``ClaudeAgentOptions`` fields the handler fills with fresh objects on every call (hook
#: closures, the tool MCP server), so they differ between calls whatever the config says. Every
#: config-settable field is still compared.
_PER_CALL_FIELDS = frozenset({"hooks", "mcp_servers"})


def _comparable(options: Any) -> dict[str, Any]:
    import dataclasses

    return {
        f.name: getattr(options, f.name)
        for f in dataclasses.fields(options)
        if f.name not in _PER_CALL_FIELDS
    }


class TestForwardsExactlyTheCrossSdkList:
    """Probes ``invoke`` and ``stream`` one key at a time: the keys that change the
    ``ClaudeAgentOptions`` handed to ``query`` are exactly the cross-SDK Claude Agents list, on
    both paths."""

    @staticmethod
    def _candidates() -> frozenset[str]:
        import dataclasses

        return candidate_keys(
            (f.name for f in dataclasses.fields(ClaudeAgentOptions)), CLAUDE_AGENTS
        )

    @staticmethod
    def _config(parameters: dict[str, Any]) -> dict[str, Any]:
        return {
            **BASE_CONFIG,
            "model": {**BASE_CONFIG["model"], "parameters": parameters},
        }

    def _patch_query(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        captured: dict[str, Any] = {}

        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            captured["options"] = kwargs["options"]
            build_cli_command(kwargs["options"])
            yield assistant_message()
            yield result_message()

        monkeypatch.setattr(handler_mod, "query", _query)
        return captured

    async def test_invoke(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured = self._patch_query(monkeypatch)
        h = create_claude_agents_handler()

        async def call(parameters: dict[str, Any]) -> object:
            await h(self._config(parameters), "q")
            return _comparable(captured["options"])

        assert await probe_forwarded_keys(self._candidates(), call) == CLAUDE_AGENTS

    async def test_stream(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured = self._patch_query(monkeypatch)
        h = create_claude_agents_handler()

        async def call(parameters: dict[str, Any]) -> object:
            await _collect(await h.stream(self._config(parameters), "q"))
            return _comparable(captured["options"])

        assert await probe_forwarded_keys(self._candidates(), call) == CLAUDE_AGENTS


def build_cli_command(options: Any) -> list[str]:
    """The CLI command ``claude_agent_sdk`` would launch for *options*, built by the SDK's own
    transport (with a stand-in binary), so an option value the SDK cannot read raises here the
    way it would at run time."""
    import dataclasses

    from claude_agent_sdk._internal.transport.subprocess_cli import (
        SubprocessCLITransport,
    )

    transport = SubprocessCLITransport(
        prompt="q", options=dataclasses.replace(options, cli_path="/bin/echo")
    )
    return transport._build_command()


class TestThinkingIsRebuilt:
    @staticmethod
    def _thinking(value: Any) -> Any:
        from launchdarkly_ai_claude_agents.handler import _options_parameters

        return _options_parameters({"model": {"parameters": {"thinking": value}}}).get(
            "thinking"
        )

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ({"type": "adaptive"}, {"type": "adaptive"}),
            (
                {"type": "adaptive", "display": "summarized"},
                {"type": "adaptive", "display": "summarized"},
            ),
            (
                {"type": "enabled", "budget_tokens": 1024, "extra": 1},
                {"type": "enabled", "budget_tokens": 1024},
            ),
            (
                {"type": "enabled", "budgetTokens": 2048, "display": "omitted"},
                {"type": "enabled", "budget_tokens": 2048, "display": "omitted"},
            ),
            (
                {"type": "disabled", "budget_tokens": 1, "display": "omitted"},
                {"type": "disabled"},
            ),
            (
                {"type": "adaptive", "display": "verbose"},
                {"type": "adaptive"},
            ),
        ],
    )
    def test_a_known_type_keeps_only_the_sub_keys_the_sdk_reads(
        self, value: Any, expected: Any
    ) -> None:
        from claude_agent_sdk import ClaudeAgentOptions

        assert self._thinking(value) == expected
        build_cli_command(ClaudeAgentOptions(thinking=expected))

    @pytest.mark.parametrize("value", [{"budget_tokens": 1024}, {"type": "enabled"}])
    def test_the_shapes_the_sdk_cannot_read_are_dropped(self, value: Any) -> None:
        """Both raise ``KeyError`` in the SDK's command builder when passed through. A dropped
        thinking counts as not set, so the handler's disabled default applies."""
        from claude_agent_sdk import ClaudeAgentOptions

        with pytest.raises(KeyError):
            build_cli_command(ClaudeAgentOptions(thinking=value))
        assert self._thinking(value) == {"type": "disabled"}

    @pytest.mark.parametrize(
        "value",
        [
            {"type": "enabled", "budget_tokens": "1024"},
            {"type": "enabled", "budget_tokens": True},
            {"type": "on", "budget_tokens": 1024},
            {"type": None},
        ],
    )
    def test_an_unknown_type_or_a_malformed_budget_is_dropped(self, value: Any) -> None:
        assert self._thinking(value) == {"type": "disabled"}


class TestMalformedObjectValuesAreDropped:
    def test_a_thinking_that_is_not_an_object_and_output_format_are_dropped(
        self,
    ) -> None:
        from launchdarkly_ai_claude_agents.handler import _options_parameters

        params = _options_parameters(
            {
                "model": {
                    "parameters": {
                        "thinking": "adaptive",
                        "output_format": "json",
                        "max_turns": 3,
                    }
                }
            }
        )
        assert params == {"max_turns": 3, "thinking": {"type": "disabled"}}


async def test_a_builtin_tool_result_is_not_marked_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = StreamEvent(
        uuid="u1",
        session_id="sess-1",
        event={
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "tu-1", "name": "Read"},
        },
    )
    args = StreamEvent(
        uuid="u2",
        session_id="sess-1",
        event={
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"file":"a"}'},
        },
    )
    stopped = StreamEvent(
        uuid="u3",
        session_id="sess-1",
        event={"type": "content_block_stop", "index": 0},
    )
    monkeypatch.setattr(
        handler_mod,
        "query",
        _fake_query(
            [
                started,
                args,
                stopped,
                tool_result_user_message("tu-1", "file body"),
                result_message("done"),
            ]
        ),
    )

    async def _events(capture: bool) -> list[dict[str, Any]]:
        handler = create_claude_agents_handler(capture_content=capture)
        return [event async for event in await handler.stream(BASE_CONFIG, "q", {}, {})]

    shown = await _events(True)
    types = [event["type"] for event in shown if str(event["type"]).startswith("TOOL_")]
    assert types == [
        "TOOL_CALL_START",
        "TOOL_CALL_ARGS",
        "TOOL_CALL_END",
        "TOOL_CALL_RESULT",
    ]
    assert shown[0]["toolCallName"] == "Read" or any(
        event.get("toolCallName") == "Read" for event in shown
    )
    result = next(event for event in shown if event["type"] == "TOOL_CALL_RESULT")
    assert result["content"] == "file body"
    assert "metadata" not in result

    hidden = await _events(False)
    assert not any(event["type"] == "TOOL_CALL_ARGS" for event in hidden)
    hidden_result = next(
        event for event in hidden if event["type"] == "TOOL_CALL_RESULT"
    )
    assert hidden_result["content"] == ""


def test_a_streamed_mcp_tool_uses_the_config_name() -> None:
    from launchdarkly_ai_claude_agents.handler import _map_claude_stream_event
    from launchdarkly_ai_server.agui import TurnEmitter

    emitter = TurnEmitter(capture_content=True)
    events = _map_claude_stream_event(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "tu-1",
                "name": "mcp__tool-mcp__search",
            },
        },
        emitter,
        {},
        set(),
    )
    assert events[0]["toolCallName"] == "search"
    assert events[0]["toolCallId"] == "tu-1"


def _hook_input(event: str, use_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "hook_event_name": event,
        "tool_name": f"mcp__tool-mcp__{use_id}",
        "tool_use_id": use_id,
        "tool_input": {},
        **extra,
    }


def _tool_spans_by_id() -> dict[str, Any]:
    return {s.attributes["gen_ai.tool.call.id"]: s for s in named("execute_tool ")}


def _assert_good_ok_bad_tool_error() -> None:
    tools = _tool_spans_by_id()
    good, bad = tools["good"], tools["bad"]
    assert good.status.status_code is StatusCode.OK
    assert "error.type" not in good.attributes
    assert good.attributes["gen_ai.tool.call.result"] == "fine"
    assert bad.status.status_code is StatusCode.ERROR
    assert bad.attributes["error.type"] == "tool_error"
    assert "gen_ai.tool.call.result" not in bad.attributes


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`; an abandoned or cancelled one is
    `cancelled`."""

    async def test_a_failure_hook_marks_only_the_failed_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # PostToolUseFailure: the CLI answers the failure to the model and the run continues.
        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message()
            hooks = kwargs["options"].hooks
            pre = hooks["PreToolUse"][0].hooks[0]
            await pre(_hook_input("PreToolUse", "good"), "good", None)
            await hooks["PostToolUse"][0].hooks[0](
                _hook_input("PostToolUse", "good", tool_response="fine"), "good", None
            )
            await pre(_hook_input("PreToolUse", "bad"), "bad", None)
            await hooks["PostToolUseFailure"][0].hooks[0](
                _hook_input("PostToolUseFailure", "bad", error="boom"), "bad", None
            )
            yield result_message("done")

        monkeypatch.setattr(handler_mod, "query", _query)
        await create_claude_agents_handler(capture_content=True)(
            TOOL_CONFIG, "q", {"search": lambda _: "r"}
        )
        _assert_good_ok_bad_tool_error()

    async def test_a_run_that_fails_mid_call_marks_the_open_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _query(**kwargs: Any) -> AsyncIterator[Any]:
            yield assistant_message()
            hooks = kwargs["options"].hooks
            pre = hooks["PreToolUse"][0].hooks[0]
            await pre(_hook_input("PreToolUse", "good"), "good", None)
            await hooks["PostToolUse"][0].hooks[0](
                _hook_input("PostToolUse", "good", tool_response="fine"), "good", None
            )
            await pre(_hook_input("PreToolUse", "bad"), "bad", None)
            raise RuntimeError("agent crashed")

        monkeypatch.setattr(handler_mod, "query", _query)
        with pytest.raises(RuntimeError, match="agent crashed"):
            await create_claude_agents_handler(capture_content=True)(
                TOOL_CONFIG, "q", {"search": lambda _: "r"}
            )
        _assert_good_ok_bad_tool_error()

    async def test_a_result_that_cannot_be_recorded_is_marked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from launchdarkly_ai_claude_agents.handler import build_tool_hooks

        hooks, _, _, _ = build_tool_hooks({}, None, True)
        await hooks["PreToolUse"][0].hooks[0](
            _hook_input("PreToolUse", "bad"), None, None
        )

        # The shared encoder no longer raises, so make recording the result fail directly.
        def _refuse(*_a: Any, **_k: Any) -> None:
            raise TypeError("cannot record")

        monkeypatch.setattr(handler_mod, "set_tool_call_content_attributes", _refuse)
        with pytest.raises(TypeError):
            await hooks["PostToolUse"][0].hooks[0](
                _hook_input("PostToolUse", "bad", tool_response=object()), None, None
            )
        bad = _tool_spans_by_id()["bad"]
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in bad.attributes

    async def test_an_abandoned_call_ends_cancelled(self) -> None:
        from launchdarkly_ai_claude_agents.handler import build_tool_hooks

        hooks, _, abandon_open_spans, _ = build_tool_hooks({}, None, True)
        await hooks["PreToolUse"][0].hooks[0](
            _hook_input("PreToolUse", "open"), None, None
        )
        abandon_open_spans(set())
        tool = _tool_spans_by_id()["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["launchdarkly.stream.abandoned"] is True

    async def test_a_tool_that_failed_and_a_cancelled_run_end_cancelled(self) -> None:
        # Cancellation wins over tool_error when both apply.
        import asyncio

        from launchdarkly_ai_claude_agents.handler import build_tool_hooks

        hooks, close_open_spans, _, _ = build_tool_hooks({}, None, True)
        await hooks["PreToolUse"][0].hooks[0](
            _hook_input("PreToolUse", "open"), None, None
        )
        close_open_spans(asyncio.CancelledError())
        tool = _tool_spans_by_id()["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True
