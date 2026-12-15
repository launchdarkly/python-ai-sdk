"""
Tests for launchdarkly-ai-langchain-messages handler.
Covers the generic handler tests plus TELEMETRY-CONTRACT.md sections 1-9.
"""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_anthropic import ChatAnthropic as _REAL_CHAT_ANTHROPIC
from langchain_openai import ChatOpenAI as _REAL_CHAT_OPENAI

# ``langchain_aws`` is not a dependency of this package's test environment, so a mocked
# ``ChatBedrockConverse`` gets a minimal hand-built ``model_fields`` shape (field name -> a
# duck-typed stand-in exposing ``.alias``/``.validation_alias``, just like a real pydantic
# ``FieldInfo``) covering the parameters these tests actually forward.
_FAKE_BEDROCK_FIELDS = {
    "temperature": SimpleNamespace(alias=None, validation_alias=None),
}

# ---------------------------------------------------------------------------
# Fake LangChain message helpers
#
# Deliberately plain objects rather than MagicMock: MagicMock answers every attribute access with
# a fresh Mock rather than raising AttributeError, so `lang_chain_finish_reasons`'s `_get(obj, key)`
# (a `getattr(obj, key, None)`) never falls through to its default, and a finish reason silently
# stops being derivable from the mock message.
# ---------------------------------------------------------------------------


class FakeAIMessage:
    def __init__(
        self,
        content: Any = "Hello",
        tool_calls: list[dict[str, Any]] | None = None,
        input_tokens: int = 10,
        output_tokens: int = 5,
        cache_read: int | None = None,
        cache_creation: int | None = None,
        finish_reason: str | None = None,
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls or []
        usage: dict[str, Any] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if cache_read is not None or cache_creation is not None:
            details: dict[str, Any] = {}
            if cache_read is not None:
                details["cache_read"] = cache_read
            if cache_creation is not None:
                details["cache_creation"] = cache_creation
            usage["input_token_details"] = details
        self.usage_metadata = usage
        self.response_metadata = (
            {"finish_reason": finish_reason} if finish_reason else {}
        )

    def _get_type(self) -> str:
        return "ai"


def _make_llm(response_content: Any = "Hello") -> MagicMock:
    """Creates a mock LangChain LLM."""
    llm = MagicMock()
    ai_msg = FakeAIMessage(response_content)
    llm.ainvoke = AsyncMock(return_value=ai_msg)
    llm.bind_tools = MagicMock(return_value=llm)
    llm.with_structured_output = MagicMock(return_value=llm)
    llm.bind = MagicMock(return_value=llm)

    async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
        chunk = FakeAIMessage(response_content, input_tokens=5, output_tokens=3)
        yield chunk

    llm.astream = _astream
    return llm


CONFIG = {
    "model": {"name": "gpt-4o"},
    "provider": {"name": "OpenAI"},
    "instructions": "Be helpful.",
}


def _with_tools(config: dict[str, Any], *names: str) -> dict[str, Any]:
    """*config* attaching *names*: a handler offers, and runs, only attached tools."""
    return {
        **config,
        "tools": {n: {"type": "function", "parameters": {}} for n in names},
    }


# ---------------------------------------------------------------------------
# Span recording, mirroring launchdarkly_ai_claude_messages' test approach.
# ---------------------------------------------------------------------------


class RecordedSpan:
    """A span that remembers what a handler did to it, so a test can assert on the whole thing."""

    def __init__(self, name: str, context: Any = None) -> None:
        self.name = name
        self.context = context
        self.attributes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.statuses: list[Any] = []
        self.exceptions: list[BaseException] = []
        self.ended = 0

    def is_recording(self) -> bool:
        """False once ended, like a real span. The teardown helpers ask before writing."""
        return self.ended == 0

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append((name, attributes or {}))

    def set_status(self, code: Any, description: str | None = None) -> None:
        self.statuses.append(code)

    def record_exception(self, exc: BaseException) -> None:
        self.exceptions.append(exc)

    def end(self) -> None:
        self.ended += 1


class SpanRecorder:
    """Stands in for the ``trace`` module inside ``spans.py`` and records every span opened."""

    def __init__(self) -> None:
        self.spans: list[RecordedSpan] = []

    def get_tracer(self, name: str) -> SpanRecorder:
        return self

    def start_span(self, name: str, context: Any = None) -> RecordedSpan:
        span = RecordedSpan(name, context)
        self.spans.append(span)
        return span

    def set_span_in_context(self, span: RecordedSpan) -> Any:
        return ("context-of", span)

    @property
    def root(self) -> RecordedSpan:
        return self.spans[0]

    def named(self, prefix: str) -> list[RecordedSpan]:
        return [s for s in self.spans if s.name.startswith(prefix)]

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.spans]


def _recording() -> Any:
    """Patches the tracer that ``spans.py`` holds, and yields the recorder."""
    import launchdarkly_ai_langchain_messages.spans as spans_mod

    recorder = SpanRecorder()
    return patch.object(spans_mod, "trace", recorder), recorder


def _make_tracer_patch(mock_span: MagicMock) -> Any:
    mock_tracer = MagicMock()
    mock_tracer.start_span = MagicMock(return_value=mock_span)
    mock_trace_mod = MagicMock()
    mock_trace_mod.get_tracer = MagicMock(return_value=mock_tracer)
    return mock_trace_mod, mock_tracer


# ---------------------------------------------------------------------------
# Factory function and metadata
# ---------------------------------------------------------------------------


class TestFactory:
    def test_returns_callable(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        h = create_langchain_messages_handler(llm=_make_llm())
        assert callable(h)

    def test_attaches_provides_for(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        h = create_langchain_messages_handler(llm=_make_llm())
        assert h.provides_for is not None

    def test_provides_for_is_the_wildcard_provider(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        h = create_langchain_messages_handler(llm=_make_llm())
        assert h.provides_for == ("*", "messages")

    def test_providers_is_unset_by_default(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        h = create_langchain_messages_handler(llm=_make_llm())
        assert h.providers is None

    def test_providers_scopes_the_wildcard(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        h = create_langchain_messages_handler(
            llm=_make_llm(), providers=["Bedrock", "Anthropic"]
        )
        assert h.provides_for == ("*", "messages")
        assert h.providers == ("Bedrock", "Anthropic")

    def test_empty_providers_is_rejected(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with pytest.raises(ValueError, match="providers"):
            create_langchain_messages_handler(llm=_make_llm(), providers=[])

    def test_multiple_calls_return_independent_instances(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        h1 = create_langchain_messages_handler(llm=_make_llm())
        h2 = create_langchain_messages_handler(llm=_make_llm())
        assert h1 is not h2


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    async def test_path_a_instructions(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "hi", {}, {})
        call_args = llm.ainvoke.call_args[0][0]
        assert any(
            "system" in str(m.__class__.__name__).lower() or "System" in str(type(m))
            for m in call_args
        )

    async def test_path_a_variable_substitution(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {**CONFIG, "instructions": "Hello {{name}}"}
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {}, {"name": "Alice"})
        call_args = llm.ainvoke.call_args[0][0]
        contents = [getattr(m, "content", "") for m in call_args]
        assert any("Hello Alice" in str(c) for c in contents)

    async def test_path_a_unresolved_placeholder_preserved(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {**CONFIG, "instructions": "Hello {{missing}}"}
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {}, {})
        call_args = llm.ainvoke.call_args[0][0]
        all_content = " ".join(str(getattr(m, "content", "")) for m in call_args)
        assert "{{missing}}" in all_content

    async def test_path_b_messages_system_extracted(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [{"role": "system", "content": "Be a poet"}],
        }
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {}, {})
        call_args = llm.ainvoke.call_args[0][0]
        all_content = " ".join(str(getattr(m, "content", "")) for m in call_args)
        assert "Be a poet" in all_content

    async def test_path_b_user_input_appended_as_final_turn(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "instructions": "be helpful",
        }
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "final-input", {}, {})
        messages_sent = llm.ainvoke.call_args_list[0][0][0]
        all_content = " ".join(str(getattr(m, "content", "")) for m in messages_sent)
        assert "final-input" in all_content

    async def test_path_c_empty_user_input_no_throw(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "", {}, {})

    async def test_path_b_variable_substitution_in_system_message(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [{"role": "system", "content": "Hello {{name}}"}],
        }
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {}, {"name": "World"})
        call_args = llm.ainvoke.call_args[0][0]
        all_content = " ".join(str(getattr(m, "content", "")) for m in call_args)
        assert "Hello World" in all_content

    async def test_path_c_both_instructions_and_messages_messages_wins(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            **CONFIG,
            "messages": [{"role": "system", "content": "from-messages"}],
        }
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {}, {})
        call_args = llm.ainvoke.call_args[0][0]
        all_content = " ".join(str(getattr(m, "content", "")) for m in call_args)
        assert "from-messages" in all_content
        assert "Be helpful" not in all_content

    async def test_returns_text_from_mixed_thinking_and_text_blocks(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        content = [
            {"type": "thinking", "thinking": "internal reasoning"},
            {"type": "text", "text": "visible answer"},
        ]
        result = await create_langchain_messages_handler(llm=_make_llm(content))(
            CONFIG, "q"
        )
        assert result["output"] == "visible answer"


# ---------------------------------------------------------------------------
# Tool conversion
# ---------------------------------------------------------------------------


class TestToolConversion:
    async def test_all_fields_forwarded(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            **CONFIG,
            "tools": {
                "search": {
                    "name": "search",
                    "type": "function",
                    "description": "Search the web",
                    "parameters": {"type": "object"},
                }
            },
        }
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {name: lambda _: "" for name in config["tools"]}, {})
        llm.bind_tools.assert_called_once()
        tools_arg = llm.bind_tools.call_args[0][0]
        assert any(t.get("function", {}).get("name") == "search" for t in tools_arg)

    async def test_multiple_tools_all_included(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            **CONFIG,
            "tools": {
                "t1": {"name": "t1", "type": "function", "parameters": {}},
                "t2": {"name": "t2", "type": "function", "parameters": {}},
                "t3": {"name": "t3", "type": "function", "parameters": {}},
            },
        }
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {name: lambda _: "" for name in config["tools"]}, {})
        tools_arg = llm.bind_tools.call_args[0][0]
        assert len(tools_arg) == 3

    async def test_empty_tools_no_tools_sent(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "q", {}, {})
        llm.bind_tools.assert_not_called()


# ---------------------------------------------------------------------------
# Tool execution loop
# ---------------------------------------------------------------------------


class TestToolExecutionLoop:
    async def test_single_tool_call_then_done(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        tool_ai_msg = FakeAIMessage(
            tool_calls=[{"name": "search", "id": "tc1", "args": {"q": "test"}}]
        )
        final_ai_msg = FakeAIMessage("final answer")
        llm = _make_llm()
        llm.ainvoke = AsyncMock(side_effect=[tool_ai_msg, final_ai_msg])
        config = {
            **CONFIG,
            "tools": {
                "search": {"name": "search", "type": "function", "parameters": {}}
            },
        }
        h = create_langchain_messages_handler(llm=llm)
        fn = AsyncMock(return_value="result")
        result = await h(config, "q", {"search": fn}, {})
        assert llm.ainvoke.call_count == 2
        assert result["output"] == "final answer"

    async def test_tool_not_found_throws(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        tool_ai_msg = FakeAIMessage(
            tool_calls=[{"name": "unknown_tool", "id": "tc1", "args": {}}]
        )
        llm = _make_llm()
        llm.ainvoke = AsyncMock(return_value=tool_ai_msg)
        config = {
            **CONFIG,
            "tools": {"other": {"name": "other", "type": "function", "parameters": {}}},
        }
        h = create_langchain_messages_handler(llm=llm)
        with pytest.raises(Exception, match="No handler"):
            await h(config, "q", {}, {})

    async def test_tool_handler_throws_propagates(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        tool_ai_msg = FakeAIMessage(
            tool_calls=[{"name": "t1", "id": "tc1", "args": {}}]
        )
        llm = _make_llm()
        llm.ainvoke = AsyncMock(return_value=tool_ai_msg)
        config = {
            **CONFIG,
            "tools": {"t1": {"name": "t1", "type": "function", "parameters": {}}},
        }
        h = create_langchain_messages_handler(llm=llm)
        fn = AsyncMock(side_effect=RuntimeError("tool failed"))
        with pytest.raises(RuntimeError, match="tool failed"):
            await h(config, "q", {"t1": fn}, {})

    async def test_no_tools_in_config_handler_never_invoked(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        fn = AsyncMock()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "q", {"t1": fn}, {})
        llm.bind_tools.assert_not_called()
        fn.assert_not_called()

    async def test_multiple_consecutive_tool_calls(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        msg1 = FakeAIMessage(tool_calls=[{"name": "t1", "id": "tc1", "args": {"x": 1}}])
        msg2 = FakeAIMessage(tool_calls=[{"name": "t2", "id": "tc2", "args": {"y": 2}}])
        msg3 = FakeAIMessage("final")
        llm = _make_llm()
        llm.ainvoke = AsyncMock(side_effect=[msg1, msg2, msg3])
        cfg = {
            **CONFIG,
            "tools": {
                "t1": {"name": "t1", "type": "function", "parameters": {}},
                "t2": {"name": "t2", "type": "function", "parameters": {}},
            },
        }
        fn1 = AsyncMock(return_value="r1")
        fn2 = AsyncMock(return_value="r2")
        h = create_langchain_messages_handler(llm=llm)
        result = await h(cfg, "q", {"t1": fn1, "t2": fn2}, {})
        fn1.assert_called_once()
        fn2.assert_called_once()
        assert result["output"] == "final"


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md section 1: span tree
# ---------------------------------------------------------------------------


class TestSpanTree:
    async def test_opens_a_root_span_named_invoke_agent(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        assert rec.root.name == "invoke_agent"
        assert rec.root.attributes["gen_ai.operation.name"] == "invoke_agent"

    async def test_emits_one_chat_child_per_model_turn(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        chats = rec.named("chat ")
        assert len(chats) == 1
        assert chats[0].name == "chat gpt-4o"
        assert chats[0].attributes["gen_ai.operation.name"] == "chat"
        assert chats[0].context == ("context-of", rec.root)

    async def test_emits_a_chat_span_per_turn_of_a_tool_loop(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(tool_calls=[{"name": "myTool", "id": "tc1", "args": {}}]),
                FakeAIMessage("done"),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        with ctx:
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": lambda _: "result"}, {}
            )
        assert len(rec.named("chat ")) == 2

    async def test_emits_an_execute_tool_span_per_tool_call(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(tool_calls=[{"name": "myTool", "id": "tu1", "args": {}}]),
                FakeAIMessage("done"),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        with ctx:
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": lambda _: "result"}, {}
            )
        tools = rec.named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].name == "execute_tool myTool"
        assert tools[0].attributes["gen_ai.operation.name"] == "execute_tool"
        assert tools[0].attributes["gen_ai.tool.name"] == "myTool"
        assert tools[0].attributes["gen_ai.tool.call.id"] == "tu1"

    async def test_tool_spans_are_siblings_of_chat_not_children(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(tool_calls=[{"name": "myTool", "id": "tu1", "args": {}}]),
                FakeAIMessage("done"),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        with ctx:
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.named("execute_tool ")[0].context == ("context-of", rec.root)

    async def test_every_span_is_ended(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(tool_calls=[{"name": "myTool", "id": "tu1", "args": {}}]),
                FakeAIMessage("done"),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        with ctx:
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": lambda _: "r"}, {}
            )
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md sections 2, 2a and 9: root span / model identity
# ---------------------------------------------------------------------------


class TestRootSpanAttributes:
    async def test_gen_ai_system_is_the_literal_langchain(self) -> None:
        # TELEMETRY-CONTRACT.md section 9: Python used to set this to the configured provider,
        # lower-cased. TypeScript's LangChain handlers keep it the constant `langchain` regardless.
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        cfg = {**CONFIG, "provider": {"name": "Anthropic"}}
        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(cfg, "q", {}, {})
        assert rec.root.attributes["gen_ai.system"] == "langchain"

    async def test_gen_ai_provider_name_is_anthropic_only_for_anthropic(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        cfg = {**CONFIG, "provider": {"name": "Anthropic"}}
        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(cfg, "q", {}, {})
        assert rec.root.attributes["gen_ai.provider.name"] == "anthropic"

    @pytest.mark.parametrize(
        ("provider_name", "expected"),
        [
            ("OpenAI", "openai"),
            ("Bedrock", "aws.bedrock"),
            ("bedrock", "aws.bedrock"),
            ("Gemini", "gcp.gemini"),
            ("gemini", "gcp.gemini"),
            ("Azure", "azure"),
            ("Cohere", "cohere"),
            ("Typo", "typo"),
            ("", "openai"),
        ],
    )
    async def test_gen_ai_provider_name_is_the_configured_name(
        self, provider_name: str, expected: str
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        cfg = {**CONFIG, "provider": {"name": provider_name}}
        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(cfg, "q", {}, {})
        assert rec.root.attributes["gen_ai.provider.name"] == expected

    async def test_writes_the_requested_model(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        assert rec.root.attributes["gen_ai.request.model"] == "gpt-4o"

    async def test_response_model_is_the_requested_name(self) -> None:
        # LangChain does not resolve an alias to a different snapshot in this handler. Section 2a.
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        assert rec.root.attributes["gen_ai.response.model"] == "gpt-4o"

    async def test_carries_the_launchdarkly_attributes_and_feature_flag_event(
        self,
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        variables = {
            "__ld": {
                "configKey": "k",
                "variationKey": "v",
                "runId": "r",
                "graphKey": "g",
            }
        }
        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, variables
            )
        attrs = rec.root.attributes
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "k"
        assert attrs["launchdarkly.variation.key"] == "v"
        assert attrs["launchdarkly.run.id"] == "r"
        assert attrs["launchdarkly.graph.key"] == "g"
        assert [
            name for name, _ in rec.root.events if not name.startswith("gen_ai.content")
        ] == ["feature_flag"]

    async def test_child_spans_carry_no_launchdarkly_identity(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(tool_calls=[{"name": "myTool", "id": "tu1", "args": {}}]),
                FakeAIMessage("done"),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": lambda _: "r"}, variables
            )
        for child in rec.spans[1:]:
            assert not [k for k in child.attributes if k.startswith("launchdarkly.")]
            assert "feature_flag" not in [n for n, _ in child.events]

    async def test_carries_the_run_total_not_one_turn(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(
                    tool_calls=[{"name": "myTool", "id": "tu1", "args": {}}],
                    input_tokens=10,
                    output_tokens=1,
                ),
                FakeAIMessage("done", input_tokens=20, output_tokens=2),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        with ctx:
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 30
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 3
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 33


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md sections 3, 5 and 8: chat span attributes
# ---------------------------------------------------------------------------


class TestChatSpanAttributes:
    async def test_writes_all_seven_usage_attributes_including_zeros(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 10
        assert attrs["gen_ai.usage.output_tokens"] == 5
        assert attrs["gen_ai.usage.total_tokens"] == 15
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 0
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 0
        assert attrs["gen_ai.usage.prompt_tokens"] == 10
        assert attrs["gen_ai.usage.completion_tokens"] == 5

    async def test_passes_the_input_figure_through_without_folding_cache_into_it(
        self,
    ) -> None:
        # TELEMETRY-CONTRACT.md section 8: LangChain already counts cached tokens inside
        # `input_tokens`, unlike Anthropic. Adding the cache buckets on top here would double-count.
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            return_value=FakeAIMessage(
                input_tokens=23554,
                output_tokens=100,
                cache_read=19971,
                cache_creation=3580,
            )
        )
        with ctx:
            await create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 23554
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 19971
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 3580

    async def test_reports_the_mapped_finish_reason(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(finish_reason="stop"))
        with ctx:
            await create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "stop"
        ]

    async def test_maps_the_anthropic_word_through_the_table(self) -> None:
        # LangChain can serve an Anthropic model, and this handler does use the mapping table,
        # unlike the two OpenAI handlers. Section 5.
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(finish_reason="end_turn"))
        with ctx:
            await create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "stop"
        ]

    async def test_omits_the_finish_reason_when_the_provider_gives_none(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        assert "gen_ai.response.finish_reasons" not in rec.named("chat ")[0].attributes

    async def test_sets_status_ok_on_a_successful_turn(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        assert rec.named("chat ")[0].statuses == [StatusCode.OK]


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md section 7: content capture
# ---------------------------------------------------------------------------


class TestContentCapture:
    async def test_emits_content_by_default(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(llm=_make_llm())(
                CONFIG, "q", {}, {}
            )
        assert any(
            "gen_ai.input.messages" in span.attributes
            or any(key.startswith("gen_ai.prompt") for key in span.attributes)
            for span in rec.spans
        )

    async def test_emits_no_content_when_capture_content_is_false(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(
                llm=_make_llm(), capture_content=False
            )(CONFIG, "q", {}, {})
        for span in rec.spans:
            content_keys = [
                k
                for k in span.attributes
                if k.startswith(("gen_ai.prompt", "gen_ai.completion"))
                or k
                in (
                    "gen_ai.input.messages",
                    "gen_ai.output.messages",
                    "gen_ai.system_instructions",
                    "gen_ai.tool.definitions",
                )
            ]
            assert content_keys == []
            assert [n for n, _ in span.events if n.startswith("gen_ai.content")] == []

    async def test_puts_prompt_and_completion_on_spans_when_enabled(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(
                llm=_make_llm(), capture_content=True
            )(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert chat.attributes["gen_ai.prompt.0.role"] == "system"
        assert chat.attributes["gen_ai.prompt.0.content"] == "Be helpful."
        assert "gen_ai.input.messages" in chat.attributes
        assert chat.attributes["gen_ai.completion.0.content"] == "Hello"
        assert "gen_ai.output.messages" in chat.attributes

    async def test_records_the_tool_catalog_on_the_chat_span_when_enabled(self) -> None:
        import json

        cfg = {
            **CONFIG,
            "tools": {"myTool": {"description": "d", "parameters": {"type": "object"}}},
        }
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage("done"))
        with ctx:
            await create_langchain_messages_handler(llm=llm, capture_content=True)(
                cfg, "q", {"myTool": lambda _: "r"}, {}
            )
        definitions = json.loads(
            rec.named("chat ")[0].attributes["gen_ai.tool.definitions"]
        )
        assert definitions[0]["name"] == "myTool"
        assert definitions[0]["type"] == "function"

    async def test_records_tool_arguments_and_results_when_enabled(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(
                    tool_calls=[
                        {"name": "myTool", "id": "tu1", "args": {"city": "NYC"}}
                    ]
                ),
                FakeAIMessage("done"),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        with ctx:
            await create_langchain_messages_handler(llm=llm, capture_content=True)(
                cfg, "q", {"myTool": lambda _: "72F"}, {}
            )
        tool = rec.named("execute_tool ")[0]
        assert tool.attributes["gen_ai.tool.call.arguments"] == '{"city":"NYC"}'
        assert tool.attributes["gen_ai.tool.call.result"] == "72F"

    async def test_still_writes_the_legacy_content_events_when_enabled(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with ctx:
            await create_langchain_messages_handler(
                llm=_make_llm(), capture_content=True
            )(CONFIG, "q", {}, {})
        names = [n for n, _ in rec.named("chat ")[0].events]
        assert "gen_ai.content.prompt" in names
        assert "gen_ai.content.completion" in names


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md section 6: errors
# ---------------------------------------------------------------------------


class TestErrorHandling:
    async def test_fails_the_chat_span_when_the_provider_call_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(side_effect=RuntimeError("api error"))
        with ctx, pytest.raises(RuntimeError):
            await create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert len(chat.exceptions) == 1
        assert StatusCode.ERROR in chat.statuses
        assert chat.ended == 1

    async def test_fails_the_root_span_too(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(side_effect=RuntimeError("api error"))
        with ctx, pytest.raises(RuntimeError):
            await create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
        assert len(rec.root.exceptions) == 1
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_fails_the_execute_tool_span_when_a_tool_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            return_value=FakeAIMessage(
                tool_calls=[{"name": "myTool", "id": "tu1", "args": {}}]
            )
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}

        def _boom(_: Any) -> Any:
            raise RuntimeError("tool exploded")

        with ctx, pytest.raises(RuntimeError, match="tool exploded"):
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": _boom}, {}
            )
        tool = rec.named("execute_tool ")[0]
        assert len(tool.exceptions) == 1
        assert StatusCode.ERROR in tool.statuses
        assert tool.ended == 1

    async def test_reports_the_spend_of_completed_turns_on_a_failed_run(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[
                FakeAIMessage(
                    tool_calls=[{"name": "myTool", "id": "tu1", "args": {}}],
                    input_tokens=40,
                    output_tokens=7,
                ),
                RuntimeError("second turn died"),
            ]
        )
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        with ctx, pytest.raises(RuntimeError):
            await create_langchain_messages_handler(llm=llm)(
                cfg, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 40
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 7

    async def test_writes_no_usage_when_no_turn_ever_reported_any(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(side_effect=RuntimeError("died on the first call"))
        with ctx, pytest.raises(RuntimeError):
            await create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_rethrows_error(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(side_effect=RuntimeError("rethrown"))
        h = create_langchain_messages_handler(llm=llm)
        with pytest.raises(RuntimeError, match="rethrown"):
            await h(CONFIG, "q", {}, {})


# ---------------------------------------------------------------------------
# Structured output — withStructuredOutput
# ---------------------------------------------------------------------------


class TestOutputFormat:
    async def test_absent_output_format_no_change(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "q", {}, {})
        llm.with_structured_output.assert_not_called()

    async def test_with_structured_output_called_when_set(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {**CONFIG, "outputFormat": {"type": "object"}}
        llm = _make_llm()
        structured_llm = MagicMock()
        structured_llm.ainvoke = AsyncMock(
            return_value={"parsed": {"ok": True}, "raw": FakeAIMessage("")}
        )
        llm.with_structured_output = MagicMock(return_value=structured_llm)
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "q", {}, {})
        llm.with_structured_output.assert_called_once()

    async def test_returns_parsed_object_when_set(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {**CONFIG, "outputFormat": {"type": "object"}}
        llm = _make_llm()
        structured_llm = MagicMock()
        structured_llm.ainvoke = AsyncMock(
            return_value={"parsed": {"result": 42}, "raw": FakeAIMessage("")}
        )
        llm.with_structured_output = MagicMock(return_value=structured_llm)
        h = create_langchain_messages_handler(llm=llm)
        result = await h(config, "q", {}, {})
        assert result["output"] == {"result": 42}

    async def test_with_structured_output_not_called_when_absent(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "q", {}, {})
        llm.with_structured_output.assert_not_called()

    async def test_does_not_throw_when_both_output_format_and_tools_set(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            **CONFIG,
            "outputFormat": {"type": "object"},
            "tools": {"t1": {"name": "t1", "type": "function", "parameters": {}}},
        }
        llm = _make_llm()
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        h = create_langchain_messages_handler(llm=llm)
        result = await h(config, "q", {}, {})
        assert "output" in result

    async def test_token_usage_from_usage_metadata_when_structured_output(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {**CONFIG, "outputFormat": {"type": "object"}}
        llm = _make_llm()
        raw_msg = FakeAIMessage("", input_tokens=12, output_tokens=8)
        structured_llm = MagicMock()
        structured_llm.ainvoke = AsyncMock(
            return_value={"parsed": {"x": 1}, "raw": raw_msg}
        )
        llm.with_structured_output = MagicMock(return_value=structured_llm)
        h = create_langchain_messages_handler(llm=llm)
        result = await h(config, "q", {}, {})
        assert result["usage"]["input_tokens"] == 12
        assert result["usage"]["output_tokens"] == 8


# ---------------------------------------------------------------------------
# Convenience export
# ---------------------------------------------------------------------------


class TestConvenienceExport:
    def test_calls_through_to_model_call(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_langchain_messages.handler import langchain_messages

            ctx = {"kind": "user", "key": "u1"}
            langchain_messages("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        call_kwargs = mock_config_fn.call_args.kwargs
        assert call_kwargs.get("key") == "my-flag"
        handler = call_kwargs.get("handler")
        assert handler is not None
        assert handler.provides_for == ("*", "messages")
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )

    def test_providers_is_forwarded_to_the_handler(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_langchain_messages.handler import langchain_messages

            ctx = {"kind": "user", "key": "u1"}
            langchain_messages("my-flag", "hello", ctx, providers=["Bedrock"])

        call_kwargs = mock_config_fn.call_args.kwargs
        assert "providers" not in call_kwargs
        assert call_kwargs["handler"].providers == ("Bedrock",)
        assert call_kwargs["handler"].provides_for == ("*", "messages")

    def test_callable_without_extra_kwargs(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_langchain_messages.handler import langchain_messages

            ctx = {"kind": "user", "key": "u1"}
            langchain_messages("my-flag", "hello", ctx)

        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class TestStreaming:
    def _make_streaming_llm(
        self, chunks: list[Any], input_tok: int = 5, output_tok: int = 3
    ) -> MagicMock:
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
            for c in chunks:
                yield FakeAIMessage(c, input_tokens=input_tok, output_tokens=output_tok)

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        return llm

    async def test_stream_defined_and_async_generator(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hi"])
        h = create_langchain_messages_handler(llm=llm)
        assert h.has_stream
        gen = await h.stream(CONFIG, "q")
        assert hasattr(gen, "__aiter__")

    async def test_yields_chunk_events(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hello ", "world"])
        h = create_langchain_messages_handler(llm=llm)
        events = [e async for e in await h.stream(CONFIG, "q")]
        deltas = [e["delta"] for e in events if e.get("type") == "TEXT_MESSAGE_CONTENT"]
        assert deltas == ["hello ", "world"]

    async def test_later_tool_arg_chunks_keep_the_first_id(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        first = FakeAIMessage("")
        first.tool_call_chunks = [
            {"name": "search", "id": "c1", "index": 0, "args": '{"q":'}
        ]
        second = FakeAIMessage("")
        second.tool_call_chunks = [{"index": 0, "args": '"x"}'}]
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            yield first
            yield second

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        handler = create_langchain_messages_handler(llm=llm, capture_content=True)
        events = [event async for event in await handler.stream(CONFIG, "q")]
        args = "".join(
            event["delta"] for event in events if event["type"] == "TOOL_CALL_ARGS"
        )
        assert args == '{"q":"x"}'

    async def test_a_later_arg_chunk_without_an_index_keeps_the_only_id(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        first = FakeAIMessage("")
        first.tool_call_chunks = [{"name": "search", "id": "c1", "args": '{"q":'}]
        second = FakeAIMessage("")
        second.tool_call_chunks = [{"args": '"x"}'}]
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            yield first
            yield second

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        handler = create_langchain_messages_handler(llm=llm, capture_content=True)
        events = [event async for event in await handler.stream(CONFIG, "q")]
        args = "".join(
            event["delta"] for event in events if event["type"] == "TOOL_CALL_ARGS"
        )
        assert args == '{"q":"x"}'
        result = next(event for event in events if event["type"] == "TOOL_CALL_RESULT")
        assert result["toolCallId"] == "c1"
        assert result["metadata"]["launchdarkly"]["toolFailed"] is True
        assert events.index(result) < len(events) - 1
        assert events[-1]["type"] == "done"

    async def test_a_gathered_call_list_that_omits_a_started_call_closes_it(
        self,
    ) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        first = FakeAIMessage("")
        first.tool_call_chunks = [
            {"name": "search", "id": "c1", "args": "{}"},
            {"name": "other", "id": "c2", "args": "{}"},
        ]
        second = FakeAIMessage(
            "",
            tool_calls=[{"name": "search", "id": "c1", "args": {}}],
        )
        done = FakeAIMessage("ok")
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        turns = [[first, second], [done]]

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            for chunk in turns.pop(0):
                yield chunk

        llm.astream = _astream
        handler = create_langchain_messages_handler(llm=llm, capture_content=True)
        events = [
            event
            async for event in await handler.stream(
                _with_tools(CONFIG, "search"), "q", {"search": lambda _args: "found"}
            )
        ]
        results = {
            event["toolCallId"]: event
            for event in events
            if event["type"] == "TOOL_CALL_RESULT"
        }
        assert results["c1"]["content"] == "found"
        assert "metadata" not in results["c1"]
        assert results["c2"]["metadata"]["launchdarkly"]["toolFailed"] is True
        ok = next(
            event
            for event in events
            if event["type"] == "TEXT_MESSAGE_CONTENT" and event["delta"] == "ok"
        )
        assert events.index(results["c2"]) < events.index(ok)

    async def test_a_provider_error_closes_the_open_text(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            yield FakeAIMessage("Hello")
            raise RuntimeError("stream broke")

        llm.astream = _astream
        seen: list[dict[str, Any]] = []
        handler = create_langchain_messages_handler(llm=llm)
        with pytest.raises(RuntimeError, match="stream broke"):
            async for event in await handler.stream(CONFIG, "q"):
                seen.append(event)
        start = next(event for event in seen if event["type"] == "TEXT_MESSAGE_START")
        end = next(event for event in seen if event["type"] == "TEXT_MESSAGE_END")
        assert end["messageId"] == start["messageId"]

    async def test_tool_end_completes_a_truncated_argument_prefix(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        first = FakeAIMessage("")
        first.tool_call_chunks = [{"name": "search", "id": "c1", "args": '{"q":'}]
        second = FakeAIMessage(
            "",
            tool_calls=[{"name": "search", "id": "c1", "args": {"q": "x"}}],
        )
        done = FakeAIMessage("ok")
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        turns = [first, second]

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            if turns:
                yield turns.pop(0)
                if turns:
                    yield turns.pop(0)
                return
            yield done

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        handler = create_langchain_messages_handler(llm=llm, capture_content=True)
        events = [
            event
            async for event in await handler.stream(
                _with_tools(CONFIG, "search"), "q", {"search": lambda _args: "found"}
            )
        ]
        args = "".join(
            event["delta"] for event in events if event["type"] == "TOOL_CALL_ARGS"
        )
        assert args == '{"q":"x"}'

    async def test_parallel_chunks_use_the_gathered_tool_calls(self) -> None:
        from langchain_core.messages import AIMessageChunk

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        first = AIMessageChunk(
            content="",
            tool_call_chunks=[
                {"name": "search", "args": "", "id": "call_1", "index": 0}
            ],
        )
        second = AIMessageChunk(
            content="",
            tool_call_chunks=[
                {"name": None, "args": '{"q":', "id": None, "index": 0},
                {"name": "other", "args": "", "id": "call_2", "index": 1},
            ],
        )
        third = AIMessageChunk(
            content="",
            tool_call_chunks=[
                {"name": None, "args": '"x"}', "id": None, "index": 0},
                {"name": None, "args": "{}", "id": None, "index": 1},
            ],
        )
        seen: list[dict[str, Any]] = []
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        first_turn = True

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            nonlocal first_turn
            if first_turn:
                first_turn = False
                yield first
                yield second
                yield third
                return
            yield FakeAIMessage("ok")

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))

        def search(args: dict[str, Any]) -> str:
            seen.append(args)
            return "found"

        def other(args: dict[str, Any]) -> str:
            seen.append(args)
            return "also"

        handler = create_langchain_messages_handler(llm=llm, capture_content=True)
        events = [
            event
            async for event in await handler.stream(
                _with_tools(CONFIG, "search", "other"),
                "q",
                {"search": search, "other": other},
            )
        ]
        starts = [
            event["toolCallId"]
            for event in events
            if event["type"] == "TOOL_CALL_START"
        ]
        assert starts == ["call_1", "call_2"]
        assert seen == [{"q": "x"}, {}]
        assert events[-1]["type"] == "done"
        assert "ok" in events[-1]["output"]

    async def test_streams_text_while_ignoring_thinking_blocks(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(
            [
                [
                    {"type": "thinking", "thinking": "internal reasoning"},
                    {"type": "text", "text": "visible answer"},
                ]
            ]
        )
        events = [
            event
            async for event in await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q"
            )
        ]
        assert {
            "type": "TEXT_MESSAGE_CONTENT",
            "messageId": events[1]["messageId"]
            if events[0]["type"] == "TEXT_MESSAGE_START"
            else events[0]["messageId"],
            "delta": "visible answer",
        } in events
        assert events[-1]["output"] == "visible answer"

    async def test_yields_exactly_one_done_event(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["x"])
        h = create_langchain_messages_handler(llm=llm)
        events = [e async for e in await h.stream(CONFIG, "q")]
        assert len([e for e in events if e.get("type") == "done"]) == 1

    async def test_done_event_carries_accumulated_output(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hello ", "world"])
        h = create_langchain_messages_handler(llm=llm)
        events = [e async for e in await h.stream(CONFIG, "q")]
        done = next(e for e in events if e.get("type") == "done")
        assert done["output"] == "hello world"

    async def test_done_usage(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["text"], input_tok=7, output_tok=3)
        h = create_langchain_messages_handler(llm=llm)
        events = [e async for e in await h.stream(CONFIG, "q")]
        done = next(e for e in events if e.get("type") == "done")
        assert done["usage"]["input_tokens"] == 7
        assert done["usage"]["output_tokens"] == 3


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md sections 1 and 6: the streaming path emits the same tree.
# ---------------------------------------------------------------------------


class TestStreamingTelemetry:
    def _make_streaming_llm(self, chunks: list[str]) -> MagicMock:
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
            for c in chunks:
                yield FakeAIMessage(c, input_tokens=5, output_tokens=3)

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        return llm

    async def test_opens_the_same_root_span_name_as_the_blocking_path(self) -> None:
        # A consumer must not be able to tell from the trace which path ran.
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hi"])
        with ctx:
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q"
            ):
                pass
        assert rec.root.name == "invoke_agent"
        assert "chat gpt-4o" in rec.names

    async def test_carries_the_launchdarkly_attributes_on_the_root(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hi"])
        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q", None, variables
            ):
                pass
        attrs = rec.root.attributes
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "k"
        assert attrs["launchdarkly.variation.key"] == "v"
        assert attrs["launchdarkly.run.id"] == "r"

    async def test_ends_every_span_once_when_the_stream_completes(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hi"])
        with ctx:
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q"
            ):
                pass
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)
        assert "launchdarkly.stream.abandoned" not in rec.root.attributes

    async def test_writes_the_run_total_to_the_root(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hi"])
        with ctx:
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q"
            ):
                pass
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 5
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 8

    async def test_an_abandoned_stream_still_ends_and_exports_every_span(self) -> None:
        # A consumer that breaks out mid-stream makes the generator run `finally` without ever
        # entering `except`: GeneratorExit is a BaseException. Without the cleanup there the root is
        # never ended, so it is never exported, and the whole run vanishes from AI Config
        # Monitoring along with the feature_flag event it carries.
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["one", "two", "three"])
        with ctx:
            gen = await create_langchain_messages_handler(llm=llm).stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.ended == 1
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)

    async def test_an_abandoned_stream_is_a_cancelled_failure(self) -> None:
        # A caller that stops reading cancelled the run. config() tracks
        # $ld:ai:generation:error for it, so the root says ERROR with error.type cancelled.
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["one", "two", "three"])
        with ctx:
            gen = await create_langchain_messages_handler(llm=llm).stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.attributes["launchdarkly.stream.abandoned"] is True
        assert rec.root.attributes["launchdarkly.run.cancelled"] is True
        assert rec.root.attributes["error.type"] == "cancelled"
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.exceptions == []

    async def test_fails_the_spans_when_the_stream_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
            raise RuntimeError("stream died")
            yield  # pragma: no cover - unreachable, keeps this an async generator

        llm.astream = _astream
        with ctx, pytest.raises(RuntimeError, match="stream died"):
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q"
            ):
                pass
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_emits_content_by_default_on_the_streaming_path(self) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hi"])
        with ctx:
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q"
            ):
                pass
        assert any(
            "gen_ai.input.messages" in span.attributes
            or any(key.startswith("gen_ai.prompt") for key in span.attributes)
            for span in rec.spans
        )

    async def test_emits_no_content_when_capture_is_false_on_the_streaming_path(
        self,
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_streaming_llm(["hi"])
        with ctx:
            async for _ in await create_langchain_messages_handler(
                llm=llm, capture_content=False
            ).stream(CONFIG, "q"):
                pass
        for span in rec.spans:
            assert [k for k in span.attributes if k.startswith("gen_ai.prompt")] == []
            assert [n for n, _ in span.events if n.startswith("gen_ai.content")] == []

    async def test_process_default_is_read_on_the_streaming_path(self) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            configure(options=SDKOptions(capture_content=True))
            ctx, rec = _recording()
            from launchdarkly_ai_langchain_messages import (
                create_langchain_messages_handler,
            )

            llm = self._make_streaming_llm(["hi"])
            with ctx:
                async for _ in await create_langchain_messages_handler(llm=llm).stream(
                    CONFIG, "q"
                ):
                    pass
            assert any("gen_ai.input.messages" in span.attributes for span in rec.spans)
        finally:
            _reset_for_testing()


# ---------------------------------------------------------------------------
# MAX_STEPS cap
# ---------------------------------------------------------------------------


class TestMaxStepsCap:
    def _make_tool_call_llm(self) -> MagicMock:
        tool_msg = FakeAIMessage(
            content="",
            tool_calls=[{"id": "tc_1", "name": "myTool", "args": {}}],
            input_tokens=1,
            output_tokens=1,
        )
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=tool_msg)
        llm.bind_tools = MagicMock(return_value=llm)
        return llm

    async def test_invoke_throws_after_max_steps(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = self._make_tool_call_llm()
        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_langchain_messages_handler(llm=llm)
        with pytest.raises(RuntimeError, match="maximum number of steps"):
            await h(cfg, "q", {"myTool": lambda _: "result"})

    async def test_invoke_succeeds_at_exactly_max_steps(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        tool_msg = FakeAIMessage(
            content="",
            tool_calls=[{"id": "tc_1", "name": "myTool", "args": {}}],
            input_tokens=1,
            output_tokens=1,
        )
        final_msg = FakeAIMessage("Done", input_tokens=1, output_tokens=1)
        llm = MagicMock()
        llm.ainvoke = AsyncMock(side_effect=[tool_msg] * 10 + [final_msg])
        llm.bind_tools = MagicMock(return_value=llm)

        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_langchain_messages_handler(llm=llm)
        result = await h(cfg, "q", {"myTool": lambda _: "result"})
        assert result["output"] == "Done"

    async def test_stream_throws_after_max_steps(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        async def _tool_chunk_stream(_msgs: Any) -> AsyncGenerator[Any, None]:
            yield FakeAIMessage(
                "",
                tool_calls=[{"id": "tc_1", "name": "myTool", "args": {}}],
                input_tokens=1,
                output_tokens=1,
            )

        llm = MagicMock()
        llm.astream = _tool_chunk_stream
        llm.bind_tools = MagicMock(return_value=llm)

        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_langchain_messages_handler(llm=llm)
        with pytest.raises(RuntimeError, match="maximum number of steps"):
            async for _ in await h.stream(cfg, "q", {"myTool": lambda _: "result"}):
                pass


# ---------------------------------------------------------------------------
# History parameter
# ---------------------------------------------------------------------------


class TestHistory:
    SAMPLE_HISTORY: ClassVar[list[dict[str, Any]]] = [
        {"role": "user", "content": "What is feature flagging?"},
        {"role": "assistant", "content": "Feature flagging is a technique..."},
    ]
    IMAGE_HISTORY: ClassVar[list[dict[str, Any]]] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "abc123",
                    },
                },
                {"type": "text", "text": "What is in this image?"},
            ],
        }
    ]

    async def test_history_inserted_between_config_messages_and_user_input(
        self,
    ) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [{"role": "system", "content": "base"}],
        }
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(config, "final question", {}, {}, self.SAMPLE_HISTORY)
        call_args = llm.ainvoke.call_args[0][0]
        contents = [str(getattr(m, "content", "")) for m in call_args]
        assert contents == [
            "base",
            "What is feature flagging?",
            "Feature flagging is a technique...",
            "final question",
        ]

    async def test_history_with_instructions_path(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "final question", {}, {}, self.SAMPLE_HISTORY)
        call_args = llm.ainvoke.call_args[0][0]
        contents = [str(getattr(m, "content", "")) for m in call_args]
        assert "What is feature flagging?" in contents
        assert "final question" in contents

    async def test_empty_history_treated_like_no_history(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "q", {}, {}, [])
        call_args = llm.ainvoke.call_args[0][0]
        assert len(call_args) == 2  # system + user

    async def test_system_role_in_history_filtered_out(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        history_with_system = [
            *self.SAMPLE_HISTORY,
            {"role": "system", "content": "ignored"},
        ]
        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "q", {}, {}, history_with_system)
        call_args = llm.ainvoke.call_args[0][0]
        contents = [str(getattr(m, "content", "")) for m in call_args]
        assert "ignored" not in contents

    async def test_multimodal_image_history_preserved_on_the_wire(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "", {}, {}, self.IMAGE_HISTORY)
        call_args = llm.ainvoke.call_args[0][0]
        serialized = json.dumps([getattr(m, "content", "") for m in call_args])
        assert "image_url" in serialized
        assert "abc123" in serialized

    async def test_empty_user_input_with_history_ending_in_user(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        h = create_langchain_messages_handler(llm=llm)
        await h(CONFIG, "", {}, {}, [{"role": "user", "content": "Only turn"}])
        call_args = llm.ainvoke.call_args[0][0]
        humans = [m for m in call_args if getattr(m, "type", None) == "human"]
        assert len(humans) == 1
        assert humans[0].content == "Only turn"


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md section 6: reported is not the same as reported zero
# ---------------------------------------------------------------------------


class TestStreamingUsageReported:
    """A stream whose chunks carried no usage must not mark the run as having reported.

    Adding an all-zero turn to the accumulator makes a later failure or abandonment write all-zero
    totals on the root, which asserts the run cost nothing. That is a different claim from "unknown",
    and it is the one thing the reported flag exists to prevent. The blocking path gets this for
    free, because `lang_chain_span_usage` returns None for a bag the provider never filled.
    """

    def _two_turn_llm(self, *, first_turn_usage: bool) -> MagicMock:
        """One turn that completes with a tool call, then a second turn that dies.

        The first turn is what puts something in the accumulator. Whether it carried usage is the
        variable under test, and a turn that dies mid-iteration never reaches the accumulator at
        all, which is why a single failing turn cannot exercise this.
        """
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        state = {"turn": 0}

        async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
            state["turn"] += 1
            if state["turn"] == 1:
                msg = FakeAIMessage(
                    "calling",
                    tool_calls=[{"name": "search", "id": "c1", "args": {}}],
                    input_tokens=12,
                    output_tokens=3,
                )
                if not first_turn_usage:
                    msg.usage_metadata = None
                yield msg
                return
            raise RuntimeError("second turn died")

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        return llm

    async def test_a_completed_turn_with_no_usage_does_not_mark_reported(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        ctx, rec = _recording()
        llm = self._two_turn_llm(first_turn_usage=False)
        with ctx, pytest.raises(RuntimeError):
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                _with_tools(CONFIG, "search"), "q", {"search": lambda _: "ok"}
            ):
                pass
        # Zeros here would assert the run cost nothing. It is unknown, so nothing is written.
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_a_completed_turn_with_usage_still_reaches_the_root(self) -> None:
        # The guard must not cost the run its real numbers.
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        ctx, rec = _recording()
        llm = self._two_turn_llm(first_turn_usage=True)
        with ctx, pytest.raises(RuntimeError):
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                _with_tools(CONFIG, "search"), "q", {"search": lambda _: "ok"}
            ):
                pass
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 12


class TestConvenienceWrapperForwardsCaptureContent:
    """`capture_content` must reach the handler, not fall through into `config()`.

    `config()` takes no such argument, so leaving it in kwargs raised TypeError: a caller asking for
    content on spans got an exception instead. Five of the six wrappers had this.
    """

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        seen: dict[str, Any] = {}

        def _factory(*args: Any, capture_content: bool = False, **kw: Any) -> Any:
            seen["capture_content"] = capture_content
            return MagicMock()

        fake_config = MagicMock()
        fake_config.return_value.invoke = MagicMock(return_value="ok")
        with (
            patch.object(handler_mod, "_create_langchain_messages_handler", _factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.langchain_messages("k", "q", {}, **kwargs)
        seen["config_kwargs"] = fake_config.call_args.kwargs
        return seen

    def test_capture_content_reaches_the_factory(self) -> None:
        seen = self._run(capture_content=True)
        assert seen["capture_content"] is True
        # And it must not have been forwarded to config(), which does not accept it.
        assert "capture_content" not in seen["config_kwargs"]

    def test_omitted_capture_content_defers_to_the_process_default(self) -> None:
        assert self._run()["capture_content"] is None

    def test_explicit_false_reaches_the_factory(self) -> None:
        assert self._run(capture_content=False)["capture_content"] is False


class TestChatSpanAndTeardownNeverLeak:
    """Two ways the run could vanish from the trace, both reachable through content serialisation."""

    @pytest.mark.asyncio
    async def test_an_unserialisable_completion_still_ends_the_chat_span(self) -> None:
        # The blocking path has no `finally`, so a raise outside the guard leaves the span open with
        # nothing able to recover it.
        from opentelemetry.trace import StatusCode

        class _Exploding:
            """Shaped like an AIMessage, but reading its content raises."""

            usage_metadata: ClassVar[dict[str, Any]] = {
                "input_tokens": 5,
                "output_tokens": 1,
            }
            tool_calls: ClassVar[list[Any]] = []
            response_metadata: ClassVar[dict[str, Any]] = {}

            @property
            def content(self) -> Any:
                raise TypeError("cannot serialise this content")

        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        llm.ainvoke = AsyncMock(return_value=_Exploding())
        with ctx, pytest.raises(TypeError):
            await create_langchain_messages_handler(llm=llm, capture_content=True)(
                CONFIG, "q", {}, {}
            )
        chat = rec.named("chat ")
        assert len(chat) == 1
        assert chat[0].ended == 1, "the chat span leaked"
        assert StatusCode.ERROR in chat[0].statuses

    @pytest.mark.asyncio
    async def test_an_aclose_failure_does_not_cost_the_run_its_root_span(self) -> None:
        # aclose() runs after span teardown, so its own failure cannot take the trace with it.
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        class _BadStream:
            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                return FakeAIMessage("chunk")

            async def aclose(self) -> None:
                raise RuntimeError("vendor teardown exploded")

        llm.astream = MagicMock(return_value=_BadStream())
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        with ctx:
            gen = await create_langchain_messages_handler(llm=llm).stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.ended == 1, (
            "the root span was lost to a vendor teardown failure"
        )
        assert rec.root.attributes["launchdarkly.stream.abandoned"] is True


class TestOpenToolSpanIsNeverLeaked:
    """A BaseException while a tool runs must still close the execute_tool span.

    The streaming `finally` closed the model span and the root, but the in-flight tool span was held
    only by a local. `except Exception` does not see a `CancelledError` or a `GeneratorExit`, so a
    tool cancelled mid-flight left its span open and unexported: the trace showed a closed parent
    above a child that never arrived.
    """

    @pytest.mark.asyncio
    async def test_a_tool_cancelled_mid_flight_still_ends_its_span(self) -> None:
        import asyncio

        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage("done"))

        async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
            yield FakeAIMessage(
                "",
                tool_calls=[{"name": "myTool", "id": "tu1", "args": {"a": 1}}],
                input_tokens=5,
                output_tokens=3,
            )

        llm.astream = _astream

        async def _cancelled_tool(_: Any) -> Any:
            # A BaseException, so `except Exception` in the tool loop does not see it.
            raise asyncio.CancelledError()

        ctx, rec = _recording()
        with ctx, pytest.raises(asyncio.CancelledError):
            async for _ in await create_langchain_messages_handler(llm=llm).stream(
                _with_tools(CONFIG, "myTool"), "q", {"myTool": _cancelled_tool}
            ):
                pass

        tools = rec.named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].ended == 1, "the execute_tool span leaked"
        # `cancelled`, not `abandoned`. This test used to assert the latter, which is what the defect
        # looked like: nothing here chose to stop reading, a CancelledError ended the run underneath
        # the consumer. The consumer-break test still asserts `abandoned`, which is that word's case.
        assert tools[0].attributes["launchdarkly.run.cancelled"] is True
        assert "launchdarkly.stream.abandoned" not in tools[0].attributes
        assert rec.root.ended == 1


class TestStructuredTurnChatSpanNeverLeaks:
    """The structured-output turn has no `finally`, so a raise outside its guard is unrecoverable.

    The output content write and the span finish sat outside the try that fails the chat span. A raise
    while serialising the parsed object left the span open and unexported, and dropped the turn from
    the run total even though the provider had already billed it.
    """

    @pytest.mark.asyncio
    async def test_an_unserialisable_parsed_object_still_ends_the_chat_span(
        self,
    ) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        class _Unserialisable:
            """json.dumps refuses this, which is how a real caller trips the same wire."""

        config = {**CONFIG, "outputFormat": {"type": "object"}}
        llm = _make_llm()
        structured_llm = MagicMock()
        structured_llm.ainvoke = AsyncMock(
            return_value={
                "parsed": _Unserialisable(),
                "raw": FakeAIMessage("", input_tokens=17, output_tokens=4),
            }
        )
        llm.with_structured_output = MagicMock(return_value=structured_llm)

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            await create_langchain_messages_handler(llm=llm, capture_content=True)(
                config, "q", {}, {}
            )

        chat = rec.named("chat ")
        assert len(chat) == 1
        assert chat[0].ended == 1, "the chat span leaked"
        assert StatusCode.ERROR in chat[0].statuses

    @pytest.mark.asyncio
    async def test_a_content_failure_does_not_lose_the_tokens_already_billed(
        self,
    ) -> None:
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        class _Unserialisable:
            pass

        config = {**CONFIG, "outputFormat": {"type": "object"}}
        llm = _make_llm()
        structured_llm = MagicMock()
        structured_llm.ainvoke = AsyncMock(
            return_value={
                "parsed": _Unserialisable(),
                "raw": FakeAIMessage("", input_tokens=17, output_tokens=4),
            }
        )
        llm.with_structured_output = MagicMock(return_value=structured_llm)

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            await create_langchain_messages_handler(llm=llm, capture_content=True)(
                config, "q", {}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 17
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 4


class TestToolTurnKeepsBilledTokens:
    """The tool loop must report the tokens it spent even when serialising its content fails."""

    @pytest.mark.asyncio
    async def test_a_content_failure_does_not_lose_the_tokens_already_billed(
        self,
    ) -> None:
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        class _Exploding:
            """Shaped like an AIMessage, with usage readable and content not."""

            usage_metadata: ClassVar[dict[str, Any]] = {
                "input_tokens": 29,
                "output_tokens": 6,
            }
            tool_calls: ClassVar[list[Any]] = []
            response_metadata: ClassVar[dict[str, Any]] = {}

            @property
            def content(self) -> Any:
                raise TypeError("cannot serialise this content")

        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        llm.ainvoke = AsyncMock(return_value=_Exploding())

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            await create_langchain_messages_handler(llm=llm, capture_content=True)(
                CONFIG, "q", {}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 29
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 6


class TestNoContentWorkWhenCaptureIsOff:
    """With capture off, nothing should serialise the output, because nothing will read it.

    set_output_content_attributes is a no-op without the flag, but json.dumps is not. Serialising a
    parsed object json.dumps refuses turned a successful run into a raised TypeError for a caller who
    had asked for no content at all.
    """

    @pytest.mark.asyncio
    async def test_the_tool_path_also_returns_normally(self) -> None:
        # The same guard on the other exit. With tools and an outputFormat on a non-OpenAI provider
        # the run leaves through the tool loop's own return, which serialised the parsed object too.
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        class _Unserialisable:
            pass

        parsed = _Unserialisable()
        config = {
            **CONFIG,
            "provider": {"name": "Anthropic"},
            "outputFormat": {"type": "object"},
            "tools": {"myTool": {"name": "myTool", "description": "d"}},
        }
        llm = _make_llm()
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage("", tool_calls=[]))
        structured_llm = MagicMock()
        structured_llm.ainvoke = AsyncMock(
            return_value={
                "parsed": parsed,
                "raw": FakeAIMessage("", input_tokens=6, output_tokens=1),
            }
        )
        llm.with_structured_output = MagicMock(return_value=structured_llm)

        ctx, rec = _recording()
        with ctx:
            result = await create_langchain_messages_handler(
                llm=llm, capture_content=False
            )(config, "q", {"myTool": AsyncMock(return_value="r")}, {})
        assert result["output"] is parsed
        assert "gen_ai.output.messages" not in rec.root.attributes

    @pytest.mark.asyncio
    async def test_an_unserialisable_parsed_object_still_returns_normally(self) -> None:
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        class _Unserialisable:
            pass

        parsed = _Unserialisable()
        config = {**CONFIG, "outputFormat": {"type": "object"}}
        llm = _make_llm()
        structured_llm = MagicMock()
        structured_llm.ainvoke = AsyncMock(
            return_value={
                "parsed": parsed,
                "raw": FakeAIMessage("", input_tokens=8, output_tokens=2),
            }
        )
        llm.with_structured_output = MagicMock(return_value=structured_llm)

        ctx, rec = _recording()
        with ctx:
            result = await create_langchain_messages_handler(
                llm=llm, capture_content=False
            )(config, "q", {}, {})
        assert result["output"] is parsed
        assert result["usage"] == {"input_tokens": 8, "output_tokens": 2}
        assert "gen_ai.output.messages" not in rec.root.attributes


class TestStreamingChatSpanAndTokens:
    """The streaming path must fail its span and keep its tokens when content serialisation raises.

    The content write and the span finish sat outside the try that fails the chat span, and the usage
    was accumulated after both. A raise while serialising completion content left the span for the
    `finally` to end as abandoned, which reads as a consumer who walked away rather than as the
    failure it was, and dropped a turn the provider had already billed.
    """

    def _exploding_llm(self) -> Any:
        class _Unserialisable:
            """json.dumps refuses this, so building the output messages raises at the write."""

        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage("done"))

        async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
            # Usage reads fine, so the turn is billed. The tool-call arguments then refuse to
            # serialise, so the failure happens on the way to the span rather than in the loop.
            yield FakeAIMessage(
                "partial",
                tool_calls=[
                    {"name": "myTool", "id": "tu1", "args": {"bad": _Unserialisable()}}
                ],
                input_tokens=53,
                output_tokens=8,
            )

        llm.astream = _astream
        return llm

    @pytest.mark.asyncio
    async def test_the_chat_span_is_failed_not_abandoned(self) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            async for _ in await create_langchain_messages_handler(
                llm=self._exploding_llm(), capture_content=True
            ).stream(CONFIG, "q"):
                pass

        chat = rec.named("chat ")[0]
        assert chat.ended == 1
        assert StatusCode.ERROR in chat.statuses
        assert "launchdarkly.stream.abandoned" not in chat.attributes

    @pytest.mark.asyncio
    async def test_the_tokens_already_billed_survive(self) -> None:
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            async for _ in await create_langchain_messages_handler(
                llm=self._exploding_llm(), capture_content=True
            ).stream(CONFIG, "q"):
                pass
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 53


class TestInputWritesNeverLeakASpan:
    """Serialising the prompt must not be able to strand a span.

    The input content write ran before the guard that fails the span it writes to. A raise there left
    the chat span open on the structured path, and on both root paths left the root open: never
    ended, never exported, so the run disappeared from AI Config Monitoring along with the
    feature_flag event it carries.
    """

    def _unserialisable_prompt_config(self) -> dict[str, Any]:
        class _Unserialisable:
            pass

        # A variable that reaches the prompt and refuses to serialise.
        return {**CONFIG, "messages": [{"role": "user", "content": _Unserialisable()}]}

    @pytest.mark.asyncio
    async def test_the_blocking_root_still_ends(self) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        with (
            ctx,
            patch(
                "launchdarkly_ai_langchain_messages.handler.set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            await create_langchain_messages_handler(
                llm=_make_llm(), capture_content=True
            )(CONFIG, "q", {}, {})

        assert rec.root.ended == 1, "the root span leaked"
        assert StatusCode.ERROR in rec.root.statuses

    @pytest.mark.asyncio
    async def test_the_streaming_root_still_ends(self) -> None:
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        with (
            ctx,
            patch(
                "launchdarkly_ai_langchain_messages.handler.set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            async for _ in await create_langchain_messages_handler(
                llm=_make_llm(), capture_content=True
            ).stream(CONFIG, "q"):
                pass

        assert rec.root.ended == 1, "the root span leaked"


class TestChatSpanInputWritesAreGuarded:
    """The per-turn chat span needs the same guard the root got.

    The input write for each `chat` span ran before the try that fails it. On the blocking path a
    raise left the child open and unexported while the root was failed, and there is no `finally`
    there to recover it. On the streaming path the raise reached the outer `finally` with
    open_model_span still set, so the span was ended as abandoned: a content failure that reads as a
    consumer walking away.
    """

    def _exploding_input(self) -> Any:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        return patch.object(
            handler_mod,
            "set_input_content_attributes",
            side_effect=TypeError("cannot serialise this prompt"),
        )

    @pytest.mark.asyncio
    async def test_the_blocking_chat_span_is_failed_not_left_open(self) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        # The root's own write happens first, so let that one through and fail the turn's.
        calls = {"n": 0}

        def _fail_second(*a: Any, **k: Any) -> None:
            calls["n"] += 1
            if calls["n"] > 1:
                raise TypeError("cannot serialise this prompt")

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        with (
            ctx,
            patch.object(
                handler_mod, "set_input_content_attributes", side_effect=_fail_second
            ),
            pytest.raises(TypeError),
        ):
            await create_langchain_messages_handler(
                llm=_make_llm(), capture_content=True
            )(CONFIG, "q", {}, {})

        chat = rec.named("chat ")
        assert len(chat) == 1
        assert chat[0].ended == 1, "the chat span leaked"
        assert StatusCode.ERROR in chat[0].statuses

    @pytest.mark.asyncio
    async def test_the_streaming_chat_span_is_failed_not_abandoned(self) -> None:
        from opentelemetry.trace import StatusCode

        import launchdarkly_ai_langchain_messages.handler as handler_mod
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        ctx, rec = _recording()
        calls = {"n": 0}

        def _fail_second(*a: Any, **k: Any) -> None:
            calls["n"] += 1
            if calls["n"] > 1:
                raise TypeError("cannot serialise this prompt")

        with (
            ctx,
            patch.object(
                handler_mod, "set_input_content_attributes", side_effect=_fail_second
            ),
            pytest.raises(TypeError),
        ):
            async for _ in await create_langchain_messages_handler(
                llm=_make_llm(), capture_content=True
            ).stream(CONFIG, "q"):
                pass

        chat = rec.named("chat ")
        assert len(chat) == 1
        assert chat[0].ended == 1, "the chat span leaked"
        assert StatusCode.ERROR in chat[0].statuses
        assert "launchdarkly.stream.abandoned" not in chat[0].attributes


class TestCancellationEndsEverySpan:
    """TELEMETRY-CONTRACT.md section 6: a `finally` owns every end."""

    @pytest.mark.asyncio
    async def test_a_cancelled_run_still_exports_its_spans(self) -> None:
        # asyncio.CancelledError is a BaseException, so `except Exception` never sees it. Before
        # this, a cancelled run exported nothing at all: the root carries the feature_flag event and
        # every launchdarkly.* attribute, so the run vanished from AI Config Monitoring rather than
        # showing as incomplete.
        import asyncio

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()

        async def never_returns(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(3600)

        llm.ainvoke = AsyncMock(side_effect=never_returns)
        ctx, rec = _recording()

        with ctx:
            task = asyncio.create_task(
                create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        names = [s.name for s in rec.spans]
        assert names[0] == "invoke_agent"
        assert names[1].startswith("chat ")
        assert all(s.ended == 1 for s in rec.spans)

    @pytest.mark.asyncio
    async def test_a_cancelled_run_is_a_cancelled_failure(self) -> None:
        # A cancelled run is a failed run: config() tracks $ld:ai:generation:error for it.
        import asyncio

        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()

        async def never_returns(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(3600)

        llm.ainvoke = AsyncMock(side_effect=never_returns)
        ctx, rec = _recording()

        with ctx:
            task = asyncio.create_task(
                create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, {})
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        for span in rec.spans:
            assert span.statuses == [StatusCode.ERROR]
            assert span.attributes["error.type"] == "cancelled"
            assert span.attributes["launchdarkly.run.cancelled"] is True


class TestFailedAndCancelledRunsReportWhatTheySpent:
    """A failed or cancelled run reports the tokens its completed turns spent, both on the
    root and to config() through _report_spent_usage, and its root carries error.type."""

    CONFIG_WITH_SEARCH = _with_tools(CONFIG, "search")

    @staticmethod
    def _sink_variables() -> tuple[dict[str, Any], dict[str, Any]]:
        from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

        sink: dict[str, Any] = {}
        return sink, {_SPENT_USAGE_KEY: sink}

    @staticmethod
    def _first_turn() -> Any:
        return FakeAIMessage(
            tool_calls=[{"name": "search", "id": "tc1", "args": {"q": "x"}}],
            input_tokens=10,
            output_tokens=5,
        )

    async def test_a_second_turn_failure_reports_the_first_turn(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        class RateLimitError(Exception):
            status_code = 429

        llm = _make_llm()
        llm.ainvoke = AsyncMock(
            side_effect=[self._first_turn(), RateLimitError("slow down")]
        )
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx, pytest.raises(RateLimitError):
            await create_langchain_messages_handler(llm=llm)(
                self.CONFIG_WITH_SEARCH,
                "q",
                {"search": AsyncMock(return_value="r")},
                variables,
            )
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert rec.root.attributes["error.type"] == "RateLimitError"
        assert rec.root.attributes["http.response.status_code"] == 429
        assert rec.named("chat ")[1].attributes["error.type"] == "RateLimitError"

    async def test_a_first_turn_failure_reports_nothing(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.ainvoke = AsyncMock(side_effect=ValueError("bad"))
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx, pytest.raises(ValueError):
            await create_langchain_messages_handler(llm=llm)(CONFIG, "q", {}, variables)
        assert sink == {}
        assert rec.root.attributes["error.type"] == "ValueError"
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_a_run_cancelled_after_its_first_turn_reports_it(self) -> None:
        import asyncio

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        first = self._first_turn()
        calls = 0

        async def ainvoke(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                return first
            await asyncio.sleep(3600)

        llm = _make_llm()
        llm.ainvoke = ainvoke
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx:
            task = asyncio.create_task(
                create_langchain_messages_handler(llm=llm)(
                    self.CONFIG_WITH_SEARCH,
                    "q",
                    {"search": AsyncMock(return_value="r")},
                    variables,
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert rec.root.attributes["error.type"] == "cancelled"

    async def test_an_abandoned_stream_reports_the_turns_it_completed(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = MagicMock()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(msgs: Any) -> AsyncGenerator[Any, None]:
            yield FakeAIMessage("hi", input_tokens=4, output_tokens=6)

        llm.astream = _astream
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx:
            gen = await create_langchain_messages_handler(llm=llm).stream(
                CONFIG, "q", None, variables
            )
            # Read to the end of the turn's text, then stop before `done`.
            async for event in gen:
                if event.get("type") == "TEXT_MESSAGE_END":
                    break
            await gen.aclose()
        assert sink["usage"] == {"input": 4, "output": 6, "total": 10}
        assert rec.root.attributes["error.type"] == "cancelled"


class TestStreamingRootOutputRespectsTheCaptureFlag:
    """Every equivalent site on the blocking path is guarded; this one was not."""

    @staticmethod
    def _streaming_llm(chunks: list[str]) -> Any:
        llm = MagicMock()

        async def _astream(*args: Any, **kwargs: Any) -> Any:
            for c in chunks:
                yield FakeAIMessage(c, input_tokens=3, output_tokens=1)

        llm.astream = _astream
        llm.ainvoke = AsyncMock(return_value=FakeAIMessage(""))
        return llm

    async def test_no_span_message_is_built_when_capture_is_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The helper is a no-op without capture, but building the SpanMessage is not. This asserts
        # the call is not made at all, which is what the blocking path's own comment asks for.
        import launchdarkly_ai_langchain_messages.handler as handler_mod
        from launchdarkly_ai_langchain_messages import (
            create_langchain_messages_handler,
        )

        calls = {"n": 0}
        real = handler_mod.set_output_content_attributes

        def _counting(span: Any, capture: bool, *a: Any, **k: Any) -> None:
            calls["n"] += 1
            real(span, capture, *a, **k)

        monkeypatch.setattr(handler_mod, "set_output_content_attributes", _counting)

        h = create_langchain_messages_handler(
            llm=self._streaming_llm(["hi"]), capture_content=False
        )
        async for _ in await h.stream(CONFIG, "q"):
            pass

        assert calls["n"] == 0


class TestModelParametersForwarding:
    @pytest.mark.asyncio
    async def test_ui_key_the_sdk_rejects_is_dropped_without_raising(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("answer")
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_OPENAI.model_fields
        cfg = {
            **CONFIG,
            "model": {
                "name": "gpt-4o",
                "parameters": {"temperature": 0.2, "tools": [{"name": "x"}]},
            },
        }
        with (
            ctx,
            patch.dict(sys.modules, {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs == {"temperature": 0.2, "model": "gpt-4o"}

    @pytest.mark.asyncio
    async def test_transport_key_is_never_forwarded(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("answer")
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_OPENAI.model_fields
        cfg = {
            **CONFIG,
            "model": {
                "name": "gpt-4o",
                "parameters": {
                    "temperature": 0.2,
                    "extra_body": {"secret": "value"},
                },
            },
        }
        with (
            ctx,
            patch.dict(sys.modules, {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs == {"temperature": 0.2, "model": "gpt-4o"}


class TestModelSource:
    @pytest.mark.asyncio
    async def test_factory_receives_config_and_returned_model_is_used(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("from-factory")
        seen: list[Any] = []

        def factory(config: Any) -> Any:
            seen.append(config)
            return llm

        cfg = {
            **CONFIG,
            "model": {
                "name": "gpt-4o",
                "parameters": {
                    "temperature": 0.2,
                    "max_tokens": 512,
                    "tools": [{"name": "openai-tool"}],
                },
            },
        }
        with ctx:
            result = await create_langchain_messages_handler(llm=factory)(
                cfg, "q", {}, {}
            )
        assert seen[0]["model"]["parameters"] == {
            "temperature": 0.2,
            "max_tokens": 512,
            "tools": [{"name": "openai-tool"}],
        }
        assert result["output"] == "from-factory"
        llm.ainvoke.assert_awaited()

    @pytest.mark.asyncio
    async def test_prebuilt_instance_is_used_as_is(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("from-instance")
        with ctx:
            result = await create_langchain_messages_handler(llm=llm)(
                {
                    **CONFIG,
                    "model": {"name": "gpt-4o", "parameters": {"temperature": 0.2}},
                },
                "q",
                {},
                {},
            )
        assert result["output"] == "from-instance"
        llm.ainvoke.assert_awaited()

    @pytest.mark.asyncio
    async def test_default_openai_constructor_receives_parameters(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("default-openai")
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_OPENAI.model_fields
        cfg = {
            **CONFIG,
            "model": {
                "name": "gpt-4o",
                "parameters": {
                    "temperature": 0.2,
                    "max_tokens": 512,
                    "tools": [{"name": "openai-tool"}],
                },
            },
        }
        with (
            ctx,
            patch.dict(sys.modules, {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        # ``tools`` is dropped: it is not a ``ChatOpenAI`` constructor field (tools are bound via
        # ``bind_tools`` at call time), so the UI offering it must be filtered out rather than
        # forwarded or raising.
        assert ctor.call_args.kwargs == {
            "temperature": 0.2,
            "max_tokens": 512,
            "model": "gpt-4o",
        }

    @pytest.mark.asyncio
    async def test_default_anthropic_constructor_receives_parameters(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("default-anthropic")
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_ANTHROPIC.model_fields
        cfg = {
            **CONFIG,
            "provider": {"name": "Anthropic"},
            "model": {
                "name": "claude-sonnet-4-5",
                "parameters": {
                    "temperature": 0.1,
                    "thinking": {"type": "enabled", "budget_tokens": 1024},
                },
            },
        }
        with (
            ctx,
            patch.dict(
                sys.modules, {"langchain_anthropic": MagicMock(ChatAnthropic=ctor)}
            ),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs == {
            "temperature": 0.1,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "model": "claude-sonnet-4-5",
        }

    @pytest.mark.asyncio
    async def test_bedrock_region_is_prepended_to_the_default_constructor(
        self,
    ) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("bedrock")
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _FAKE_BEDROCK_FIELDS
        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {
                "name": "anthropic.claude-sonnet-4-5",
                "region": "us",
                "parameters": {
                    "temperature": 0.2,
                    "tools": [{"name": "duplicated-search"}],
                },
            },
        }
        with (
            ctx,
            patch.dict(
                sys.modules,
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs == {
            "temperature": 0.2,
            "model": "us.anthropic.claude-sonnet-4-5",
        }
        assert cfg["model"]["parameters"]["tools"] == [{"name": "duplicated-search"}]
        assert cfg["model"]["name"] == "anthropic.claude-sonnet-4-5"

    @pytest.mark.asyncio
    async def test_bedrock_region_prefix_is_idempotent(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("bedrock")
        ctor = MagicMock(return_value=llm)
        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {
                "name": "us.anthropic.claude-sonnet-4-5",
                "region": "us",
            },
        }
        with (
            ctx,
            patch.dict(
                sys.modules,
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs["model"] == "us.anthropic.claude-sonnet-4-5"

    @pytest.mark.asyncio
    async def test_bedrock_region_skips_another_cross_region_prefix(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("bedrock")
        ctor = MagicMock(return_value=llm)
        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {
                "name": "global.anthropic.claude-sonnet-4-5",
                "region": "us",
            },
        }
        with (
            ctx,
            patch.dict(
                sys.modules,
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs["model"] == "global.anthropic.claude-sonnet-4-5"

    @pytest.mark.asyncio
    async def test_bedrock_without_region_keeps_the_model_name(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("bedrock")
        ctor = MagicMock(return_value=llm)
        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-sonnet-4-5"},
        }
        with (
            ctx,
            patch.dict(
                sys.modules,
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs["model"] == "anthropic.claude-sonnet-4-5"

    def test_bedrock_without_langchain_aws_has_a_clear_error(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-sonnet-4-5"},
        }
        imports = MagicMock()
        imports.import_module.side_effect = ModuleNotFoundError(
            "No module named 'langchain_aws'"
        )
        with pytest.raises(
            ImportError,
            match=r"pip install \"launchdarkly-ai-langchain-messages\[aws\]\"",
        ):
            handler_mod._make_default_chat_model(cfg, imports)

    @pytest.mark.asyncio
    async def test_gemini_routes_to_chat_google_generative_ai(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("gemini")
        ctor = MagicMock(return_value=llm)
        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {
                "name": "gemini-3.1-pro-preview",
                "region": "us",
                "parameters": {
                    "temperature": 0.2,
                    "max_tokens": 256,
                    "thinking_level": "low",
                    "google_api_key": "leaked",
                    "safety_settings": {"HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE"},
                },
            },
        }
        with (
            ctx,
            patch.dict(
                sys.modules,
                {"langchain_google_genai": MagicMock(ChatGoogleGenerativeAI=ctor)},
            ),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        # Each alias arrives under its field name, and model.region is Bedrock-only.
        assert ctor.call_args.kwargs == {
            "temperature": 0.2,
            "max_output_tokens": 256,
            "thinking_level": "low",
            "model": "gemini-3.1-pro-preview",
        }

    def test_gemini_without_langchain_google_genai_has_a_clear_error(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        imports = MagicMock()
        imports.import_module.side_effect = ModuleNotFoundError(
            "No module named 'langchain_google_genai'"
        )
        with pytest.raises(
            ImportError,
            match=r"pip install \"launchdarkly-ai-langchain-messages\[google\]\"",
        ):
            handler_mod._make_default_chat_model(cfg, imports)

    def test_gemini_builds_the_real_class(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib

        lc_google = pytest.importorskip("langchain_google_genai")
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {
                "name": "gemini-3.1-pro-preview",
                "parameters": {"stop": ["A"], "stop_sequences": ["B"], "top_k": 5},
            },
        }
        model = handler_mod._make_default_chat_model(cfg, importlib)
        assert isinstance(model, lc_google.ChatGoogleGenerativeAI)
        assert model.model == "gemini-3.1-pro-preview"
        # stop and stop_sequences are one field, and stop_sequences wins when both are set.
        assert model.stop == ["B"]
        assert model.top_k == 5

    @pytest.mark.asyncio
    async def test_gemini_reply_is_read_through_the_real_class(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Gemini reply parsed by the real ``ChatGoogleGenerativeAI``, with only the genai network
        call stubbed: output, usage (cached tokens included), finish reason and provider name all
        reach the chat span."""
        pytest.importorskip("langchain_google_genai")
        from google.genai import types

        import launchdarkly_ai_langchain_messages.handler as handler_mod
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        reply = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="hi")]),
                    finish_reason=types.FinishReason.SAFETY,
                )
            ],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=12,
                candidates_token_count=3,
                cached_content_token_count=4,
                total_token_count=15,
            ),
        )
        build = handler_mod._make_default_chat_model

        def stubbed(*args: Any, **kwargs: Any) -> Any:
            model = build(*args, **kwargs)
            model.client.aio.models.generate_content = AsyncMock(return_value=reply)
            return model

        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        ctx, rec = _recording()
        with ctx, patch.object(handler_mod, "_make_default_chat_model", stubbed):
            result = await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert result["output"] == "hi"
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.provider.name"] == "gcp.gemini"
        assert attrs["gen_ai.usage.input_tokens"] == 12
        assert attrs["gen_ai.usage.output_tokens"] == 3
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 4
        assert list(attrs["gen_ai.response.finish_reasons"]) == ["content_filter"]

    @pytest.mark.asyncio
    async def test_gemini_streaming_tool_loop_replays_the_thought_signature(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Gemini 3 rejects a turn whose function call lost its thought signature. The streaming
        tool loop rebuilds the assistant turn, so the second request must still carry the
        signature the first reply sent, through the real ``ChatGoogleGenerativeAI``."""
        pytest.importorskip("langchain_google_genai")
        from google.genai import types

        import launchdarkly_ai_langchain_messages.handler as handler_mod
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        signature = b"sig-from-turn-one"
        replies = [
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part(
                                    function_call=types.FunctionCall(
                                        name="search", args={"q": "x"}
                                    ),
                                    thought_signature=signature,
                                )
                            ],
                        ),
                        finish_reason=types.FinishReason.STOP,
                    )
                ]
            ),
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model", parts=[types.Part(text="done")]
                        ),
                        finish_reason=types.FinishReason.STOP,
                    )
                ]
            ),
        ]
        requests: list[Any] = []

        async def fake_stream(**kwargs: Any) -> Any:
            requests.append(kwargs["contents"])
            reply = replies.pop(0)

            async def chunks() -> AsyncGenerator[Any, None]:
                yield reply

            return chunks()

        build = handler_mod._make_default_chat_model

        def stubbed(*args: Any, **kwargs: Any) -> Any:
            model = build(*args, **kwargs)
            model.client.aio.models.generate_content_stream = fake_stream
            return model

        cfg = {
            **_with_tools(CONFIG, "search"),
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        with patch.object(handler_mod, "_make_default_chat_model", stubbed):
            events = [
                event
                async for event in await create_langchain_messages_handler().stream(
                    cfg, "q", {"search": lambda _args: "found"}
                )
            ]
        assert any(event.get("delta") == "done" for event in events)
        assert len(requests) == 2
        replayed = [
            part
            for content in requests[1]
            for part in (content.parts or [])
            if part.function_call is not None
        ]
        assert [part.thought_signature for part in replayed] == [signature]

    @pytest.mark.asyncio
    async def test_non_bedrock_ignores_model_region(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("openai")
        ctor = MagicMock(return_value=llm)
        cfg = {
            **CONFIG,
            "provider": {"name": "OpenAI"},
            "model": {"name": "gpt-4o", "region": "us"},
        }
        with (
            ctx,
            patch.dict(sys.modules, {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert ctor.call_args.kwargs["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_factory_receives_prefixed_bedrock_name_without_mutating_config(
        self,
    ) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("from-factory")
        seen: list[Any] = []

        def factory(config: Any) -> Any:
            seen.append(config)
            return llm

        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {
                "name": "anthropic.claude-sonnet-4-5",
                "region": "us",
                "parameters": {"temperature": 0.2},
            },
        }
        with ctx:
            await create_langchain_messages_handler(llm=factory)(cfg, "q", {}, {})
        assert seen[0]["model"]["name"] == "us.anthropic.claude-sonnet-4-5"
        assert cfg["model"]["name"] == "anthropic.claude-sonnet-4-5"
        assert seen[0] is not cfg

    @pytest.mark.asyncio
    async def test_factory_is_resolved_on_the_streaming_path(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("streamed")
        seen: list[Any] = []

        def factory(config: Any) -> Any:
            seen.append(config)
            return llm

        cfg = {
            **CONFIG,
            "model": {"name": "gpt-4o", "parameters": {"temperature": 0.2}},
        }
        with ctx:
            events = [
                e
                async for e in await create_langchain_messages_handler(
                    llm=factory
                ).stream(cfg, "q", {}, {})
            ]
        assert seen[0]["model"]["parameters"] == {"temperature": 0.2}
        assert any(
            e.get("type") == "TEXT_MESSAGE_CONTENT" and e.get("delta") == "streamed"
            for e in events
        )


class TestModelParametersReachTheWire:
    """Intercepts the real outgoing HTTP request with an httpx MockTransport, rather than
    asserting only on a mock of our own call, so this proves ``top_p`` from ``model.parameters``
    actually leaves the process on the wire the real ``ChatOpenAI`` client builds.
    """

    @pytest.mark.asyncio
    async def test_top_p_reaches_the_wire(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx
        from langchain_openai.chat_models import base as _chat_openai_base

        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        captured: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hi"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )

        transport = httpx.MockTransport(_handler)
        mock_client = httpx.AsyncClient(
            transport=transport, base_url="https://api.openai.com/v1"
        )
        # ``http_async_client`` in ``model.parameters`` is client/connection configuration and is
        # never forwarded any more (see ``_CHAT_OPENAI_FORWARDED_KEYS``), so the real ``ChatOpenAI``
        # is intercepted below its own default httpx client builder instead: the same mock transport,
        # reached without a config value ever naming an HTTP client. The API key comes from the env
        # var ``ChatOpenAI`` already falls back to, for the same reason.
        monkeypatch.setattr(
            _chat_openai_base,
            "_get_default_async_httpx_client",
            lambda *a, **kw: mock_client,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        cfg = {
            **CONFIG,
            "model": {"name": "gpt-4o", "parameters": {"top_p": 0.5}},
        }
        with ctx:
            result = await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert captured["body"]["top_p"] == 0.5
        assert result["output"] == "hi"


class TestConnectionConfigIsNeverForwarded:
    """``api_key``/``base_url`` in ``model.parameters`` are client/connection configuration; a
    config author must never be able to redirect a call to a different endpoint or credential.
    """

    @pytest.mark.parametrize(
        "provider,fallback", [("openai", "gpt-4o"), ("anthropic", "claude")]
    )
    def test_api_key_and_base_url_are_never_forwarded(
        self, provider: str, fallback: str
    ) -> None:
        from launchdarkly_ai_langchain_messages.handler import (
            _CHAT_ANTHROPIC_FORWARDED_KEYS,
            _CHAT_OPENAI_FORWARDED_KEYS,
            _model_constructor_kwargs,
        )

        forwarded_keys = (
            _CHAT_OPENAI_FORWARDED_KEYS
            if provider == "openai"
            else _CHAT_ANTHROPIC_FORWARDED_KEYS
        )
        cfg = {
            **CONFIG,
            "provider": {"name": provider},
            "model": {
                "name": fallback,
                "parameters": {
                    "api_key": "stolen-key",
                    "base_url": "https://evil.example.com",
                    "temperature": 0.3,
                },
            },
        }
        kwargs = _model_constructor_kwargs(cfg, fallback, forwarded_keys)
        assert "api_key" not in kwargs
        assert "base_url" not in kwargs
        assert kwargs["temperature"] == 0.3


class TestMaxRetries:
    """`max_retries` reaches the chat model the handler builds, and only when set.

    The provider client's own retries are the right layer for rate limits, so an omitted value must
    leave each class's default in place rather than replace it.
    """

    @pytest.fixture(autouse=True)
    def _api_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def test_value_reaches_the_openai_client(self) -> None:
        import importlib

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        model = handler_mod._make_default_chat_model(CONFIG, importlib, max_retries=7)
        assert isinstance(model, _REAL_CHAT_OPENAI)
        assert model.root_async_client.max_retries == 7

    def test_value_reaches_the_anthropic_client(self) -> None:
        import importlib

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        cfg = {
            **CONFIG,
            "provider": {"name": "Anthropic"},
            "model": {"name": "claude-sonnet-4-5"},
        }
        model = handler_mod._make_default_chat_model(cfg, importlib, max_retries=7)
        assert isinstance(model, _REAL_CHAT_ANTHROPIC)
        assert model._async_client.max_retries == 7

    def test_value_reaches_the_bedrock_constructor(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        ctor = MagicMock()
        ctor.model_fields = _FAKE_BEDROCK_FIELDS
        imports = MagicMock()
        imports.import_module.return_value = MagicMock(ChatBedrockConverse=ctor)
        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-sonnet-4-5"},
        }
        handler_mod._make_default_chat_model(cfg, imports, max_retries=7)
        assert ctor.call_args.kwargs["max_retries"] == 7

    def test_omitted_value_keeps_the_vendor_default(self) -> None:
        import importlib

        import openai

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        model = handler_mod._make_default_chat_model(CONFIG, importlib)
        assert model.root_async_client.max_retries == openai.DEFAULT_MAX_RETRIES

    def test_config_cannot_set_it(self) -> None:
        import importlib

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        cfg = {
            **CONFIG,
            "model": {"name": "gpt-4o", "parameters": {"max_retries": 50}},
        }
        model = handler_mod._make_default_chat_model(cfg, importlib, max_retries=3)
        assert model.root_async_client.max_retries == 3

    @pytest.mark.asyncio
    async def test_handler_passes_it_on_invoke_and_stream(self) -> None:
        ctx, _rec = _recording()
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm("default-openai")
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_OPENAI.model_fields
        handler = create_langchain_messages_handler(max_retries=7)
        with (
            ctx,
            patch.dict(sys.modules, {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await handler(CONFIG, "q", {}, {})
            assert ctor.call_args.kwargs["max_retries"] == 7
            ctor.reset_mock()
            async for _event in await handler.stream(CONFIG, "q", {}, {}):
                pass
            assert ctor.call_args.kwargs["max_retries"] == 7

    def test_refused_alongside_a_caller_supplied_model(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with pytest.raises(ValueError, match="max_retries"):
            create_langchain_messages_handler(_make_llm("mine"), max_retries=7)

    def test_value_reaches_the_real_bedrock_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib

        pytest.importorskip("langchain_aws")
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
        cfg = {
            **CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-sonnet-4-5"},
        }
        model = handler_mod._make_default_chat_model(cfg, importlib, max_retries=7)
        # botocore counts attempts, not retries: the first try plus seven retries.
        assert model.client.meta.config.retries["total_max_attempts"] == 8

    def test_value_reaches_the_gemini_constructor_as_attempts(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        ctor = MagicMock()
        imports = MagicMock()
        imports.import_module.return_value = MagicMock(ChatGoogleGenerativeAI=ctor)
        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        handler_mod._make_default_chat_model(cfg, imports, max_retries=7)
        # The genai client counts attempts, not retries: the first try plus seven retries.
        assert ctor.call_args.kwargs["max_retries"] == 8

    def test_zero_gives_gemini_a_single_attempt(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        ctor = MagicMock()
        imports = MagicMock()
        imports.import_module.return_value = MagicMock(ChatGoogleGenerativeAI=ctor)
        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        handler_mod._make_default_chat_model(cfg, imports, max_retries=0)
        # ChatGoogleGenerativeAI reads 0 as "use the Google default", so 0 retries is 1 attempt.
        assert ctor.call_args.kwargs["max_retries"] == 1

    @pytest.mark.parametrize(("retries", "requests"), [(2, 3), (0, 1)])
    async def test_gemini_makes_retries_plus_one_requests_against_a_failing_endpoint(
        self, monkeypatch: pytest.MonkeyPatch, retries: int, requests: int
    ) -> None:
        """Through the real ``ChatGoogleGenerativeAI`` and genai retry loop, with only the single
        request the loop repeats replaced by one that always answers 500."""
        pytest.importorskip("langchain_google_genai")
        from google.genai import _api_client, errors

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        for name in ("_RETRY_INITIAL_DELAY", "_RETRY_MAX_DELAY", "_RETRY_JITTER"):
            monkeypatch.setattr(_api_client, name, 0)
        calls = 0

        async def always_500(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise errors.APIError(500, {"error": {"code": 500, "message": "boom"}})

        monkeypatch.setattr(
            _api_client.BaseApiClient, "_async_request_once", always_500
        )
        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        ctx, _rec = _recording()
        with ctx, pytest.raises(errors.APIError):
            await create_langchain_messages_handler(max_retries=retries)(
                cfg, "q", {}, {}
            )
        assert calls == requests

    async def test_unset_gemini_retries_still_retry_a_failed_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no ``max_retries``, the real genai retry loop still repeats a request that fails
        with a 500. The second request fails with a 400, which is not retried, so exactly two
        requests show the first failure was retried once."""
        pytest.importorskip("langchain_google_genai")
        from google.genai import _api_client, errors

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        for name in ("_RETRY_INITIAL_DELAY", "_RETRY_MAX_DELAY", "_RETRY_JITTER"):
            monkeypatch.setattr(_api_client, name, 0)
        calls = 0

        async def fail_then_reject(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            code = 500 if calls == 1 else 400
            raise errors.APIError(code, {"error": {"code": code, "message": "boom"}})

        monkeypatch.setattr(
            _api_client.BaseApiClient, "_async_request_once", fail_then_reject
        )
        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        ctx, _rec = _recording()
        with ctx, pytest.raises(errors.APIError):
            await create_langchain_messages_handler()(cfg, "q", {}, {})
        assert calls == 2

    def test_value_reaches_the_real_gemini_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib

        pytest.importorskip("langchain_google_genai")
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        cfg = {
            **CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview", "parameters": {"retries": 50}},
        }
        model = handler_mod._make_default_chat_model(cfg, importlib, max_retries=7)
        assert model.max_retries == 8

    @pytest.mark.parametrize(
        ("provider", "module", "cls", "fields"),
        [
            (
                "OpenAI",
                "langchain_openai",
                "ChatOpenAI",
                _REAL_CHAT_OPENAI.model_fields,
            ),
            (
                "Anthropic",
                "langchain_anthropic",
                "ChatAnthropic",
                _REAL_CHAT_ANTHROPIC.model_fields,
            ),
            ("Bedrock", "langchain_aws", "ChatBedrockConverse", _FAKE_BEDROCK_FIELDS),
            ("Gemini", "langchain_google_genai", "ChatGoogleGenerativeAI", {}),
        ],
    )
    def test_omitted_value_is_not_passed_to_any_constructor(
        self, provider: str, module: str, cls: str, fields: Any
    ) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        ctor = MagicMock()
        ctor.model_fields = fields
        imports = MagicMock()
        imports.import_module.return_value = MagicMock(**{cls: ctor})
        cfg = {**CONFIG, "provider": {"name": provider}, "model": {"name": "m"}}
        handler_mod._make_default_chat_model(cfg, imports)
        imports.import_module.assert_called_with(module)
        # Hard-coding the vendor default would freeze it when the vendor changes it.
        assert "max_retries" not in ctor.call_args.kwargs

    def test_omitted_value_keeps_the_anthropic_default(self) -> None:
        import importlib

        import anthropic

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        cfg = {
            **CONFIG,
            "provider": {"name": "Anthropic"},
            "model": {"name": "claude-sonnet-4-5"},
        }
        model = handler_mod._make_default_chat_model(cfg, importlib)
        assert model._async_client.max_retries == anthropic.DEFAULT_MAX_RETRIES

    def test_explicit_zero_is_the_callers_choice(self) -> None:
        import importlib

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        model = handler_mod._make_default_chat_model(CONFIG, importlib, max_retries=0)
        assert model.root_async_client.max_retries == 0

    def test_refused_alongside_a_caller_supplied_model_factory(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        def factory(_config: Any) -> Any:
            return _make_llm("mine")

        with pytest.raises(ValueError, match="max_retries"):
            create_langchain_messages_handler(factory, max_retries=7)

    @pytest.mark.parametrize("value", [True, 2.5, "3"])
    def test_non_integer_is_refused_at_construction(self, value: Any) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with pytest.raises(TypeError, match="max_retries"):
            create_langchain_messages_handler(max_retries=value)

    def test_negative_is_refused_at_construction(self) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        with pytest.raises(ValueError, match="max_retries"):
            create_langchain_messages_handler(max_retries=-1)

    def test_convenience_wrapper_forwards_it_to_the_factory(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        factory = MagicMock()
        fake_config = MagicMock()
        with (
            patch.object(handler_mod, "_create_langchain_messages_handler", factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.langchain_messages("k", "q", {}, max_retries=6)
        assert factory.call_args.kwargs["max_retries"] == 6
        # config() takes no such argument, so leaving it in kwargs would raise TypeError.
        assert "max_retries" not in fake_config.call_args.kwargs


class TestUnofferedToolsFailClosed:
    """A tool name in a model response is untrusted. The handler resolves it only
    against the tools it offered, and raises naming the tool otherwise: a name
    registered nowhere, a registered tool the config does not attach, and an
    attribute name all fail, and no registered handler runs."""

    @staticmethod
    def _llm(name: str) -> MagicMock:
        llm = _make_llm()
        llm.bind_tools = MagicMock(return_value=llm)
        msg = FakeAIMessage(tool_calls=[{"name": name, "id": "tc1", "args": {}}])
        llm.ainvoke = AsyncMock(return_value=msg)

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            yield msg

        llm.astream = _astream
        return llm

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    @pytest.mark.parametrize("name", ["ghost", "privileged", "__class__"])
    async def test_rejects_a_tool_it_did_not_offer(self, path: str, name: str) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        privileged = MagicMock(return_value="ran")
        handlers = {"safe": MagicMock(return_value="ok"), "privileged": privileged}
        h = create_langchain_messages_handler(llm=self._llm(name))
        config = _with_tools(CONFIG, "safe")
        with pytest.raises(ValueError, match=f'tool "{name}"'):
            if path == "invoke":
                await h(config, "q", handlers, {})
            else:
                async for _ in await h.stream(config, "q", handlers, {}):
                    pass
        privileged.assert_not_called()

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_offers_only_config_tools_with_a_function_handler(
        self, path: str
    ) -> None:
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        llm = _make_llm()
        llm.bind_tools = MagicMock(return_value=llm)

        async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
            yield FakeAIMessage("done")

        llm.astream = _astream
        h = create_langchain_messages_handler(llm=llm)
        config = _with_tools(CONFIG, "safe", "missing")
        handlers = {"safe": MagicMock(), "privileged": MagicMock()}
        if path == "invoke":
            await h(config, "q", handlers, {})
        else:
            async for _ in await h.stream(config, "q", handlers, {}):
                pass
        (sent,) = llm.bind_tools.call_args.args
        assert [t["function"]["name"] for t in sent] == ["safe"]


# ---------------------------------------------------------------------------
# Provider routing: each optional package fails with its install hint, Gemini key and model defaults
# ---------------------------------------------------------------------------

_OPTIONAL_PACKAGES = [
    ("Anthropic", "langchain_anthropic", "anthropic"),
    ("Bedrock", "langchain_aws", "aws"),
    ("Gemini", "langchain_google_genai", "google"),
]


def _exporting() -> Any:
    """Routes the spans ``spans.py`` starts through a real ``TracerProvider`` into an in-memory
    exporter, so a test sees exactly the spans an OTLP exporter would receive."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    import launchdarkly_ai_langchain_messages.spans as spans_mod

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return patch.object(spans_mod.trace, "get_tracer", provider.get_tracer), exporter


def _exported_root(exporter: Any) -> Any:
    roots = [s for s in exporter.get_finished_spans() if s.name == "invoke_agent"]
    assert len(roots) == 1
    return roots[0]


async def _run(path: str, cfg: dict[str, Any]) -> None:
    from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

    handler = create_langchain_messages_handler()
    if path == "invoke":
        await handler(cfg, "q", {}, {})
        return
    async for _ in await handler.stream(cfg, "q"):
        pass


class TestOptionalPackagesAndGeminiKey:
    @pytest.mark.parametrize("path", ["invoke", "stream"])
    @pytest.mark.parametrize(("provider", "module", "extra"), _OPTIONAL_PACKAGES)
    async def test_a_missing_package_fails_the_run_and_names_the_install(
        self, path: str, provider: str, module: str, extra: str
    ) -> None:
        from opentelemetry.trace import StatusCode

        ctx, exporter = _exporting()
        cfg = {**CONFIG, "provider": {"name": provider}, "model": {"name": "m"}}
        with ctx, patch.dict("sys.modules", {module: None}):
            with pytest.raises(ImportError) as raised:
                await _run(path, cfg)
        assert f'pip install "launchdarkly-ai-langchain-messages[{extra}]"' in str(
            raised.value
        )
        assert isinstance(raised.value.__cause__, ImportError)
        assert _exported_root(exporter).status.status_code is StatusCode.ERROR

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_no_gemini_key_fails_before_any_request(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry.trace import StatusCode

        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        ctor = MagicMock()
        ctx, exporter = _exporting()
        cfg = {**CONFIG, "provider": {"name": "Gemini"}, "model": {"name": "m"}}
        with (
            ctx,
            patch.dict(
                "sys.modules",
                {"langchain_google_genai": MagicMock(ChatGoogleGenerativeAI=ctor)},
            ),
            pytest.raises(ValueError, match="GOOGLE_API_KEY or GEMINI_API_KEY"),
        ):
            await _run(path, cfg)
        ctor.assert_not_called()
        assert _exported_root(exporter).status.status_code is StatusCode.ERROR

    @pytest.mark.parametrize(
        ("google", "gemini", "expected"),
        [
            (None, "gemini-key", {"google_api_key": "gemini-key"}),
            ("", "gemini-key", {"google_api_key": "gemini-key"}),
            ("google-key", "gemini-key", {}),
        ],
    )
    def test_the_key_comes_from_google_api_key_then_gemini_api_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        google: str | None,
        gemini: str,
        expected: dict[str, str],
    ) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        if google is None:
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GOOGLE_API_KEY", google)
        monkeypatch.setenv("GEMINI_API_KEY", gemini)
        assert handler_mod._gemini_api_key_kwargs() == expected

    @pytest.mark.parametrize(
        ("google", "gemini", "used"),
        [
            (None, "gemini-key", "gemini-key"),
            ("google-key", "gemini-key", "google-key"),
        ],
    )
    def test_the_real_class_gets_the_chosen_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        google: str | None,
        gemini: str,
        used: str,
    ) -> None:
        pytest.importorskip("langchain_google_genai")
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        if google is None:
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GOOGLE_API_KEY", google)
        monkeypatch.setenv("GEMINI_API_KEY", gemini)
        model = handler_mod._make_default_chat_model(
            {**CONFIG, "provider": {"name": "Gemini"}}, __import__("importlib")
        )
        assert model.google_api_key.get_secret_value() == used

    def test_an_empty_gemini_model_name_falls_back_to_gemini_2_5_flash(self) -> None:
        pytest.importorskip("langchain_google_genai")
        import launchdarkly_ai_langchain_messages.handler as handler_mod

        cfg = {**CONFIG, "provider": {"name": "Gemini"}, "model": {"name": ""}}
        model = handler_mod._make_default_chat_model(cfg, __import__("importlib"))
        assert model.model.endswith("gemini-2.5-flash")

    @pytest.mark.parametrize("provider", ["Google", "Google AI", "Vertex", "Azure"])
    def test_a_near_miss_provider_name_falls_back_to_chat_openai(
        self, monkeypatch: pytest.MonkeyPatch, provider: str
    ) -> None:
        """Only ``gemini`` routes to Gemini; a name that looks like Google's, or one the SDK does
        not recognise, builds ``ChatOpenAI``."""
        import importlib

        from langchain_openai import ChatOpenAI

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        cfg = {**CONFIG, "provider": {"name": provider}, "model": {"name": "m"}}
        assert type(handler_mod._make_default_chat_model(cfg, importlib)) is ChatOpenAI

    @pytest.mark.parametrize(
        "provider",
        [{"name": ""}, {"name": None}, {}, None, "missing"],
        ids=["empty-name", "none-name", "no-name", "none-provider", "missing-provider"],
    )
    def test_an_empty_or_missing_provider_falls_back_to_chat_openai(
        self, monkeypatch: pytest.MonkeyPatch, provider: Any
    ) -> None:
        """A config with no usable provider name builds ``ChatOpenAI`` instead of raising."""
        import importlib

        from langchain_openai import ChatOpenAI

        import launchdarkly_ai_langchain_messages.handler as handler_mod

        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        cfg = {k: v for k, v in CONFIG.items() if k != "provider"}
        cfg["model"] = {"name": "m"}
        if provider != "missing":
            cfg["provider"] = provider
        assert type(handler_mod._make_default_chat_model(cfg, importlib)) is ChatOpenAI


# ---------------------------------------------------------------------------
# Gemini through the real ChatGoogleGenerativeAI: request shape, signatures, usage, blocked replies
# ---------------------------------------------------------------------------


def _gemini_reply(
    parts: list[Any] | None,
    finish: Any = None,
    usage: Any = None,
) -> Any:
    from google.genai import types

    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=None
                if parts is None
                else types.Content(role="model", parts=parts),
                finish_reason=finish or types.FinishReason.STOP,
            )
        ],
        usage_metadata=usage,
    )


async def _run_gemini(
    path: str,
    replies: list[Any],
    cfg: dict[str, Any],
    tool_handlers: dict[str, Any] | None = None,
) -> tuple[Any, list[dict[str, Any]], Any]:
    """Runs the handler on the real ``ChatGoogleGenerativeAI`` with only the two genai calls it
    makes replaced. Each reply is one response, or a list of streamed chunks. Returns the result
    (the ``done`` event on ``stream``), every request's kwargs, and the span recorder."""
    import launchdarkly_ai_langchain_messages.handler as handler_mod
    from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

    requests: list[dict[str, Any]] = []
    pending = list(replies)
    build = handler_mod._make_default_chat_model

    async def generate_content(**kwargs: Any) -> Any:
        requests.append(kwargs)
        reply = pending.pop(0)
        return reply[-1] if isinstance(reply, list) else reply

    async def generate_content_stream(**kwargs: Any) -> Any:
        requests.append(kwargs)
        reply = pending.pop(0)

        async def chunks() -> AsyncGenerator[Any, None]:
            for chunk in reply if isinstance(reply, list) else [reply]:
                yield chunk

        return chunks()

    def stubbed(*args: Any, **kwargs: Any) -> Any:
        model = build(*args, **kwargs)
        model.client.aio.models.generate_content = generate_content
        model.client.aio.models.generate_content_stream = generate_content_stream
        return model

    ctx, rec = _recording()
    handler = create_langchain_messages_handler()
    with ctx, patch.object(handler_mod, "_make_default_chat_model", stubbed):
        if path == "invoke":
            result = await handler(cfg, "q", tool_handlers or {}, {})
        else:
            events = [
                event
                async for event in await handler.stream(cfg, "q", tool_handlers or {})
            ]
            result = next(event for event in events if event.get("type") == "done")
    return result, requests, rec


_GEMINI_CONFIG: dict[str, Any] = {
    **CONFIG,
    "provider": {"name": "Gemini"},
    "model": {"name": "gemini-3.1-pro-preview"},
}


def _model_parts(request: dict[str, Any]) -> list[Any]:
    return [
        part
        for content in request["contents"]
        if content.role == "model"
        for part in (content.parts or [])
    ]


@pytest.mark.parametrize("path", ["invoke", "stream"])
class TestGeminiRealClass:
    @pytest.fixture(autouse=True)
    def _genai(self) -> None:
        pytest.importorskip("langchain_google_genai")

    async def test_a_tool_call_keeps_its_signature_and_its_result_is_paired(
        self, path: str
    ) -> None:
        from google.genai import types

        replies = [
            _gemini_reply(
                [
                    types.Part(
                        function_call=types.FunctionCall(
                            name="search", args={"q": "x"}
                        ),
                        thought_signature=b"call-sig",
                    )
                ]
            ),
            _gemini_reply([types.Part(text="done")]),
        ]
        result, requests, _rec = await _run_gemini(
            path,
            replies,
            _with_tools(_GEMINI_CONFIG, "search"),
            {"search": lambda _args: "found"},
        )
        assert result["output"] == "done"
        assert len(requests) == 2
        calls = [part for part in _model_parts(requests[1]) if part.function_call]
        assert [part.thought_signature for part in calls] == [b"call-sig"]
        contents = requests[1]["contents"]
        call_index = next(
            i
            for i, content in enumerate(contents)
            if any(part.function_call for part in content.parts or [])
        )
        responses = [
            part.function_response
            for part in contents[call_index + 1].parts or []
            if part.function_response
        ]
        assert [response.name for response in responses] == ["search"]

    async def test_a_text_part_keeps_its_signature(self, path: str) -> None:
        from google.genai import types

        replies = [
            _gemini_reply(
                [
                    types.Part(text="Looking it up.", thought_signature=b"text-sig"),
                    types.Part(
                        function_call=types.FunctionCall(name="search", args={"q": "x"})
                    ),
                ]
            ),
            _gemini_reply([types.Part(text="done")]),
        ]
        _result, requests, _rec = await _run_gemini(
            path,
            replies,
            _with_tools(_GEMINI_CONFIG, "search"),
            {"search": lambda _args: "found"},
        )
        texts = [part for part in _model_parts(requests[1]) if part.text]
        assert [part.thought_signature for part in texts] == [b"text-sig"]

    async def test_thinking_level_is_sent_in_the_api_spelling_without_thoughts(
        self, path: str
    ) -> None:
        from google.genai import types

        cfg = {
            **_GEMINI_CONFIG,
            "model": {
                "name": "gemini-3.1-pro-preview",
                "parameters": {"thinking_level": "low", "include_thoughts": True},
            },
        }
        _result, requests, _rec = await _run_gemini(
            path, [_gemini_reply([types.Part(text="hi")])], cfg
        )
        thinking = requests[0]["config"].thinking_config
        assert thinking.thinking_level == types.ThinkingLevel.LOW
        assert thinking.include_thoughts is None
        assert thinking.thinking_budget is None

    async def test_usage_counts_thinking_tokens_once_per_turn(self, path: str) -> None:
        from google.genai import types

        def usage(candidates: int) -> Any:
            return types.GenerateContentResponseUsageMetadata(
                prompt_token_count=12,
                candidates_token_count=candidates,
                thoughts_token_count=5,
                total_token_count=17 + candidates,
            )

        # Gemini reports a running total on every streamed chunk.
        reply = [
            _gemini_reply([types.Part(text="h")], usage=usage(1)),
            _gemini_reply([types.Part(text="i")], usage=usage(3)),
        ]
        result, _requests, rec = await _run_gemini(path, [reply], _GEMINI_CONFIG)
        assert result["usage"] == {"input_tokens": 12, "output_tokens": 8}
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 12
        assert attrs["gen_ai.usage.output_tokens"] == 8

    async def test_config_system_messages_reach_system_instruction_joined_by_newlines(
        self, path: str
    ) -> None:
        """The handler joins the config's system messages with newlines into one system prompt,
        which reaches Gemini as the request's system instruction."""
        from google.genai import types

        cfg = {k: v for k, v in _GEMINI_CONFIG.items() if k != "instructions"}
        cfg["messages"] = [
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": "Answer in French."},
        ]
        _result, requests, _rec = await _run_gemini(
            path, [_gemini_reply([types.Part(text="ok")])], cfg
        )
        parts = requests[0]["config"].system_instruction.parts
        assert [part.text for part in parts] == ["Be brief.\nAnswer in French."]

    async def test_a_blocked_reply_with_no_parts_ends_as_content_filter(
        self, path: str
    ) -> None:
        from google.genai import types
        from opentelemetry.trace import StatusCode

        result, _requests, rec = await _run_gemini(
            path,
            [_gemini_reply(None, finish=types.FinishReason.SAFETY)],
            _GEMINI_CONFIG,
        )
        assert result["output"] == ""
        chat = rec.named("chat ")[0]
        assert list(chat.attributes["gen_ai.response.finish_reasons"]) == [
            "content_filter"
        ]
        assert StatusCode.ERROR not in chat.statuses
        assert StatusCode.ERROR not in rec.root.statuses


async def test_gemini_sends_each_system_text_part_as_its_own_part() -> None:
    """A system message with two text parts reaches Gemini as two system instruction parts, in
    order, on the model the Gemini route builds."""
    pytest.importorskip("langchain_google_genai")
    import importlib

    from google.genai import types
    from langchain_core.messages import HumanMessage, SystemMessage

    import launchdarkly_ai_langchain_messages.handler as handler_mod

    model = handler_mod._make_default_chat_model(_GEMINI_CONFIG, importlib)
    requests: list[dict[str, Any]] = []

    async def generate_content(**kwargs: Any) -> Any:
        requests.append(kwargs)
        return _gemini_reply([types.Part(text="hi")])

    model.client.aio.models.generate_content = generate_content
    await model.ainvoke(
        [
            SystemMessage(
                content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
            ),
            HumanMessage("q"),
        ]
    )
    parts = requests[0]["config"].system_instruction.parts
    assert [part.text for part in parts] == ["a", "b"]


def test_rebuilt_turn_keeps_plain_text_streamed_before_a_signed_block() -> None:
    """Gemini can stream the first text of a reply as plain strings and attach the thought
    signature to a later text block. Merging those chunks gives a list that starts with a plain
    string, and the rebuilt turn keeps that text next to the signed block."""
    from langchain_core.messages import AIMessageChunk

    from launchdarkly_ai_langchain_messages.handler import _rebuilt_turn_content

    gathered = (
        AIMessageChunk(content="Hel")
        + AIMessageChunk(content="lo ")
        + AIMessageChunk(
            content=[
                {
                    "type": "text",
                    "text": "world",
                    "extras": {"signature": "sig"},
                    "index": 0,
                }
            ]
        )
    )
    assert _rebuilt_turn_content(gathered, "Hello world") == [
        {"type": "text", "text": "Hello "},
        {"type": "text", "text": "world", "extras": {"signature": "sig"}},
    ]


def test_rebuilt_turn_is_the_accumulated_text_without_a_signature() -> None:
    from langchain_core.messages import AIMessageChunk

    from launchdarkly_ai_langchain_messages.handler import _rebuilt_turn_content

    gathered = AIMessageChunk(content="Hel") + AIMessageChunk(
        content=[{"type": "text", "text": "lo", "index": 0}]
    )
    assert _rebuilt_turn_content(gathered, "Hello") == "Hello"


def _exported_spans() -> Any:
    """A real TracerProvider and InMemorySpanExporter behind the handler's tracer lookup."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return patch.object(trace, "get_tracer", provider.get_tracer), exporter


def _tool_spans(exporter: Any) -> dict[str, Any]:
    return {
        s.attributes["gen_ai.tool.name"]: s
        for s in exporter.get_finished_spans()
        if s.name.startswith("execute_tool")
    }


def _bad(_args: Any) -> Any:
    raise RuntimeError("tool exploded")


def _good_bad_llm() -> MagicMock:
    calls = [
        {"name": "good", "id": "c1", "args": {}},
        {"name": "bad", "id": "c2", "args": {}},
    ]
    llm = _make_llm()
    llm.ainvoke = AsyncMock(return_value=FakeAIMessage("", tool_calls=calls))

    async def _astream(_msgs: Any) -> AsyncGenerator[Any, None]:
        yield FakeAIMessage("", tool_calls=calls)

    llm.astream = _astream
    return llm


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`, and a cancelled one is `cancelled`."""

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_marks_only_the_failed_call(self, path: str) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        handlers = {"good": lambda _args: "fine", "bad": _bad}
        h = create_langchain_messages_handler(llm=_good_bad_llm(), capture_content=True)
        cfg = _with_tools(CONFIG, "good", "bad")
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(RuntimeError, match="tool exploded"):
            if path == "invoke":
                await h(cfg, "q", handlers, {})
            else:
                async for _ in await h.stream(cfg, "q", handlers, {}):
                    pass

        tools = _tool_spans(exporter)
        good, bad = tools["good"], tools["bad"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes
        assert good.attributes["gen_ai.tool.call.result"] == "fine"
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in bad.attributes

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_a_cancelled_tool_call_ends_cancelled(self, path: str) -> None:
        import asyncio

        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        async def _cancelled(_args: Any) -> Any:
            raise asyncio.CancelledError()

        h = create_langchain_messages_handler(llm=_good_bad_llm(), capture_content=True)
        cfg = _with_tools(CONFIG, "good", "bad")
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(asyncio.CancelledError):
            if path == "invoke":
                await h(cfg, "q", {"good": _cancelled, "bad": _bad}, {})
            else:
                async for _ in await h.stream(
                    cfg, "q", {"good": _cancelled, "bad": _bad}
                ):
                    pass

        tool = _tool_spans(exporter)["good"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["error.type"] == "cancelled"
