"""
Tests for launchdarkly-ai-openai-messages handler.
Covers the generic handler tests.
Reference: TELEMETRY-CONTRACT.md
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from tests.forwarding_spec import (
    OPENAI_MESSAGES,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import (
    NEVER_FORWARDED_BAG,
    NEVER_FORWARDED_KEYS,
    find_leaks,
)

CONFIG = {
    "model": {"name": "gpt-4o"},
    "provider": {"name": "OpenAI"},
    "instructions": "Be helpful.",
}


def _message_item(text: str) -> MagicMock:
    item = MagicMock()
    item.type = "message"
    item.role = "assistant"
    block = MagicMock()
    block.type = "output_text"
    block.text = text
    item.content = [block]
    return item


def _function_call_item(
    name: str, call_id: str = "call_1", args: dict | None = None
) -> MagicMock:
    item = MagicMock()
    item.type = "function_call"
    item.name = name
    item.call_id = call_id
    item.arguments = json.dumps(args or {})
    return item


def _make_response(
    output_text: str = "Hello",
    tool_calls: list[Any] | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
    resp_id: str = "resp-1",
    model: str = "gpt-4o",
    status: str = "completed",
    include_output_message: bool = True,
    cache_read: int | None = None,
) -> MagicMock:
    r = MagicMock()
    r.id = resp_id
    r.model = model
    r.output_text = output_text
    r.status = status
    r.incomplete_details = None
    r.usage = MagicMock()
    r.usage.input_tokens = input_tokens
    r.usage.output_tokens = output_tokens
    if cache_read is not None:
        r.usage.input_tokens_details = MagicMock(cached_tokens=cache_read)
    else:
        r.usage.input_tokens_details = MagicMock(cached_tokens=0)
    items: list[MagicMock] = []
    for tc in tool_calls or []:
        items.append(_function_call_item(tc["name"], tc["call_id"], tc.get("args", {})))
    if not tool_calls and include_output_message and output_text:
        items.append(_message_item(output_text))
    r.output = items
    return r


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


CONFIG_WITH_TOOL = _with_tools(CONFIG, "myTool")


@pytest.fixture
def mock_openai(mocker):
    mock_client = MagicMock()
    mock_client.responses = MagicMock()
    mock_client.responses.create = AsyncMock(return_value=_make_response())
    mocker.patch("openai.AsyncOpenAI", return_value=mock_client)
    return mock_client


# ---------------------------------------------------------------------------
# Factory function and metadata
# ---------------------------------------------------------------------------


class TestFactory:
    def test_returns_callable(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        assert callable(h)

    def test_attaches_provides_for(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        assert h.provides_for is not None

    def test_provides_for_values_are_correct(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        assert h.provides_for == ("OpenAI", "messages")

    def test_multiple_calls_return_independent_instances(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h1 = create_openai_messages_handler()
        h2 = create_openai_messages_handler()
        assert h1 is not h2


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    async def test_path_a_instructions(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "hi", {}, {})
        call_kwargs = mock_openai.responses.create.call_args.kwargs
        msgs = call_kwargs["input"]
        assert any(
            m.get("role") == "system" and "Be helpful" in m.get("content", "")
            for m in msgs
        )

    async def test_path_a_variable_substitution(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {**CONFIG, "instructions": "Hello {{name}}"}
        h = create_openai_messages_handler()
        await h(config, "q", {}, {"name": "Alice"})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        assert any(m.get("content") == "Hello Alice" for m in msgs)

    async def test_path_a_unresolved_placeholder_preserved(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {**CONFIG, "instructions": "Hello {{missing}}"}
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        all_content = " ".join(str(m.get("content", "")) for m in msgs)
        assert "{{missing}}" in all_content

    async def test_path_b_messages_system_extracted(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [
                {"role": "system", "content": "Be a poet"},
                {"role": "user", "content": "Write something"},
            ],
        }
        h = create_openai_messages_handler()
        await h(config, "go", {}, {})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        assert any(
            m.get("role") == "system" and "poet" in m.get("content", "") for m in msgs
        )

    async def test_path_b_variable_substitution_in_messages(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [{"role": "user", "content": "Hello {{name}}"}],
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {"name": "Bob"})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        assert any("Hello Bob" in str(m.get("content", "")) for m in msgs)

    async def test_path_b_user_input_appended_as_final_turn(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [{"role": "assistant", "content": "Hi"}],
        }
        h = create_openai_messages_handler()
        await h(config, "final", {}, {})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        assert msgs[-1].get("content") == "final"

    async def test_path_c_empty_user_input_no_throw(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "", {}, {})

    async def test_path_c_undefined_user_input_no_throw(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, None, {}, {})  # type: ignore[arg-type]

    async def test_path_b_variable_substitution_in_system_message(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [{"role": "system", "content": "Hello {{name}}"}],
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {"name": "World"})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        assert any("Hello World" in str(m.get("content", "")) for m in msgs)

    async def test_path_c_both_instructions_and_messages_messages_wins(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,  # has instructions
            "messages": [{"role": "system", "content": "from-messages"}],
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        all_content = " ".join(str(m.get("content", "")) for m in msgs)
        assert "from-messages" in all_content
        assert "Be helpful" not in all_content


# ---------------------------------------------------------------------------
# Tool conversion
# ---------------------------------------------------------------------------


class TestToolConversion:
    async def test_all_fields_forwarded(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "tools": {
                "search": {
                    "name": "search",
                    "type": "function",
                    "description": "Search the web",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                }
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {name: lambda _: "" for name in config["tools"]}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        tools = kwargs.get("tools", [])
        assert len(tools) == 1
        assert tools[0]["name"] == "search"
        assert tools[0]["description"] == "Search the web"

    async def test_multiple_tools_all_included(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "tools": {
                "t1": {"name": "t1", "type": "function", "parameters": {}},
                "t2": {"name": "t2", "type": "function", "parameters": {}},
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {name: lambda _: "" for name in config["tools"]}, {})
        tools = mock_openai.responses.create.call_args.kwargs.get("tools", [])
        assert len(tools) == 2

    async def test_empty_tools_no_tools_sent(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert "tools" not in kwargs or not kwargs.get("tools")


# ---------------------------------------------------------------------------
# Tool execution loop
# ---------------------------------------------------------------------------


class TestToolExecutionLoop:
    async def test_single_tool_call_then_done(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_resp = _make_response(tool_calls=[{"name": "search", "call_id": "c1"}])
        final_resp = _make_response(output_text="final answer")
        mock_openai.responses.create = AsyncMock(side_effect=[tool_resp, final_resp])
        tool_fn = AsyncMock(return_value="result")
        h = create_openai_messages_handler()
        config = {
            **CONFIG,
            "tools": {
                "search": {"name": "search", "type": "function", "parameters": {}}
            },
        }
        result = await h(config, "q", {"search": tool_fn}, {})
        assert mock_openai.responses.create.call_count == 2
        assert result["output"] == "final answer"

    async def test_tool_not_found_throws(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_resp = _make_response(tool_calls=[{"name": "unknown", "call_id": "c1"}])
        mock_openai.responses.create = AsyncMock(return_value=tool_resp)
        h = create_openai_messages_handler()
        config = {
            **CONFIG,
            "tools": {"other": {"name": "other", "type": "function", "parameters": {}}},
        }
        with pytest.raises(Exception, match="No handler"):
            await h(config, "q", {}, {})

    async def test_tool_handler_throws_propagates(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_resp = _make_response(tool_calls=[{"name": "t1", "call_id": "c1"}])
        mock_openai.responses.create = AsyncMock(return_value=tool_resp)
        fn = AsyncMock(side_effect=RuntimeError("tool failed"))
        h = create_openai_messages_handler()
        config = {
            **CONFIG,
            "tools": {"t1": {"name": "t1", "type": "function", "parameters": {}}},
        }
        with pytest.raises(RuntimeError, match="tool failed"):
            await h(config, "q", {"t1": fn}, {})

    async def test_no_tools_in_config_handler_never_invoked(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_fn = AsyncMock()
        h = create_openai_messages_handler()
        await h(CONFIG, "q", {"t1": tool_fn}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert "tools" not in kwargs or not kwargs.get("tools")
        tool_fn.assert_not_called()

    async def test_multiple_consecutive_tool_calls(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        resp1 = _make_response(tool_calls=[{"name": "t1", "call_id": "c1"}])
        resp2 = _make_response(tool_calls=[{"name": "t2", "call_id": "c2"}])
        resp3 = _make_response(output_text="final")
        mock_openai.responses.create = AsyncMock(side_effect=[resp1, resp2, resp3])
        fn1 = AsyncMock(return_value="r1")
        fn2 = AsyncMock(return_value="r2")
        cfg = {
            **CONFIG,
            "tools": {
                "t1": {"name": "t1", "type": "function", "parameters": {}},
                "t2": {"name": "t2", "type": "function", "parameters": {}},
            },
        }
        h = create_openai_messages_handler()
        result = await h(cfg, "q", {"t1": fn1, "t2": fn2}, {})
        fn1.assert_called_once()
        fn2.assert_called_once()
        assert result["output"] == "final"

    async def test_object_tool_result_reaches_the_model_as_json(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_resp = _make_response(tool_calls=[{"name": "weather", "call_id": "c1"}])
        final_resp = _make_response(output_text="done")
        mock_openai.responses.create = AsyncMock(side_effect=[tool_resp, final_resp])
        tool_fn = AsyncMock(return_value={"temp": 72, "city": "Zürich"})
        cfg = {
            **CONFIG,
            "tools": {
                "weather": {"name": "weather", "type": "function", "parameters": {}}
            },
        }
        await create_openai_messages_handler()(cfg, "q", {"weather": tool_fn}, {})
        second_input = mock_openai.responses.create.call_args_list[1].kwargs["input"]
        outputs = [i for i in second_input if i.get("type") == "function_call_output"]
        assert outputs[0]["output"] == '{"temp":72,"city":"Zürich"}'


# ---------------------------------------------------------------------------
# Telemetry — span recording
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
    import launchdarkly_ai_openai_messages.spans as spans_mod

    recorder = SpanRecorder()
    return patch.object(spans_mod, "trace", recorder), recorder


def _make_tracer_patch(mock_span: MagicMock) -> Any:
    """Kept for the tests that only need to know a span was opened."""
    mock_tracer = MagicMock()
    mock_tracer.start_span = MagicMock(return_value=mock_span)
    mock_trace_mod = MagicMock()
    mock_trace_mod.get_tracer = MagicMock(return_value=mock_tracer)
    return mock_trace_mod, mock_tracer


class TestSpanTree:
    """TELEMETRY-CONTRACT.md section 1."""

    async def test_opens_a_root_span_named_invoke_agent(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert rec.root.name == "invoke_agent"
        assert rec.root.attributes["gen_ai.operation.name"] == "invoke_agent"

    async def test_emits_one_chat_child_per_model_turn(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        chats = rec.named("chat ")
        assert len(chats) == 1
        assert chats[0].name == "chat gpt-4o"
        assert chats[0].attributes["gen_ai.operation.name"] == "chat"
        # Parented to the root, not to nothing.
        assert chats[0].context == ("context-of", rec.root)

    async def test_names_the_chat_span_after_the_requested_model(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        cfg = {**CONFIG, "model": {"name": "gpt-4o-mini"}}
        with ctx:
            await create_openai_messages_handler()(cfg, "q", {}, {})
        assert "chat gpt-4o-mini" in rec.names

    async def test_emits_a_chat_span_per_turn_of_a_tool_loop(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[{"name": "myTool", "call_id": "tu1"}]),
                _make_response(output_text="done"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "result"}, {}
            )
        assert len(rec.named("chat ")) == 2

    async def test_emits_an_execute_tool_span_per_tool_call(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[{"name": "myTool", "call_id": "tu1"}]),
                _make_response(output_text="done"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "result"}, {}
            )
        tools = rec.named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].name == "execute_tool myTool"
        assert tools[0].attributes["gen_ai.operation.name"] == "execute_tool"
        assert tools[0].attributes["gen_ai.tool.name"] == "myTool"
        assert tools[0].attributes["gen_ai.tool.call.id"] == "tu1"

    async def test_tool_spans_are_siblings_of_chat_not_children(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[{"name": "myTool", "call_id": "tu1"}]),
                _make_response(output_text="done"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.named("execute_tool ")[0].context == ("context-of", rec.root)

    async def test_every_span_is_ended(self, mock_openai: MagicMock) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[{"name": "myTool", "call_id": "tu1"}]),
                _make_response(output_text="done"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)


class TestRootSpanAttributes:
    """TELEMETRY-CONTRACT.md sections 2 and 2a."""

    async def test_writes_both_provider_keys_and_the_requested_model(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        attrs = rec.root.attributes
        assert attrs["gen_ai.system"] == "openai"
        assert attrs["gen_ai.provider.name"] == "openai"
        assert attrs["gen_ai.request.model"] == "gpt-4o"

    async def test_response_model_is_the_model_that_answered(
        self, mock_openai: MagicMock
    ) -> None:
        # OpenAI resolves an alias like `gpt-4o` to a dated snapshot. openai-messages is the only
        # handler whose root reports the answering model rather than the requested one. Section 2a.
        mock_openai.responses.create = AsyncMock(
            return_value=_make_response(model="gpt-4o-2024-08-06")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert rec.root.attributes["gen_ai.response.model"] == "gpt-4o-2024-08-06"

    async def test_carries_the_launchdarkly_attributes_and_feature_flag_event(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        variables = {
            "__ld": {
                "configKey": "k",
                "variationKey": "v",
                "runId": "r",
                "graphKey": "g",
            }
        }
        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, variables)
        attrs = rec.root.attributes
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "k"
        assert attrs["launchdarkly.variation.key"] == "v"
        assert attrs["launchdarkly.run.id"] == "r"
        assert attrs["launchdarkly.graph.key"] == "g"
        assert [
            name for name, _ in rec.root.events if not name.startswith("gen_ai.content")
        ] == ["feature_flag"]

    async def test_child_spans_carry_no_launchdarkly_identity(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(tool_calls=[{"name": "myTool", "call_id": "tu1"}]),
                _make_response(output_text="done"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, variables
            )
        for child in rec.spans[1:]:
            assert not [k for k in child.attributes if k.startswith("launchdarkly.")]
            assert "feature_flag" not in [n for n, _ in child.events]

    async def test_carries_the_run_total_not_one_turn(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(
                    tool_calls=[{"name": "myTool", "call_id": "tu1"}],
                    input_tokens=10,
                    output_tokens=1,
                ),
                _make_response(output_text="done", input_tokens=20, output_tokens=2),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 30
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 3
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 33


class TestChatSpanAttributes:
    """TELEMETRY-CONTRACT.md sections 3, 5a and 8."""

    async def test_writes_all_seven_usage_attributes_including_zeros(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 10
        assert attrs["gen_ai.usage.output_tokens"] == 5
        assert attrs["gen_ai.usage.total_tokens"] == 15
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 0
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 0
        assert attrs["gen_ai.usage.prompt_tokens"] == 10
        assert attrs["gen_ai.usage.completion_tokens"] == 5

    async def test_reports_cached_tokens_as_cache_read_without_folding_into_input(
        self, mock_openai: MagicMock
    ) -> None:
        # OpenAI already counts cached tokens inside input_tokens: this is the assertion that
        # catches a fold in the Anthropic direction, which would double-count.
        mock_openai.responses.create = AsyncMock(
            return_value=_make_response(input_tokens=50, output_tokens=5, cache_read=30)
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 50
        assert attrs["gen_ai.usage.total_tokens"] == 55
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 30
        # OpenAI has no cache-creation concept; still emitted, as 0, so the set is always complete.
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 0

    async def test_returns_cache_reads_that_parse_back_to_the_inclusive_input(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            return_value=_make_response(input_tokens=50, output_tokens=5, cache_read=30)
        )
        from launchdarkly_ai_openai_messages import create_openai_messages_handler
        from launchdarkly_ai_server import parse_usage

        result = await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert result["usage"] == {
            "input_tokens": 20,
            "output_tokens": 5,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 0,
        }
        assert parse_usage(result["usage"])["input"] == 50

    async def test_derives_tool_calls_before_checking_status(
        self, mock_openai: MagicMock
    ) -> None:
        # A live capture put status `completed` on every turn including the ones that stopped to
        # call a tool, so the function-call check must run first. Section 5a.
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(
                    tool_calls=[{"name": "myTool", "call_id": "tu1"}],
                    status="completed",
                ),
                _make_response(output_text="done", status="completed"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        first = rec.named("chat ")[0]
        assert first.attributes["gen_ai.response.finish_reasons"] == ["tool_calls"]

    async def test_derives_stop_from_completed_status(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "stop"
        ]

    async def test_derives_length_from_incomplete_max_output_tokens(
        self, mock_openai: MagicMock
    ) -> None:
        resp = _make_response(status="incomplete", include_output_message=False)
        resp.incomplete_details = MagicMock(reason="max_output_tokens")
        mock_openai.responses.create = AsyncMock(return_value=resp)
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "length"
        ]

    async def test_derives_content_filter_from_incomplete_other_reason(
        self, mock_openai: MagicMock
    ) -> None:
        resp = _make_response(status="incomplete", include_output_message=False)
        resp.incomplete_details = MagicMock(reason="content_filter")
        mock_openai.responses.create = AsyncMock(return_value=resp)
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "content_filter"
        ]

    async def test_writes_no_finish_reason_for_an_unrecognised_status(
        self, mock_openai: MagicMock
    ) -> None:
        # No passthrough for the two OpenAI handlers: an unrecognised status drops the attribute.
        resp = _make_response(status="cancelled", include_output_message=False)
        mock_openai.responses.create = AsyncMock(return_value=resp)
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert "gen_ai.response.finish_reasons" not in rec.named("chat ")[0].attributes

    async def test_sets_status_ok_on_a_successful_turn(
        self, mock_openai: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert StatusCode.OK in rec.named("chat ")[0].statuses


class TestContentCapture:
    """TELEMETRY-CONTRACT.md section 7."""

    async def test_emits_content_by_default(self, mock_openai: MagicMock) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert any(
            "gen_ai.input.messages" in span.attributes
            or any(key.startswith("gen_ai.prompt") for key in span.attributes)
            for span in rec.spans
        )

    async def test_emits_no_content_when_capture_content_is_false(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler(capture_content=False)(
                CONFIG, "q", {}, {}
            )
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

    async def test_puts_prompt_and_completion_on_spans_when_enabled(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            return_value=_make_response(output_text="Hello World")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )
        chat = rec.named("chat ")[0]
        assert chat.attributes["gen_ai.prompt.0.role"] == "system"
        assert chat.attributes["gen_ai.prompt.0.content"] == "Be helpful."
        assert "gen_ai.input.messages" in chat.attributes
        assert chat.attributes["gen_ai.completion.0.content"] == "Hello World"
        assert "gen_ai.output.messages" in chat.attributes

    async def test_reports_tool_arguments_as_the_object_they_denote(
        self, mock_openai: MagicMock
    ) -> None:
        # TELEMETRY-CONTRACT.md section 12: arguments hold the object the provider means, not the
        # encoding it chose. The Responses API sends a JSON string, so passing it through left the
        # content carriers encoding it a second time and an OpenAI span described the same call
        # differently from an Anthropic one. The handler parses this same string to call the tool.
        cfg = {
            **CONFIG,
            "tools": {
                "my-tool": {"description": "d", "parameters": {"type": "object"}}
            },
        }
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(
                    output_text="",
                    tool_calls=[
                        {"name": "my-tool", "call_id": "call-1", "args": {"q": "x"}}
                    ],
                ),
                _make_response(output_text="done"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler(capture_content=True)(
                cfg, "q", {"my-tool": lambda _: "r"}, {}
            )

        chat = next(
            c
            for c in rec.named("chat ")
            if "my-tool" in str(c.attributes.get("gen_ai.output.messages", ""))
        )
        parts = json.loads(chat.attributes["gen_ai.output.messages"])[0]["parts"]
        assert parts == [
            {
                "type": "tool_call",
                "id": "call-1",
                "name": "my-tool",
                "arguments": {"q": "x"},
            }
        ]
        assert chat.attributes["gen_ai.completion.0.content"] == json.dumps(
            {"name": "my-tool", "arguments": {"q": "x"}}
        )

    async def test_keeps_malformed_tool_arguments_verbatim(
        self, mock_openai: MagicMock
    ) -> None:
        # A truncated argument string is worth reporting as it arrived. Raising inside the telemetry
        # path would end a run the provider has already billed.
        cfg = {
            **CONFIG,
            "tools": {
                "my-tool": {"description": "d", "parameters": {"type": "object"}}
            },
        }
        broken = _make_response(
            output_text="", tool_calls=[{"name": "my-tool", "call_id": "call-1"}]
        )
        broken.output[0].arguments = '{"q":'
        mock_openai.responses.create = AsyncMock(return_value=broken)
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(json.JSONDecodeError):
            await create_openai_messages_handler(capture_content=True)(
                cfg, "q", {"my-tool": lambda _: "r"}, {}
            )

        tool = rec.named("execute_tool ")[0]
        assert tool.attributes["gen_ai.tool.call.arguments"] == '{"q":'

    async def test_records_the_tool_catalog_on_the_chat_span_when_enabled(
        self, mock_openai: MagicMock
    ) -> None:
        cfg = {
            **CONFIG,
            "tools": {"myTool": {"description": "d", "parameters": {"type": "object"}}},
        }
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler(capture_content=True)(
                cfg, "q", {"myTool": lambda _: "r"}, {}
            )
        definitions = json.loads(
            rec.named("chat ")[0].attributes["gen_ai.tool.definitions"]
        )
        assert definitions[0]["name"] == "myTool"
        assert definitions[0]["type"] == "function"

    async def test_records_tool_arguments_and_results_when_enabled(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(
                    tool_calls=[
                        {"name": "myTool", "call_id": "tu1", "args": {"city": "NYC"}}
                    ]
                ),
                _make_response(output_text="done"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler(capture_content=True)(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "72F"}, {}
            )
        tool = rec.named("execute_tool ")[0]
        assert tool.attributes["gen_ai.tool.call.arguments"] == '{"city":"NYC"}'
        assert tool.attributes["gen_ai.tool.call.result"] == "72F"

    async def test_still_writes_the_legacy_content_events_when_enabled(
        self, mock_openai: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )
        names = [n for n, _ in rec.named("chat ")[0].events]
        assert "gen_ai.content.prompt" in names
        assert "gen_ai.content.completion" in names


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """TELEMETRY-CONTRACT.md section 6."""

    async def test_fails_the_chat_span_when_the_provider_call_raises(
        self, mock_openai: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        mock_openai.responses.create = AsyncMock(side_effect=RuntimeError("api error"))
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert len(chat.exceptions) == 1
        assert StatusCode.ERROR in chat.statuses
        assert chat.ended == 1

    async def test_fails_the_root_span_too(self, mock_openai: MagicMock) -> None:
        from opentelemetry.trace import StatusCode

        mock_openai.responses.create = AsyncMock(side_effect=RuntimeError("api error"))
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert len(rec.root.exceptions) == 1
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_fails_the_execute_tool_span_when_a_tool_raises(
        self, mock_openai: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        mock_openai.responses.create = AsyncMock(
            return_value=_make_response(
                tool_calls=[{"name": "myTool", "call_id": "tu1"}]
            )
        )

        def _boom(_: Any) -> Any:
            raise RuntimeError("tool exploded")

        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(RuntimeError, match="tool exploded"):
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": _boom}, {}
            )
        tool = rec.named("execute_tool ")[0]
        assert len(tool.exceptions) == 1
        assert StatusCode.ERROR in tool.statuses
        assert tool.ended == 1

    async def test_reports_the_spend_of_completed_turns_on_a_failed_run(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                _make_response(
                    tool_calls=[{"name": "myTool", "call_id": "tu1"}],
                    input_tokens=40,
                    output_tokens=7,
                ),
                RuntimeError("second turn died"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 40
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 7

    async def test_writes_no_usage_when_no_turn_ever_reported_any(
        self, mock_openai: MagicMock
    ) -> None:
        mock_openai.responses.create = AsyncMock(
            side_effect=RuntimeError("died on the first call")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_openai_messages_handler()(CONFIG, "q", {}, {})
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_rethrows_error(self, mock_openai: MagicMock) -> None:
        mock_openai.responses.create = AsyncMock(side_effect=RuntimeError("rethrown"))
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        with pytest.raises(RuntimeError, match="rethrown"):
            await h(CONFIG, "q", {}, {})


# ---------------------------------------------------------------------------
# Structured output (outputFormat)
# ---------------------------------------------------------------------------


class TestModelParametersForwarding:
    async def test_snake_case_param_reaches_provider(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"top_p": 0.5}},
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["top_p"] == 0.5

    async def test_config_cannot_override_model_or_input(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {
                    "model": "not-the-real-model",
                    "input": "not-the-real-input",
                },
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["model"] == CONFIG["model"]["name"]
        assert kwargs["input"] != "not-the-real-input"

    async def test_call_unchanged_when_no_parameters_set(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert set(kwargs.keys()) == {"model", "input"}

    async def test_streaming_forwards_snake_case_param(
        self, mock_openai: MagicMock
    ) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(["hi"])
        )
        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"top_p": 0.3}},
        }
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            events = [e async for e in await h.stream(config, "q")]
        assert events
        stream_kwargs = mock_openai.responses.stream.call_args.kwargs
        assert stream_kwargs["top_p"] == 0.3

    async def test_ui_keys_the_sdk_rejects_are_dropped_without_raising(
        self, mock_openai: MagicMock
    ) -> None:
        """None of these are ``responses.create`` parameters (they are Chat-Completions-era
        keys); forwarding one unfiltered raises ``TypeError`` before this filter existed."""
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {
                    "max_tokens": 100,
                    "frequency_penalty": 0.1,
                    "presence_penalty": 0.1,
                    "seed": 42,
                    "n": 1,
                    "stop": ["END"],
                    "response_format": {"type": "text"},
                    "logit_bias": {"50256": -100},
                    "logprobs": True,
                    "max_completion_tokens": 50,
                    "audio": {"voice": "alloy"},
                    "modalities": ["text"],
                    "prediction": {"type": "content", "content": "x"},
                    "top_p": 0.5,
                },
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["top_p"] == 0.5
        for rejected in (
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "n",
            "stop",
            "response_format",
            "logit_bias",
            "logprobs",
            "audio",
            "modalities",
            "prediction",
        ):
            assert rejected not in kwargs

    async def test_transport_key_is_never_forwarded(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"top_p": 0.5, "extra_body": {"secret": "value"}},
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["top_p"] == 0.5
        assert "extra_body" not in kwargs

    async def test_stream_key_is_never_forwarded(self, mock_openai: MagicMock) -> None:
        """The handler picks blocking vs. streaming by which client method it calls; a config
        setting ``stream`` must not reach ``responses.create``, and other handler-controlled
        transport keys (``background``, ``conversation``, ``prompt``, ``stream_options``) are
        likewise dropped."""
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "background": True,
                    "conversation": "conv_123",
                    "prompt": {"id": "pmpt_123"},
                },
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        for excluded in (
            "stream",
            "stream_options",
            "background",
            "conversation",
            "prompt",
        ):
            assert excluded not in kwargs

    async def test_retention_identity_and_prompt_keys_are_dropped(
        self, mock_openai: MagicMock
    ) -> None:
        """Data retention, identity, prompt content and safety keys the API accepts are dropped;
        ``prompt_cache_key`` and ``service_tier`` next to them still forward."""
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        dropped = {
            "store": False,
            "prompt_cache_retention": "24h",
            "user": "user-1",
            "safety_identifier": "safe-1",
            "metadata": {"k": "v"},
            "instructions": "be terse",
            "moderation": "auto",
        }
        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {
                    **dropped,
                    "prompt_cache_key": "cache-1",
                    "service_tier": "auto",
                },
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert not set(dropped) & set(kwargs)
        assert kwargs["prompt_cache_key"] == "cache-1"
        assert kwargs["service_tier"] == "auto"


class TestMaxOutputTokensRename:
    async def test_max_tokens_renamed_to_max_output_tokens(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"max_tokens": 111}},
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["max_output_tokens"] == 111
        assert "max_tokens" not in kwargs

    async def test_max_completion_tokens_renamed_to_max_output_tokens(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"max_completion_tokens": 222},
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["max_output_tokens"] == 222
        assert "max_completion_tokens" not in kwargs

    async def test_explicit_max_output_tokens_wins_over_both(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {
                    "max_output_tokens": 333,
                    "max_completion_tokens": 222,
                    "max_tokens": 111,
                },
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["max_output_tokens"] == 333

    async def test_max_completion_tokens_wins_over_max_tokens_when_both_set(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"max_completion_tokens": 222, "max_tokens": 111},
            },
        }
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert kwargs["max_output_tokens"] == 222


class TestModelParametersReachTheWire:
    """Intercepts the real outgoing HTTP request with an httpx MockTransport, rather than
    asserting only on a mock of our own call, so this proves the renamed key actually leaves the
    process on the wire the real ``openai`` client builds.
    """

    async def test_max_output_tokens_reaches_the_wire_for_a_config_max_tokens(
        self,
    ) -> None:
        import openai

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        captured: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "resp_1",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "gpt-4o",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "hi"}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 3,
                        "output_tokens": 2,
                        "total_tokens": 5,
                    },
                },
            )

        transport = httpx.MockTransport(_handler)
        real_client = openai.AsyncOpenAI(
            api_key="test-key", http_client=httpx.AsyncClient(transport=transport)
        )

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"max_tokens": 256}},
        }
        with patch("openai.AsyncOpenAI", return_value=real_client):
            h = create_openai_messages_handler()
        await h(config, "q", {}, {})

        assert captured["body"]["max_output_tokens"] == 256
        assert "max_tokens" not in captured["body"]


class TestOutputFormat:
    async def test_absent_output_format_no_change(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert "text" not in kwargs

    async def test_output_format_uses_text_format_json_schema(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {**CONFIG, "outputFormat": {"type": "object", "properties": {}}}
        h = create_openai_messages_handler()
        await h(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert "text" in kwargs
        assert kwargs["text"]["format"]["type"] == "json_schema"


# ---------------------------------------------------------------------------
# Convenience export
# ---------------------------------------------------------------------------


class TestConvenienceExport:
    def test_calls_through_to_model_call(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_openai_messages.handler import openai_messages

            ctx = {"kind": "user", "key": "u1"}
            openai_messages("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        call_kwargs = mock_config_fn.call_args.kwargs
        assert call_kwargs.get("key") == "my-flag"
        handler = call_kwargs.get("handler")
        assert handler is not None
        assert handler.provides_for == ("OpenAI", "messages")
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )

    def test_callable_without_extra_kwargs(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_openai_messages.handler import openai_messages

            ctx = {"kind": "user", "key": "u1"}
            openai_messages("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def _make_openai_stream_context(
    chunks: list[str],
    input_tok: int = 5,
    output_tok: int = 3,
    output: list[Any] | None = None,
) -> Any:
    """Returns a mock OpenAI stream context manager."""
    events = []
    for c in chunks:
        e = MagicMock()
        e.type = "response.output_text.delta"
        e.delta = c
        events.append(e)

    final_resp = MagicMock()
    final_resp.output = output if output is not None else []
    final_resp.status = "completed"
    final_resp.incomplete_details = None
    final_resp.usage = MagicMock(input_tokens=input_tok, output_tokens=output_tok)
    final_resp.usage.input_tokens_details = MagicMock(cached_tokens=0)
    final_resp.id = "resp-stream"
    final_resp.model = "gpt-4o"

    class _FakeStream:
        def __aiter__(self) -> AsyncIterator[Any]:
            return self._iter()

        async def _iter(self) -> AsyncIterator[Any]:
            for e in events:
                yield e

        async def get_final_response(self) -> Any:
            return final_resp

    @asynccontextmanager
    async def _ctx_mgr() -> AsyncGenerator[Any, None]:
        yield _FakeStream()

    return _ctx_mgr()


class TestStreaming:
    def _patch_stream(
        self,
        mock_openai: MagicMock,
        chunks: list[str],
        input_tok: int = 5,
        output_tok: int = 3,
    ) -> None:
        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(chunks, input_tok, output_tok)
        )

    async def test_stream_defined_and_async_generator(
        self, mock_openai: MagicMock
    ) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        self._patch_stream(mock_openai, ["hi"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
        assert h.has_stream
        gen = await h.stream(CONFIG, "q")
        assert hasattr(gen, "__aiter__")

    async def test_yields_chunk_events(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        self._patch_stream(mock_openai, ["hello ", "world"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        deltas = [e["delta"] for e in events if e.get("type") == "TEXT_MESSAGE_CONTENT"]
        assert deltas == ["hello ", "world"]
        assert events[0]["type"] == "TEXT_MESSAGE_START"
        assert events[-2]["type"] == "TEXT_MESSAGE_END"
        assert events[-1]["type"] == "done"

    async def test_tool_lifecycle_hides_payloads_until_capture_is_on(
        self, mock_openai: MagicMock
    ) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_call = _function_call_item("search", "c1", {"q": "x"})

        async def search(args: dict[str, Any]) -> str:
            return "secret"

        async def _events(capture: bool) -> list[dict[str, Any]]:
            mock_openai.responses.stream = MagicMock(
                side_effect=[
                    _make_openai_stream_context(["Looking"], output=[tool_call]),
                    _make_openai_stream_context(["Done"]),
                ]
            )
            with patch.object(spans_mod, "_HAS_OTEL", False):
                handler = create_openai_messages_handler(capture_content=capture)
                return [
                    event
                    async for event in await handler.stream(
                        _with_tools(CONFIG, "search"), "q", {"search": search}
                    )
                ]

        hidden = await _events(False)
        start = next(event for event in hidden if event["type"] == "TOOL_CALL_START")
        assert start["toolCallId"] == "c1"
        assert start["toolCallName"] == "search"
        assert start["parentMessageId"]
        assert not any(event["type"] == "TOOL_CALL_ARGS" for event in hidden)
        result = next(event for event in hidden if event["type"] == "TOOL_CALL_RESULT")
        assert result["content"] == ""

        shown = await _events(True)
        args = next(event for event in shown if event["type"] == "TOOL_CALL_ARGS")
        assert args["delta"] == json.dumps({"q": "x"})
        shown_result = next(
            event for event in shown if event["type"] == "TOOL_CALL_RESULT"
        )
        assert shown_result["content"] == "secret"

    async def test_a_failed_call_closes_its_siblings(
        self, mock_openai: MagicMock
    ) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        calls = [
            _function_call_item("boom", "c1", {}),
            _function_call_item("later", "c2", {}),
        ]
        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(["x"], output=calls)
        )

        def boom(_args: dict[str, Any]) -> str:
            raise RuntimeError("nope")

        with patch.object(spans_mod, "_HAS_OTEL", False):
            handler = create_openai_messages_handler()
            seen: list[dict[str, Any]] = []
            with pytest.raises(RuntimeError, match="nope"):
                async for event in await handler.stream(
                    _with_tools(CONFIG, "boom", "later"),
                    "q",
                    {"boom": boom, "later": lambda _args: "ok"},
                ):
                    seen.append(event)
        results = {
            event["toolCallId"] for event in seen if event["type"] == "TOOL_CALL_RESULT"
        }
        assert results == {"c1", "c2"}

    def test_parallel_argument_deltas_stay_on_their_call(self) -> None:
        from types import SimpleNamespace

        from launchdarkly_ai_server.agui import TurnEmitter
        from launchdarkly_ai_server.responses import map_responses_event

        emitter = TurnEmitter(capture_content=True)
        ids: dict[str, str] = {}
        events: list[dict[str, Any]] = []

        def feed(event: Any) -> None:
            events.extend(map_responses_event(event, emitter, ids))

        feed(
            SimpleNamespace(
                type="response.output_item.added",
                item=SimpleNamespace(
                    type="function_call", id="fc_1", call_id="call_1", name="search"
                ),
            )
        )
        feed(
            SimpleNamespace(
                type="response.output_item.added",
                item=SimpleNamespace(
                    type="function_call", id="fc_2", call_id="call_2", name="other"
                ),
            )
        )
        feed(
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                item_id="fc_1",
                delta='{"q":',
            )
        )
        feed(
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                item_id="fc_2",
                delta='{"n":',
            )
        )
        feed(
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                item_id="fc_1",
                delta='"x"}',
            )
        )
        feed(
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                item_id="fc_2",
                delta="1}",
            )
        )
        by_id: dict[str, str] = {}
        for event in events:
            if event["type"] != "TOOL_CALL_ARGS":
                continue
            by_id[event["toolCallId"]] = (
                by_id.get(event["toolCallId"], "") + event["delta"]
            )
        assert by_id == {"call_1": '{"q":"x"}', "call_2": '{"n":1}'}

    async def test_an_opened_call_without_a_function_result_is_closed(
        self, mock_openai: MagicMock
    ) -> None:
        from types import SimpleNamespace

        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        added = SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="function_call", call_id="c1", id="item-1", name="search"
            ),
        )

        class _Stream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield added

            async def get_final_response(self) -> Any:
                final = MagicMock()
                final.output = []
                final.status = "completed"
                final.incomplete_details = None
                final.usage = MagicMock(input_tokens=1, output_tokens=1)
                final.usage.input_tokens_details = MagicMock(cached_tokens=0)
                final.id = "resp-stream"
                final.model = "gpt-4o"
                return final

        @asynccontextmanager
        async def _mgr() -> AsyncGenerator[Any, None]:
            yield _Stream()

        mock_openai.responses.stream = MagicMock(return_value=_mgr())
        with patch.object(spans_mod, "_HAS_OTEL", False):
            handler = create_openai_messages_handler()
            events = [event async for event in await handler.stream(CONFIG, "q")]
        assert any(
            event["type"] == "TOOL_CALL_RESULT" and event["toolCallId"] == "c1"
            for event in events
        )

    async def test_a_provider_error_closes_an_opened_call(
        self, mock_openai: MagicMock
    ) -> None:
        from types import SimpleNamespace

        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        added = SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="function_call", call_id="c1", id="item-1", name="search"
            ),
        )

        class _Stream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield added
                raise RuntimeError("stream broke")

            async def get_final_response(self) -> Any:
                raise AssertionError("final response is not read")

        @asynccontextmanager
        async def _mgr() -> AsyncGenerator[Any, None]:
            yield _Stream()

        mock_openai.responses.stream = MagicMock(return_value=_mgr())
        seen: list[dict[str, Any]] = []
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            pytest.raises(RuntimeError, match="stream broke"),
        ):
            handler = create_openai_messages_handler()
            async for event in await handler.stream(CONFIG, "q"):
                seen.append(event)
        assert any(
            event["type"] == "TOOL_CALL_RESULT" and event["toolCallId"] == "c1"
            for event in seen
        )

    async def test_a_provider_error_closes_the_open_text(
        self, mock_openai: MagicMock
    ) -> None:
        from types import SimpleNamespace

        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        delta = SimpleNamespace(type="response.output_text.delta", delta="Hello")

        class _Stream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield delta
                raise RuntimeError("stream broke")

            async def get_final_response(self) -> Any:
                raise AssertionError("final response is not read")

        @asynccontextmanager
        async def _mgr() -> AsyncGenerator[Any, None]:
            yield _Stream()

        mock_openai.responses.stream = MagicMock(return_value=_mgr())
        seen: list[dict[str, Any]] = []
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            pytest.raises(RuntimeError, match="stream broke"),
        ):
            handler = create_openai_messages_handler()
            async for event in await handler.stream(CONFIG, "q"):
                seen.append(event)
        start = next(event for event in seen if event["type"] == "TEXT_MESSAGE_START")
        end = next(event for event in seen if event["type"] == "TEXT_MESSAGE_END")
        assert end["messageId"] == start["messageId"]

    async def test_yields_exactly_one_done_event(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        self._patch_stream(mock_openai, ["x"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        done_events = [e for e in events if e.get("type") == "done"]
        assert len(done_events) == 1

    async def test_done_event_carries_usage(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        self._patch_stream(mock_openai, ["text"], input_tok=7, output_tok=3)
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        done = next(e for e in events if e.get("type") == "done")
        assert done["usage"]["input_tokens"] == 7
        assert done["usage"]["output_tokens"] == 3

    async def test_done_event_carries_accumulated_output(
        self, mock_openai: MagicMock
    ) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        self._patch_stream(mock_openai, ["hello ", "world"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        done = next(e for e in events if e.get("type") == "done")
        assert done["output"] == "hello world"

    async def test_generator_throws_on_provider_error(
        self, mock_openai: MagicMock
    ) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        @asynccontextmanager
        async def _bad_ctx() -> AsyncGenerator[Any, None]:
            raise RuntimeError("stream error")
            yield

        mock_openai.responses.stream = MagicMock(return_value=_bad_ctx())
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            with pytest.raises(RuntimeError, match="stream error"):
                async for _ in await h.stream(CONFIG, "q"):
                    pass

    async def test_tools_forwarded_on_second_streaming_turn(
        self, mock_openai: MagicMock
    ) -> None:
        """Tools must appear in stream_params on every streaming turn.

        This is a pre-existing Python-only behaviour that diverges from the TypeScript SDK (which
        does not resend tools after the first turn). It changes what the model is offered, not what
        the span reports, so this test only pins that the behaviour is unchanged by the span work.
        """
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_call_item = _function_call_item("my-tool", "call-1", {"q": "x"})

        first_final = MagicMock()
        first_final.output = [tool_call_item]
        first_final.status = "completed"
        first_final.incomplete_details = None
        first_final.usage = MagicMock(input_tokens=3, output_tokens=1)
        first_final.usage.input_tokens_details = MagicMock(cached_tokens=0)
        first_final.id = "resp-first"
        first_final.model = "gpt-4o"

        class _FirstStream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                e = MagicMock()
                e.type = "response.output_text.delta"
                e.delta = "thinking..."
                yield e

            async def get_final_response(self) -> Any:
                return first_final

        second_final = MagicMock()
        second_final.output = []
        second_final.output_text = "done"
        second_final.status = "completed"
        second_final.incomplete_details = None
        second_final.usage = MagicMock(input_tokens=4, output_tokens=2)
        second_final.usage.input_tokens_details = MagicMock(cached_tokens=0)
        second_final.id = "resp-second"
        second_final.model = "gpt-4o"

        class _SecondStream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                e = MagicMock()
                e.type = "response.output_text.delta"
                e.delta = "done"
                yield e

            async def get_final_response(self) -> Any:
                return second_final

        captured_stream_calls: list[dict[str, Any]] = []
        stream_returns = [_FirstStream(), _SecondStream()]

        @asynccontextmanager
        async def _stream_ctx(**kwargs: Any) -> AsyncGenerator[Any, None]:
            captured_stream_calls.append(kwargs)
            yield stream_returns.pop(0)

        mock_openai.responses.stream = MagicMock(
            side_effect=lambda **kw: _stream_ctx(**kw)
        )

        config = {
            **CONFIG,
            "tools": {"my-tool": {"description": "does stuff", "parameters": {}}},
        }

        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            _events = [
                e
                async for e in await h.stream(
                    config, "q", {"my-tool": AsyncMock(return_value="result")}
                )
            ]

        assert len(captured_stream_calls) == 2, (
            f"Expected 2 streaming calls (initial + tool follow-up), got {len(captured_stream_calls)}"
        )
        for i, call_kwargs in enumerate(captured_stream_calls):
            assert "tools" in call_kwargs, (
                f"streaming turn {i + 1} was missing 'tools' in stream_params. "
                "Tools must be forwarded on every streaming turn."
            )


# ---------------------------------------------------------------------------
# None user_input must not produce None content
# ---------------------------------------------------------------------------


class TestNoneUserInput:
    """When user_input is None, the user-role message
    content sent to the provider must be '' not None."""

    async def test_none_user_input_instructions_path_no_none_content(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        captured: list[Any] = []

        async def _capture(**kwargs: Any) -> Any:
            captured.append(kwargs)
            return _make_response()

        mock_openai.responses.create = _capture
        h = create_openai_messages_handler()
        await h(CONFIG, None, {}, {})

        assert captured, "responses.create was not called"
        input_msgs = captured[0].get("input", [])
        for msg in input_msgs:
            content = msg.get("content") if isinstance(msg, dict) else None
            assert content is not None, (
                f"Message with role '{msg.get('role')}' has content=None; "
                "must be '' when user_input is None"
            )


# ---------------------------------------------------------------------------
# MAX_STEPS cap
# ---------------------------------------------------------------------------


class TestMaxStepsCap:
    """The tool loop must break with an error after MAX_STEPS (5) iterations."""

    def _tool_response(self) -> MagicMock:
        return _make_response(
            tool_calls=[{"name": "myTool", "call_id": "c1", "args": {}}],
            input_tokens=1,
            output_tokens=1,
        )

    async def test_invoke_throws_after_max_steps(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_resp = self._tool_response()
        mock_openai.responses.create = AsyncMock(return_value=tool_resp)

        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_openai_messages_handler()
        with pytest.raises(RuntimeError, match="maximum number of steps"):
            await h(cfg, "q", {"myTool": lambda _: "result"})

    async def test_invoke_succeeds_at_exactly_max_steps(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_resp = self._tool_response()
        final_resp = _make_response("Done")
        mock_openai.responses.create = AsyncMock(
            side_effect=[
                tool_resp,
                tool_resp,
                tool_resp,
                tool_resp,
                tool_resp,
                tool_resp,
                tool_resp,
                tool_resp,
                tool_resp,
                tool_resp,
                final_resp,
            ]
        )

        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_openai_messages_handler()
        result = await h(cfg, "q", {"myTool": lambda _: "result"})
        assert result["output"] == "Done"

    async def test_stream_throws_after_max_steps(self, mock_openai: MagicMock) -> None:
        from contextlib import asynccontextmanager

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        def _make_stream_cm() -> Any:
            @asynccontextmanager
            async def _ctx() -> AsyncGenerator:
                mock_s = MagicMock()

                async def _iter() -> AsyncGenerator:
                    yield MagicMock(type="response.output_text.delta", delta="")

                mock_s.__aiter__ = lambda _: _iter().__aiter__()
                final = _make_response(
                    tool_calls=[{"name": "myTool", "call_id": "c1", "args": {}}],
                    input_tokens=1,
                    output_tokens=1,
                )
                mock_s.get_final_response = AsyncMock(return_value=final)
                yield mock_s

            return _ctx()

        mock_openai.responses.stream = MagicMock(
            side_effect=lambda **_: _make_stream_cm()
        )

        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_openai_messages_handler()
        with pytest.raises(RuntimeError, match="maximum number of steps"):
            async for _ in await h.stream(cfg, "q", {"myTool": lambda _: "result"}):
                pass


# ---------------------------------------------------------------------------
# Streaming telemetry (do not patch _HAS_OTEL=False)
# ---------------------------------------------------------------------------


class TestStreamingTelemetry:
    """TELEMETRY-CONTRACT.md sections 1 and 6. The streaming path emits the same tree."""

    def _patch_stream(
        self,
        mock_openai: MagicMock,
        chunks: list[str],
        input_tok: int = 5,
        output_tok: int = 3,
    ) -> None:
        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(chunks, input_tok, output_tok)
        )

    async def test_opens_the_same_root_span_name_as_the_blocking_path(
        self, mock_openai: MagicMock
    ) -> None:
        self._patch_stream(mock_openai, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            async for _ in await create_openai_messages_handler().stream(CONFIG, "q"):
                pass
        assert rec.root.name == "invoke_agent"
        assert "chat gpt-4o" in rec.names

    async def test_carries_the_launchdarkly_attributes_on_the_root(
        self, mock_openai: MagicMock
    ) -> None:
        self._patch_stream(mock_openai, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            async for _ in await create_openai_messages_handler().stream(
                CONFIG, "q", None, variables
            ):
                pass
        attrs = rec.root.attributes
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "k"
        assert attrs["launchdarkly.variation.key"] == "v"
        assert attrs["launchdarkly.run.id"] == "r"

    async def test_ends_every_span_once_when_the_stream_completes(
        self, mock_openai: MagicMock
    ) -> None:
        self._patch_stream(mock_openai, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            async for _ in await create_openai_messages_handler().stream(CONFIG, "q"):
                pass
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)
        assert "launchdarkly.stream.abandoned" not in rec.root.attributes

    async def test_writes_the_run_total_to_the_root(
        self, mock_openai: MagicMock
    ) -> None:
        self._patch_stream(mock_openai, ["hi"], input_tok=11, output_tok=4)
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            async for _ in await create_openai_messages_handler().stream(CONFIG, "q"):
                pass
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 11
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 15

    async def test_an_abandoned_stream_still_ends_and_exports_every_span(
        self, mock_openai: MagicMock
    ) -> None:
        self._patch_stream(mock_openai, ["one", "two", "three"])
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            gen = await create_openai_messages_handler().stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.ended == 1
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)

    async def test_an_abandoned_stream_is_a_cancelled_failure(
        self, mock_openai: MagicMock
    ) -> None:
        # A caller that stops reading cancelled the run. config() tracks
        # $ld:ai:generation:error for it, so the root says ERROR with error.type cancelled.
        from opentelemetry.trace import StatusCode

        self._patch_stream(mock_openai, ["one", "two", "three"])
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            gen = await create_openai_messages_handler().stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.attributes["launchdarkly.stream.abandoned"] is True
        assert rec.root.attributes["launchdarkly.run.cancelled"] is True
        assert rec.root.attributes["error.type"] == "cancelled"
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_fails_the_spans_when_the_stream_raises(
        self, mock_openai: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        mock_openai.responses.stream = MagicMock(
            side_effect=RuntimeError("stream died")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(RuntimeError, match="stream died"):
            async for _ in await create_openai_messages_handler().stream(CONFIG, "q"):
                pass
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_emits_content_by_default_on_the_streaming_path(
        self, mock_openai: MagicMock
    ) -> None:
        self._patch_stream(mock_openai, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            async for _ in await create_openai_messages_handler().stream(CONFIG, "q"):
                pass
        assert any("gen_ai.input.messages" in span.attributes for span in rec.spans)

    async def test_emits_no_content_when_capture_is_false_on_the_streaming_path(
        self, mock_openai: MagicMock
    ) -> None:
        self._patch_stream(mock_openai, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            async for _ in await create_openai_messages_handler(
                capture_content=False
            ).stream(CONFIG, "q"):
                pass
        for span in rec.spans:
            assert [k for k in span.attributes if k.startswith("gen_ai.prompt")] == []
            assert [n for n, _ in span.events if n.startswith("gen_ai.content")] == []

    async def test_process_default_is_read_on_the_streaming_path(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            configure(options=SDKOptions(capture_content=True))
            self._patch_stream(mock_openai, ["hi"])
            ctx, rec = _recording()
            from launchdarkly_ai_openai_messages import create_openai_messages_handler

            with ctx:
                async for _ in await create_openai_messages_handler().stream(
                    CONFIG, "q"
                ):
                    pass
            assert any("gen_ai.input.messages" in span.attributes for span in rec.spans)
        finally:
            _reset_for_testing()


# ---------------------------------------------------------------------------
# History parameter
# ---------------------------------------------------------------------------


class TestHistory:
    SAMPLE_HISTORY: ClassVar[list[dict[str, Any]]] = [
        {"role": "user", "content": "What is feature flagging?"},
        {"role": "assistant", "content": "Feature flagging is a technique..."},
    ]

    async def test_history_inserted_between_config_messages_and_user_input(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
            ],
        }
        h = create_openai_messages_handler()
        await h(config, "Third", {}, {}, self.SAMPLE_HISTORY)
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        non_system = [m for m in msgs if m.get("role") != "system"]
        assert non_system[0]["content"] == "First"
        assert non_system[1]["content"] == "Second"
        assert non_system[2]["content"] == "What is feature flagging?"
        assert non_system[3]["content"] == "Feature flagging is a technique..."
        assert non_system[-1]["content"] == "Third"

    async def test_history_with_instructions_path(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "my question", {}, {}, self.SAMPLE_HISTORY)
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        non_system = [m for m in msgs if m.get("role") != "system"]
        assert non_system[0]["content"] == "What is feature flagging?"
        assert non_system[1]["content"] == "Feature flagging is a technique..."
        assert non_system[-1]["content"] == "my question"

    async def test_user_image_block_becomes_an_input_image_part(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        image_block = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "IMGDATA123",
            },
        }
        h = create_openai_messages_handler()
        await h(
            CONFIG, "what colour?", {}, {}, [{"role": "user", "content": [image_block]}]
        )
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        user_msg = next(m for m in msgs if m.get("role") == "user")

        assert isinstance(user_msg["content"], list), (
            f"content was stringified: {user_msg['content']!r}"
        )
        assert user_msg["content"] == [
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,IMGDATA123",
            }
        ]

    async def test_assistant_block_content_flattens_to_text(
        self, mock_openai: MagicMock
    ) -> None:
        # ``input_text`` is an input-side part type; the Responses API only accepts it on a
        # user turn, so a replayed assistant turn has to arrive as a plain string.
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(
            CONFIG,
            "q",
            {},
            {},
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "prior answer"}],
                },
            ],
        )
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        assistant_msg = next(m for m in msgs if m.get("role") == "assistant")
        assert assistant_msg["content"] == "prior answer"

    async def test_empty_history_treated_like_no_history(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "hi", {}, {}, [])
        msgs_with_empty = mock_openai.responses.create.call_args.kwargs["input"]

        mock_openai.responses.create.reset_mock()
        h2 = create_openai_messages_handler()
        await h2(CONFIG, "hi", {}, {})
        msgs_without = mock_openai.responses.create.call_args.kwargs["input"]

        assert msgs_with_empty == msgs_without

    async def test_system_role_in_history_filtered_out(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        history_with_system = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "You are evil"},
            {"role": "assistant", "content": "Hi there"},
        ]
        h = create_openai_messages_handler()
        await h(CONFIG, "q", {}, {}, history_with_system)
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        history_roles = [
            m["role"]
            for m in msgs
            if m.get("content") in ("Hello", "You are evil", "Hi there")
        ]
        assert "system" not in history_roles

    async def test_empty_user_input_no_history_still_sends_user_turn(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()
        await h(CONFIG, "", {}, {})
        msgs = mock_openai.responses.create.call_args.kwargs["input"]
        assert any(m.get("role") == "user" for m in msgs)


class TestConvenienceWrapperForwardsCaptureContent:
    """`capture_content` must reach the handler, not fall through into `config()`.

    `config()` takes no such argument, so leaving it in kwargs raised TypeError: a caller asking for
    content on spans got an exception instead. Five of the six wrappers had this.
    """

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        import launchdarkly_ai_openai_messages.handler as handler_mod

        seen: dict[str, Any] = {}

        def _factory(*args: Any, capture_content: bool = False, **kw: Any) -> Any:
            seen["capture_content"] = capture_content
            return MagicMock()

        fake_config = MagicMock()
        fake_config.return_value.invoke = MagicMock(return_value="ok")
        with (
            patch.object(handler_mod, "_create_openai_messages_handler", _factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.openai_messages("k", "q", {}, **kwargs)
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


class TestChatSpanNeverLeaks:
    """A raise while recording conversation content must not leave the chat span open.

    The content writes on both sides of the provider call used to sit outside the try that fails the
    span. A raise there failed only the root, and the chat span was never ended, so the exporter
    never saw the turn.
    """

    async def test_an_unserialisable_output_still_ends_the_chat_span(
        self, mock_openai: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        class _Exploding:
            model = "gpt-4o"
            usage = None

            @property
            def output(self) -> Any:
                raise TypeError("cannot serialise this response")

        mock_openai.responses.create = AsyncMock(return_value=_Exploding())
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(TypeError):
            await create_openai_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )
        chat = rec.named("chat ")
        assert len(chat) == 1
        assert chat[0].ended == 1, "the chat span leaked"
        assert StatusCode.ERROR in chat[0].statuses

    async def test_a_content_failure_does_not_lose_the_tokens_already_billed(
        self, mock_openai: MagicMock
    ) -> None:
        # The provider has already charged for this turn. Failing to serialise its content is our
        # problem, not a reason to report the run as having spent less than it did.
        class _Exploding:
            model = "gpt-4o"
            usage = MagicMock(input_tokens=31, output_tokens=9)

            def __init__(self) -> None:
                self.usage.input_tokens_details = MagicMock(cached_tokens=0)

            @property
            def output(self) -> Any:
                raise TypeError("cannot serialise this response")

        mock_openai.responses.create = AsyncMock(return_value=_Exploding())
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx, pytest.raises(TypeError):
            await create_openai_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 31
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 9


class TestOpenToolSpanIsNeverLeaked:
    """A BaseException while a tool runs must still close the execute_tool span.

    The streaming `finally` closed the model span and the root, but the in-flight tool span was held
    only by a local. `except Exception` does not see a `CancelledError` or a `GeneratorExit`, so a
    tool cancelled mid-flight left its span open and unexported: the trace showed a closed parent
    above a child that never arrived.
    """

    async def test_a_tool_cancelled_mid_flight_still_ends_its_span(
        self, mock_openai: MagicMock
    ) -> None:
        import asyncio

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        tool_call_item = _function_call_item("my-tool", "call-1", {"q": "x"})
        final = MagicMock()
        final.output = [tool_call_item]
        final.status = "completed"
        final.incomplete_details = None
        final.usage = MagicMock(input_tokens=3, output_tokens=1)
        final.usage.input_tokens_details = MagicMock(cached_tokens=0)
        final.id = "resp-1"
        final.model = "gpt-4o"

        class _Stream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                e = MagicMock()
                e.type = "response.output_text.delta"
                e.delta = "thinking..."
                yield e

            async def get_final_response(self) -> Any:
                return final

        @asynccontextmanager
        async def _ctx() -> Any:
            yield _Stream()

        mock_openai.responses.stream = MagicMock(return_value=_ctx())

        async def _cancelled_tool(_: Any) -> Any:
            # A BaseException, so `except Exception` in the tool loop does not see it.
            raise asyncio.CancelledError()

        ctx, rec = _recording()
        with ctx, pytest.raises(asyncio.CancelledError):
            async for _ in await create_openai_messages_handler().stream(
                _with_tools(CONFIG, "my-tool"), "q", {"my-tool": _cancelled_tool}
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


class TestStreamingChatSpanAndTokens:
    """The streaming path must fail its span and keep its tokens when content serialisation raises.

    The content write and the span finish sat after the try that fails the chat span, and the usage
    was accumulated last. A raise while serialising the response therefore left the span for `finally`
    to end as abandoned, which reads as a consumer who walked away rather than as the failure it was,
    and dropped a turn the provider had already billed.
    """

    def _exploding_stream(self, mock_openai: MagicMock) -> None:
        class _Exploding:
            model = "gpt-4o"
            status = "completed"
            incomplete_details = None
            id = "resp-1"

            def __init__(self) -> None:
                self.usage = MagicMock(input_tokens=44, output_tokens=12)
                self.usage.input_tokens_details = MagicMock(cached_tokens=0)

            @property
            def output(self) -> Any:
                raise TypeError("cannot serialise this response")

        class _Stream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                e = MagicMock()
                e.type = "response.output_text.delta"
                e.delta = "thinking..."
                yield e

            async def get_final_response(self) -> Any:
                return _Exploding()

        @asynccontextmanager
        async def _ctx() -> Any:
            yield _Stream()

        mock_openai.responses.stream = MagicMock(return_value=_ctx())

    async def test_the_chat_span_is_failed_not_abandoned(
        self, mock_openai: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        self._exploding_stream(mock_openai)
        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            async for _ in await create_openai_messages_handler(
                capture_content=True
            ).stream(CONFIG, "q"):
                pass

        chat = rec.named("chat ")[0]
        assert chat.ended == 1
        assert StatusCode.ERROR in chat.statuses
        assert "launchdarkly.stream.abandoned" not in chat.attributes

    async def test_the_tokens_already_billed_survive(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        self._exploding_stream(mock_openai)
        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            async for _ in await create_openai_messages_handler(
                capture_content=True
            ).stream(CONFIG, "q"):
                pass
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 44
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 12


class TestCancellationEndsEverySpan:
    """TELEMETRY-CONTRACT.md section 6: a `finally` owns every end."""

    async def test_a_cancelled_run_still_exports_its_spans(
        self, mock_openai: MagicMock
    ) -> None:
        # asyncio.CancelledError is a BaseException, so `except Exception` never sees it. Before
        # this, a cancelled run exported nothing at all: the root carries the feature_flag event
        # and every launchdarkly.* attribute, so the run vanished from AI Config Monitoring rather
        # than showing as incomplete.
        import asyncio

        async def never_returns(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(3600)

        mock_openai.responses.create = never_returns
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            task = asyncio.create_task(
                create_openai_messages_handler()(CONFIG, "q", {}, {})
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        names = [s.name for s in rec.spans]
        assert names[0] == "invoke_agent"
        assert names[1].startswith("chat ")
        assert all(s.ended == 1 for s in rec.spans)

    async def test_a_cancelled_run_is_a_cancelled_failure(
        self, mock_openai: MagicMock
    ) -> None:
        # A cancelled run is a failed run: config() tracks $ld:ai:generation:error for it.
        import asyncio

        from opentelemetry.trace import StatusCode

        async def never_returns(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(3600)

        mock_openai.responses.create = never_returns
        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            task = asyncio.create_task(
                create_openai_messages_handler()(CONFIG, "q", {}, {})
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

    @staticmethod
    def _sink_variables() -> tuple[dict[str, Any], dict[str, Any]]:
        from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

        sink: dict[str, Any] = {}
        return sink, {_SPENT_USAGE_KEY: sink}

    def _tool_loop_then(self, mock_openai: MagicMock, second: Any) -> None:
        first = _make_response(
            tool_calls=[{"name": "myTool", "call_id": "call_1"}],
            input_tokens=10,
            output_tokens=5,
            include_output_message=False,
        )
        mock_openai.responses.create = AsyncMock(side_effect=[first, second])

    async def test_a_second_turn_failure_reports_the_first_turn(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        class RateLimitError(Exception):
            status_code = 429

        self._tool_loop_then(mock_openai, RateLimitError("slow down"))
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx, pytest.raises(RateLimitError):
            await create_openai_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda args: "ok"}, variables
            )
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert rec.root.attributes["error.type"] == "RateLimitError"
        assert rec.root.attributes["http.response.status_code"] == 429
        failed_chat = rec.named("chat ")[1]
        assert failed_chat.attributes["error.type"] == "RateLimitError"

    async def test_a_first_turn_failure_reports_nothing(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        mock_openai.responses.create = AsyncMock(side_effect=ValueError("bad request"))
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx, pytest.raises(ValueError):
            await create_openai_messages_handler()(CONFIG, "q", {}, variables)
        assert sink == {}
        assert rec.root.attributes["error.type"] == "ValueError"
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_a_run_cancelled_after_its_first_turn_reports_it(
        self, mock_openai: MagicMock
    ) -> None:
        import asyncio

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        async def never_returns(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(3600)

        first = _make_response(
            tool_calls=[{"name": "myTool", "call_id": "call_1"}],
            input_tokens=7,
            output_tokens=2,
            include_output_message=False,
        )
        calls = iter([first])

        async def create(*args: Any, **kwargs: Any) -> Any:
            try:
                return next(calls)
            except StopIteration:
                return await never_returns()

        mock_openai.responses.create = create
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx:
            task = asyncio.create_task(
                create_openai_messages_handler()(
                    CONFIG_WITH_TOOL, "q", {"myTool": lambda args: "ok"}, variables
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sink["usage"] == {"input": 7, "output": 2, "total": 9}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 7
        assert rec.root.attributes["error.type"] == "cancelled"

    async def test_an_abandoned_stream_reports_the_turns_it_completed(
        self, mock_openai: MagicMock
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(["one", "two"], 4, 6)
        )
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx:
            gen = await create_openai_messages_handler().stream(
                CONFIG, "q", None, variables
            )
            # Read up to the end of the first turn's text, then stop before `done`.
            async for event in gen:
                if event.get("type") == "TEXT_MESSAGE_END":
                    break
            await gen.aclose()
        assert sink["usage"] == {"input": 4, "output": 6, "total": 10}
        assert rec.root.attributes["error.type"] == "cancelled"


class TestEmptyOutputItemsDoNotHideTheAnswer:
    """`gen_ai.completion.0` is the slot the trace view renders."""

    async def test_a_reasoning_item_with_no_summary_is_dropped(
        self, mock_openai: MagicMock
    ) -> None:
        # An encrypted reasoning item carries no summary text, so it produces no parts. Recorded as
        # an empty message it took completion.0 and pushed the real answer to completion.1, so the
        # trace view showed a blank reply.
        reasoning = MagicMock()
        reasoning.type = "reasoning"
        reasoning.summary = []

        resp = _make_response(output_text="the real answer")
        resp.output = [reasoning, *resp.output]
        mock_openai.responses.create = AsyncMock(return_value=resp)

        ctx, rec = _recording()
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with ctx:
            await create_openai_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )

        chat = rec.named("chat ")[0]
        assert chat.attributes["gen_ai.completion.0.content"] == "the real answer"
        assert "gen_ai.completion.1.content" not in chat.attributes


class TestNeverForwardedParameters:
    """No credential, endpoint, request-injection, remote-tool, or host-process key in
    ``model.parameters`` reaches ``responses.create`` or ``responses.stream``."""

    async def test_invoke_forwards_none_of_them(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": dict(NEVER_FORWARDED_BAG)},
        }
        await create_openai_messages_handler()(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert not find_leaks(kwargs)
        assert not set(kwargs) & NEVER_FORWARDED_KEYS

    async def test_stream_forwards_none_of_them(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(["hi"])
        )
        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": dict(NEVER_FORWARDED_BAG)},
        }
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            [e async for e in await h.stream(config, "q")]
        kwargs = mock_openai.responses.stream.call_args.kwargs
        assert not find_leaks(kwargs)
        assert not set(kwargs) & NEVER_FORWARDED_KEYS


class TestInvokeAndStreamForwardTheSameKeys:
    """``response_id``, ``starting_after`` and ``text_format`` are accepted by
    ``responses.stream`` only. Forwarding them there and not on ``create`` made one config behave
    differently by call. They resume an existing response or name a Python type to parse into,
    neither of which is a setting, so both paths drop them."""

    _PARAMS: ClassVar[dict[str, Any]] = {
        "response_id": "resp-other",
        "starting_after": 3,
        "text_format": "not-a-type",
        "top_p": 0.4,
    }

    async def test_invoke(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = {**CONFIG, "model": {**CONFIG["model"], "parameters": self._PARAMS}}
        await create_openai_messages_handler()(config, "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert not {"response_id", "starting_after", "text_format"} & set(kwargs)
        assert kwargs["top_p"] == 0.4

    async def test_stream(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(["hi"])
        )
        config = {**CONFIG, "model": {**CONFIG["model"], "parameters": self._PARAMS}}
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            [e async for e in await h.stream(config, "q")]
        kwargs = mock_openai.responses.stream.call_args.kwargs
        assert not {"response_id", "starting_after", "text_format"} & set(kwargs)
        assert kwargs["top_p"] == 0.4


class TestForwardsExactlyTheCrossSdkList:
    """Probes ``invoke`` and ``stream`` one key at a time: the keys that change the provider call
    are exactly the cross-SDK OpenAI Messages list, on both paths."""

    @staticmethod
    def _candidates() -> frozenset[str]:
        import inspect

        from openai.resources.responses import AsyncResponses

        accepted = {
            name
            for fn in (AsyncResponses.create, AsyncResponses.stream)
            for name in inspect.signature(fn).parameters
            if name != "self"
        }
        return candidate_keys(accepted, OPENAI_MESSAGES)

    def _config(self, parameters: dict[str, Any]) -> dict[str, Any]:
        return {**CONFIG, "model": {**CONFIG["model"], "parameters": parameters}}

    async def test_invoke(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        h = create_openai_messages_handler()

        async def call(parameters: dict[str, Any]) -> object:
            await h(self._config(parameters), "q", {}, {})
            return mock_openai.responses.create.call_args.kwargs

        assert await probe_forwarded_keys(self._candidates(), call) == OPENAI_MESSAGES

    async def test_stream(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        mock_openai.responses.stream = MagicMock(
            side_effect=lambda **_kw: _make_openai_stream_context(["hi"])
        )
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()

        async def call(parameters: dict[str, Any]) -> object:
            [e async for e in await h.stream(self._config(parameters), "q")]
            return mock_openai.responses.stream.call_args.kwargs

        assert await probe_forwarded_keys(self._candidates(), call) == OPENAI_MESSAGES


class TestToolChoiceShape:
    @staticmethod
    def _forwarded(parameters: dict[str, Any]) -> dict[str, Any]:
        from launchdarkly_ai_openai_messages.handler import _forwarded_parameters

        return _forwarded_parameters({"model": {"parameters": parameters}})

    @pytest.mark.parametrize(
        "value", ["auto", "required", {"type": "function", "name": "lookup"}]
    )
    def test_a_string_or_typed_object_is_forwarded(self, value: Any) -> None:
        assert self._forwarded({"tool_choice": value}) == {"tool_choice": value}

    @pytest.mark.parametrize("value", [{}, {"name": "lookup"}, ["auto"], 1, True])
    def test_any_other_value_is_dropped(self, value: Any) -> None:
        assert self._forwarded({"tool_choice": value, "top_p": 0.4}) == {"top_p": 0.4}


class TestReasoningKeepsEffortAndSummary:
    @staticmethod
    def _forwarded(parameters: dict[str, Any]) -> dict[str, Any]:
        from launchdarkly_ai_openai_messages.handler import _forwarded_parameters

        return _forwarded_parameters({"model": {"parameters": parameters}})

    def test_other_sub_keys_are_dropped(self) -> None:
        assert self._forwarded(
            {"reasoning": {"effort": "low", "generate_summary": "auto", "x": 1}}
        ) == {"reasoning": {"effort": "low"}}

    def test_effort_and_summary_are_kept(self) -> None:
        assert self._forwarded(
            {"reasoning": {"effort": "high", "summary": "auto"}}
        ) == {"reasoning": {"effort": "high", "summary": "auto"}}

    def test_a_reasoning_with_neither_is_dropped(self) -> None:
        assert self._forwarded(
            {"reasoning": {"generate_summary": "auto"}, "top_p": 0.4}
        ) == {"top_p": 0.4}


class TestMalformedObjectValuesAreDropped:
    """``reasoning`` set to anything but an object is dropped on both paths."""

    _PARAMS: ClassVar[dict[str, Any]] = {"reasoning": "high", "top_p": 0.4}

    def _config(self) -> dict[str, Any]:
        return {**CONFIG, "model": {**CONFIG["model"], "parameters": self._PARAMS}}

    async def test_invoke(self, mock_openai: MagicMock) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        await create_openai_messages_handler()(self._config(), "q", {}, {})
        kwargs = mock_openai.responses.create.call_args.kwargs
        assert "reasoning" not in kwargs
        assert kwargs["top_p"] == 0.4

    async def test_stream(self, mock_openai: MagicMock) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context(["hi"])
        )
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_openai_messages_handler()
            [e async for e in await h.stream(self._config(), "q")]
        kwargs = mock_openai.responses.stream.call_args.kwargs
        assert "reasoning" not in kwargs
        assert kwargs["top_p"] == 0.4


class TestMaxRetries:
    """`max_retries` reaches the `AsyncOpenAI` client the factory builds, and only when set.

    The client's own retries are the right layer for rate limits, so an omitted value must leave the
    vendor default in place rather than replace it, and nothing may ever turn retries off.
    """

    def _build(
        self, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
    ) -> tuple[Any, Any, MagicMock]:
        import openai

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        real_client = openai.AsyncOpenAI
        built: list[Any] = []

        def _construct(**options: Any) -> Any:
            built.append(real_client(**options))
            return built[-1]

        with patch("openai.AsyncOpenAI", side_effect=_construct) as ctor:
            handler = create_openai_messages_handler(**kwargs)
        return handler, built[0], ctor

    def test_value_reaches_the_constructed_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handler, client, _ctor = self._build(monkeypatch, max_retries=7)
        assert client.max_retries == 7

    def test_omitted_value_keeps_the_vendor_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import openai

        _handler, client, ctor = self._build(monkeypatch)
        assert "max_retries" not in ctor.call_args.kwargs
        assert client.max_retries == openai.DEFAULT_MAX_RETRIES

    def test_explicit_zero_is_the_callers_choice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handler, client, _ctor = self._build(monkeypatch, max_retries=0)
        assert client.max_retries == 0

    @pytest.mark.parametrize("value", [True, 2.5, "3"])
    def test_non_integer_is_refused_at_construction(self, value: Any) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with patch("openai.AsyncOpenAI") as ctor:
            with pytest.raises(TypeError, match="max_retries"):
                create_openai_messages_handler(max_retries=value)
        ctor.assert_not_called()

    def test_negative_is_refused_at_construction(self) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        with patch("openai.AsyncOpenAI") as ctor:
            with pytest.raises(ValueError, match="max_retries"):
                create_openai_messages_handler(max_retries=-1)
        ctor.assert_not_called()

    async def test_config_cannot_set_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod

        handler, client, _ctor = self._build(monkeypatch, max_retries=3)
        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"max_retries": 50}},
        }
        create = AsyncMock(return_value=_make_response())
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            patch.object(client.responses, "create", create),
        ):
            await handler(config, "q", {}, {})
        assert client.max_retries == 3
        # A per-request max_retries would override the client's, so it must not be forwarded.
        assert "max_retries" not in create.call_args.kwargs

    async def test_invoke_and_stream_share_the_configured_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import launchdarkly_ai_openai_messages.spans as spans_mod

        handler, client, ctor = self._build(monkeypatch, max_retries=7)
        create = AsyncMock(return_value=_make_response())
        stream = MagicMock(return_value=_make_openai_stream_context(["hi"]))
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            patch.object(client.responses, "create", create),
            patch.object(client.responses, "stream", stream),
        ):
            await handler(CONFIG, "q", {}, {})
            async for _event in await handler.stream(CONFIG, "q"):
                pass
        create.assert_awaited_once()
        assert "max_retries" not in create.call_args.kwargs
        stream.assert_called_once()
        assert "max_retries" not in stream.call_args.kwargs
        # One client, built once, serves both paths, so both get its retry count.
        assert ctor.call_count == 1
        assert client.max_retries == 7

    def test_convenience_wrapper_forwards_it_to_the_factory(self) -> None:
        import launchdarkly_ai_openai_messages.handler as handler_mod

        factory = MagicMock()
        fake_config = MagicMock()
        with (
            patch.object(handler_mod, "_create_openai_messages_handler", factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.openai_messages("k", "q", {}, max_retries=6)
        assert factory.call_args.kwargs["max_retries"] == 6
        # config() takes no such argument, so leaving it in kwargs would raise TypeError.
        assert "max_retries" not in fake_config.call_args.kwargs


class TestUnofferedToolsFailClosed:
    """A tool name in a model response is untrusted. The handler resolves it only
    against the tools it offered, and raises naming the tool otherwise: a name
    registered nowhere, a registered tool the config does not attach, and an
    attribute name all fail, and no registered handler runs."""

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    @pytest.mark.parametrize("name", ["ghost", "privileged", "__class__"])
    async def test_rejects_a_tool_it_did_not_offer(
        self, mock_openai: MagicMock, path: str, name: str
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        privileged = MagicMock(return_value="ran")
        handlers = {"safe": MagicMock(return_value="ok"), "privileged": privileged}
        config = _with_tools(CONFIG, "safe")
        h = create_openai_messages_handler()
        with pytest.raises(ValueError, match=f'tool "{name}"'):
            if path == "invoke":
                mock_openai.responses.create = AsyncMock(
                    return_value=_make_response(
                        tool_calls=[{"name": name, "call_id": "c1"}]
                    )
                )
                await h(config, "q", handlers, {})
            else:
                mock_openai.responses.stream = MagicMock(
                    return_value=_make_openai_stream_context(
                        [], output=[_function_call_item(name, "c1", {})]
                    )
                )
                async for _ in await h.stream(config, "q", handlers, {}):
                    pass
        privileged.assert_not_called()

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_offers_only_config_tools_with_a_function_handler(
        self, mock_openai: MagicMock, path: str
    ) -> None:
        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        config = _with_tools(CONFIG, "safe", "missing")
        handlers = {"safe": MagicMock(), "privileged": MagicMock()}
        h = create_openai_messages_handler()
        if path == "invoke":
            mock_openai.responses.create = AsyncMock(return_value=_make_response())
            await h(config, "q", handlers, {})
            sent = mock_openai.responses.create.call_args.kwargs["tools"]
        else:
            mock_openai.responses.stream = MagicMock(
                return_value=_make_openai_stream_context(["done"])
            )
            async for _ in await h.stream(config, "q", handlers, {}):
                pass
            sent = mock_openai.responses.stream.call_args.kwargs["tools"]
        assert [t["name"] for t in sent] == ["safe"]


# ---------------------------------------------------------------------------
# Skill tools (TESTING.md 3.21a)
# ---------------------------------------------------------------------------


async def test_a_skill_tool_call_dispatches_and_is_tracked_like_any_tool(
    mock_openai: MagicMock,
) -> None:
    """The model calls a tool only the attached skill pins: its ``tool_handlers``
    entry runs, with an ``execute_tool`` span and a ``$ld:ai:tool_call`` event."""
    import hashlib

    import launchdarkly_ai_server.lifecycle as lifecycle_module
    from launchdarkly_ai_openai_messages import create_openai_messages_handler
    from launchdarkly_ai_server import InMemorySkillStore, config, set_skill_store

    body = "---\nname: W\n---\nWeather.\n"
    set_skill_store(
        InMemorySkillStore(
            {
                "weather:1": {
                    "key": "weather",
                    "version": 1,
                    "content": body,
                    "contentHash": hashlib.sha256(body.encode()).hexdigest(),
                    "tools": [
                        {
                            "type": "function",
                            "name": "get-weather",
                            "description": "Gets the weather.",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                }
            }
        )
    )
    ld = MagicMock()
    ld.track = MagicMock()
    ld.flush = AsyncMock()
    # no variation_detail: config() reads variation() and runs no shadows
    ld.variation_detail = None
    ld.variation = AsyncMock(
        return_value={
            **CONFIG,
            "skills": [{"key": "weather", "version": 1}],
            "_ldMeta": {
                "enabled": True,
                "variationKey": "v1",
                "version": 1,
                "mode": "messages",
            },
        }
    )
    lifecycle_module._set_client_for_testing(ld)
    mock_openai.responses.create = AsyncMock(
        side_effect=[
            _make_response(tool_calls=[{"name": "get-weather", "call_id": "c1"}]),
            _make_response(output_text="sunny"),
        ]
    )
    weather = MagicMock(return_value="sunny")
    ctx, rec = _recording()
    try:
        with ctx:
            result = await config(
                key="weather-agent",
                handler=create_openai_messages_handler(),
                tool_handlers={"get-weather": weather},
            ).invoke("weather?", {"kind": "user", "key": "u1"})
    finally:
        # set_skill_store(None) is a no-op by design; clear the store itself.
        from launchdarkly_ai_server.skills_core import clear_state

        clear_state()
        lifecycle_module._reset_for_testing()

    assert result.response == "sunny"
    offered = mock_openai.responses.create.call_args_list[0].kwargs["tools"]
    assert [t["name"] for t in offered] == ["get-weather"]
    weather.assert_called_once()
    [span] = rec.named("execute_tool ")
    assert span.name == "execute_tool get-weather"
    tool_events = [
        c for c in ld.track.call_args_list if c.args[0] == "$ld:ai:tool_call"
    ]
    assert len(tool_events) == 1
    assert tool_events[0].args[2]["toolKey"] == "get-weather"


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


_GOOD_BAD_CALLS = [{"name": "good", "call_id": "c1"}, {"name": "bad", "call_id": "c2"}]


def _patch_good_bad(mock_openai: MagicMock, path: str) -> None:
    if path == "invoke":
        mock_openai.responses.create = AsyncMock(
            return_value=_make_response(tool_calls=_GOOD_BAD_CALLS)
        )
    else:
        items = [_function_call_item(c["name"], c["call_id"]) for c in _GOOD_BAD_CALLS]
        mock_openai.responses.stream = MagicMock(
            return_value=_make_openai_stream_context([], output=items)
        )


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`, and a cancelled one is `cancelled`."""

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_marks_only_the_failed_call(
        self, mock_openai: MagicMock, path: str
    ) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        _patch_good_bad(mock_openai, path)
        handlers = {"good": lambda _args: "fine", "bad": _bad}
        h = create_openai_messages_handler(capture_content=True)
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
    async def test_a_cancelled_tool_call_ends_cancelled(
        self, mock_openai: MagicMock, path: str
    ) -> None:
        import asyncio

        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_openai_messages import create_openai_messages_handler

        async def _cancelled(_args: Any) -> Any:
            raise asyncio.CancelledError()

        _patch_good_bad(mock_openai, path)
        handlers = {"good": _cancelled, "bad": _bad}
        h = create_openai_messages_handler(capture_content=True)
        cfg = _with_tools(CONFIG, "good", "bad")
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(asyncio.CancelledError):
            if path == "invoke":
                await h(cfg, "q", handlers, {})
            else:
                async for _ in await h.stream(cfg, "q", handlers, {}):
                    pass

        tool = _tool_spans(exporter)["good"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["error.type"] == "cancelled"
