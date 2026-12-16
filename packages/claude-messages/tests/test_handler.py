"""
Tests for launchdarkly-ai-claude-messages handler.
Covers the generic handler tests.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic._base_client as _anthropic_base_client
import pytest

from tests.forwarding_spec import (
    CLAUDE_MESSAGES,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import (
    NEVER_FORWARDED_BAG,
    NEVER_FORWARDED_KEYS,
    find_leaks,
)

# anthropic>=1 builds its client on httpx2 and rejects an httpx client; use whichever it imports.
httpx = getattr(_anthropic_base_client, "httpx2", None) or _anthropic_base_client.httpx


# ---------------------------------------------------------------------------
# Fake anthropic response helpers
# ---------------------------------------------------------------------------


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


def _text_block(text: str) -> MagicMock:
    b = MagicMock()
    b.type = "text"
    b.text = text
    return b


def _tool_use_block(name: str, id: str = "tu1", input: dict | None = None) -> MagicMock:
    b = MagicMock()
    b.type = "tool_use"
    b.name = name
    b.id = id
    b.input = input or {}
    return b


class _Usage:
    """Anthropic's usage object, with only the fields Anthropic actually sets.

    A bare MagicMock would answer every cache attribute with a mock, which is not what a real
    response looks like and would let a handler read a cache field that was never reported.
    """

    def __init__(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read: int | None = None,
        cache_creation: int | None = None,
    ) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        if cache_read is not None:
            self.cache_read_input_tokens = cache_read
        if cache_creation is not None:
            self.cache_creation_input_tokens = cache_creation


def _anthropic_response(
    content: list[Any],
    stop_reason: str = "end_turn",
    input_tokens: int = 10,
    output_tokens: int = 5,
    cache_read: int | None = None,
    cache_creation: int | None = None,
) -> MagicMock:
    r = MagicMock()
    r.content = content
    r.stop_reason = stop_reason
    r.usage = _Usage(input_tokens, output_tokens, cache_read, cache_creation)
    return r


CONFIG = {
    "model": {"name": "claude-3-sonnet-20240229"},
    "provider": {"name": "Anthropic"},
    "instructions": "Be helpful.",
}
# A handler offers, and runs, only the tools its config attaches.
CONFIG_WITH_TOOL = {
    **CONFIG,
    "tools": {"myTool": {"type": "function", "parameters": {}}},
}


@pytest.fixture
def mock_anthropic(mocker):
    """Patches anthropic.AsyncAnthropic so no real network call is made."""
    mock_client = MagicMock()
    response = _anthropic_response([_text_block("Hello World")])
    mock_client.messages = MagicMock()
    mock_client.messages.create = AsyncMock(return_value=response)
    mocker.patch("anthropic.AsyncAnthropic", return_value=mock_client)
    return mock_client


# ---------------------------------------------------------------------------
# Factory function and metadata
# ---------------------------------------------------------------------------


class TestFactory:
    def test_returns_callable(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        assert callable(h)

    def test_attaches_provides_for(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        assert h.provides_for is not None

    def test_provides_for_values_are_correct(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        assert h.provides_for == ("Anthropic", "messages")

    def test_multiple_calls_return_independent_instances(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h1 = create_claude_messages_handler()
        h2 = create_claude_messages_handler()
        assert h1 is not h2


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    async def test_path_a_instructions(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "hi", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs.get("system") == "Be helpful."

    async def test_path_a_variable_substitution(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {**CONFIG, "instructions": "Hello {{name}}"}
        h = create_claude_messages_handler()
        await h(config, "q", {}, {"name": "Alice"})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["system"] == "Hello Alice"

    async def test_path_a_unresolved_placeholder_preserved(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {**CONFIG, "instructions": "Hello {{missing}}"}
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert "{{missing}}" in call_kwargs.get("system", "")

    async def test_path_b_messages_system_extracted(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            "model": {"name": "claude-3"},
            "provider": {"name": "Anthropic"},
            "messages": [
                {"role": "system", "content": "System prompt"},
                {"role": "user", "content": "Hello"},
            ],
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs.get("system") == "System prompt"

    async def test_path_b_conversation_history_order(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            "model": {"name": "claude-3"},
            "provider": {"name": "Anthropic"},
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
            ],
        }
        h = create_claude_messages_handler()
        await h(config, "Third", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        msgs = call_kwargs["messages"]
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"
        assert msgs[-1]["content"] == "Third"

    async def test_path_b_variable_substitution_in_messages(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            "model": {"name": "claude-3"},
            "provider": {"name": "Anthropic"},
            "messages": [{"role": "user", "content": "Hello {{name}}"}],
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {"name": "Bob"})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["messages"][0]["content"] == "Hello Bob"

    async def test_path_b_user_input_appended_as_final_turn(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            "model": {"name": "claude-3"},
            "provider": {"name": "Anthropic"},
            "messages": [{"role": "assistant", "content": "Hi"}],
        }
        h = create_claude_messages_handler()
        await h(config, "final-user-input", {}, {})
        msgs = mock_anthropic.messages.create.call_args.kwargs["messages"]
        assert msgs[-1]["role"] == "user"
        assert msgs[-1]["content"] == "final-user-input"

    async def test_path_c_empty_user_input_no_throw(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "", {}, {})  # must not raise

    async def test_path_c_undefined_user_input_no_throw(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, None, {}, {})  # must not raise  # type: ignore[arg-type]

    async def test_path_b_variable_substitution_in_system_message(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            "model": {"name": "claude-3"},
            "provider": {"name": "Anthropic"},
            "messages": [{"role": "system", "content": "Hello {{name}}"}],
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {"name": "World"})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs.get("system") == "Hello World"

    async def test_path_c_both_instructions_and_messages_messages_wins(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,  # instructions = "Be helpful."
            "messages": [
                {"role": "system", "content": "from-messages"},
            ],
        }
        # When both present, messages-mode handler sends the messages array
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        # messages take priority — system comes from messages, not instructions
        assert call_kwargs.get("system") == "from-messages"


# ---------------------------------------------------------------------------
# Tool conversion
# ---------------------------------------------------------------------------


class TestToolConversion:
    async def test_all_fields_forwarded(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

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
        h = create_claude_messages_handler()
        await h(config, "q", {name: lambda _: "" for name in config["tools"]}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        tools = call_kwargs.get("tools", [])
        assert len(tools) == 1
        assert tools[0]["name"] == "search"
        assert tools[0]["description"] == "Search the web"
        assert "properties" in tools[0]["input_schema"]

    async def test_multiple_tools_all_included(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "tools": {
                "t1": {"name": "t1", "type": "function", "parameters": {}},
                "t2": {"name": "t2", "type": "function", "parameters": {}},
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {name: lambda _: "" for name in config["tools"]}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert len(call_kwargs.get("tools", [])) == 2

    async def test_empty_tools_no_tools_sent(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert "tools" not in call_kwargs or call_kwargs.get("tools") == []

    async def test_custom_parameters_passthrough(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "tools": {
                "t1": {
                    "name": "t1",
                    "type": "function",
                    "parameters": {
                        "type": "object",
                        "properties": {"custom": {"type": "number"}},
                    },
                }
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {name: lambda _: "" for name in config["tools"]}, {})
        tools = mock_anthropic.messages.create.call_args.kwargs.get("tools", [])
        assert "custom" in tools[0]["input_schema"].get("properties", {})


# ---------------------------------------------------------------------------
# Tool execution loop
# ---------------------------------------------------------------------------


class TestModelParametersForwarding:
    async def test_snake_case_param_reaches_provider(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"top_p": 0.5}},
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["extra_body"]["top_p"] == 0.5

    async def test_max_tokens_default_preserved_without_parameters(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 1024

    async def test_config_max_tokens_wins_over_default(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"max_tokens": 42}},
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 42

    async def test_config_cannot_override_model_or_messages(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "tools": {
                "search": {"name": "search", "type": "function", "parameters": {}}
            },
            "model": {
                **CONFIG["model"],
                "parameters": {
                    "model": "not-the-real-model",
                    "messages": "not-the-real-messages",
                    "system": "not-the-real-system",
                    "tools": [{"name": "not-the-real-tool", "input_schema": {}}],
                },
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {"search": lambda _: ""}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["model"] == CONFIG["model"]["name"]
        assert call_kwargs["messages"] != "not-the-real-messages"
        assert (
            "system" not in call_kwargs
            or call_kwargs["system"] != "not-the-real-system"
        )
        assert [t["name"] for t in call_kwargs["tools"]] == ["search"]
        assert "not-the-real-tool" not in str(call_kwargs)

    async def test_call_unchanged_when_no_parameters_set(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert set(call_kwargs.keys()) == {"model", "max_tokens", "messages", "system"}

    async def test_streaming_forwards_snake_case_param(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, _ = _make_stream_context(["hi"])
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)
        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"top_p": 0.3}},
        }
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
        gen = await h.stream(config, "q", {}, {})
        async for _event in gen:
            pass
        call_kwargs = mock_anthropic.messages.stream.call_args.kwargs
        assert call_kwargs["extra_body"]["top_p"] == 0.3

    async def test_top_p_and_max_tokens_reach_the_wire(self) -> None:
        """Intercepts the real outgoing HTTP request with an httpx MockTransport, rather than
        asserting only on a mock of our own call, so this proves the values actually leave the
        process on the wire the real ``anthropic`` client builds.
        """
        import anthropic

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        captured: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-3-sonnet-20240229",
                    "content": [{"type": "text", "text": "hi"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 3, "output_tokens": 2},
                },
            )

        transport = httpx.MockTransport(_handler)
        real_client = anthropic.AsyncAnthropic(
            api_key="test-key", http_client=httpx.AsyncClient(transport=transport)
        )

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"temperature": 0.2, "top_p": 0.4, "max_tokens": 256},
            },
        }
        with patch("anthropic.AsyncAnthropic", return_value=real_client):
            h = create_claude_messages_handler()
        await h(config, "q", {}, {})

        # anthropic>=1 rejects these as keyword arguments; they still reach the wire via extra_body.
        assert captured["body"]["temperature"] == 0.2
        assert captured["body"]["top_p"] == 0.4
        assert captured["body"]["max_tokens"] == 256

    async def test_ui_key_the_sdk_rejects_is_dropped_without_raising(
        self, mock_anthropic: MagicMock
    ) -> None:
        """``effort`` has no top-level equivalent on ``messages.create``; without the rename it
        raises ``TypeError`` before this filter existed. Here it is set with no ``output_config``,
        so the effort rename applies and the call must not raise.
        """
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"effort": "low"}},
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["output_config"] == {"effort": "low"}

    async def test_transport_key_is_never_forwarded(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"top_p": 0.5, "extra_body": {"secret": "value"}},
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["extra_body"] == {"top_p": 0.5}

    async def test_stream_key_is_never_forwarded(
        self, mock_anthropic: MagicMock
    ) -> None:
        """The handler picks blocking vs. streaming by which client method it calls, not by a
        ``stream`` kwarg; a config setting it must not reach ``messages.create``."""
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"stream": True}},
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert "stream" not in call_kwargs


class TestEffortRename:
    async def test_explicit_output_config_effort_wins_over_top_level_effort(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {
                    "effort": "low",
                    "output_config": {"effort": "high"},
                },
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["output_config"] == {"effort": "high"}

    async def test_top_level_effort_moves_into_output_config_when_absent(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"effort": "medium"}},
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["output_config"] == {"effort": "medium"}

    async def test_top_level_effort_merges_into_an_output_config_without_effort(
        self, mock_anthropic: MagicMock
    ) -> None:
        """An ``output_config`` present without its own ``effort`` gains the top-level
        ``effort``, and its other keys are dropped."""
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {
                    "effort": "low",
                    "output_config": {"some_other_key": "kept"},
                },
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["output_config"] == {"effort": "low"}

    async def test_top_level_effort_replaces_a_non_string_output_config_effort(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"effort": "low", "output_config": {"effort": 5}},
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs["output_config"] == {"effort": "low"}


class TestToolExecutionLoop:
    async def test_single_tool_call_then_done(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        tool_resp = _anthropic_response(
            [_tool_use_block("search", id="tu1")], stop_reason="tool_use"
        )
        final_resp = _anthropic_response([_text_block("result after tool")])
        mock_anthropic.messages.create = AsyncMock(side_effect=[tool_resp, final_resp])
        tool_fn = AsyncMock(return_value="search result")
        h = create_claude_messages_handler()
        config = {
            **CONFIG,
            "tools": {
                "search": {"name": "search", "type": "function", "parameters": {}}
            },
        }
        result = await h(config, "q", {"search": tool_fn}, {})
        assert mock_anthropic.messages.create.call_count == 2
        tool_fn.assert_called_once()
        assert "after tool" in result["output"]

    async def test_tool_not_found_throws(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        tool_resp = _anthropic_response(
            [_tool_use_block("unknown_tool")], stop_reason="tool_use"
        )
        mock_anthropic.messages.create = AsyncMock(return_value=tool_resp)
        h = create_claude_messages_handler()
        config = {
            **CONFIG,
            "tools": {"other": {"name": "other", "type": "function", "parameters": {}}},
        }
        with pytest.raises(Exception, match="No handler"):
            await h(config, "q", {}, {})

    async def test_tool_handler_throws_propagates(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        tool_resp = _anthropic_response([_tool_use_block("t1")], stop_reason="tool_use")
        mock_anthropic.messages.create = AsyncMock(return_value=tool_resp)
        fn = AsyncMock(side_effect=RuntimeError("tool failed"))
        h = create_claude_messages_handler()
        config = {
            **CONFIG,
            "tools": {"t1": {"name": "t1", "type": "function", "parameters": {}}},
        }
        with pytest.raises(RuntimeError, match="tool failed"):
            await h(config, "q", {"t1": fn}, {})

    async def test_no_tools_in_config_handler_never_invoked(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        tool_fn = AsyncMock()
        h = create_claude_messages_handler()
        await h(CONFIG, "q", {"t1": tool_fn}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert "tools" not in call_kwargs or not call_kwargs.get("tools")
        tool_fn.assert_not_called()

    async def test_multiple_consecutive_tool_calls(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        resp1 = _anthropic_response(
            [_tool_use_block("t1", "id1")], stop_reason="tool_use"
        )
        resp2 = _anthropic_response(
            [_tool_use_block("t2", "id2")], stop_reason="tool_use"
        )
        resp3 = _anthropic_response([_text_block("final")])
        mock_anthropic.messages.create = AsyncMock(side_effect=[resp1, resp2, resp3])
        fn1 = AsyncMock(return_value="r1")
        fn2 = AsyncMock(return_value="r2")
        cfg = {
            **CONFIG,
            "tools": {
                "t1": {"name": "t1", "type": "function", "parameters": {}},
                "t2": {"name": "t2", "type": "function", "parameters": {}},
            },
        }
        h = create_claude_messages_handler()
        result = await h(cfg, "q", {"t1": fn1, "t2": fn2}, {})
        fn1.assert_called_once()
        fn2.assert_called_once()
        assert result["output"] == "final"


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------
# Span recording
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
    """Stands in for the ``trace`` module inside ``spans.py`` and records every span opened.

    Replaces the old single-MagicMock approach, which could not see a span tree at all: every span
    was the same object, so a parent and its children were indistinguishable.
    """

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
    import launchdarkly_ai_claude_messages.spans as spans_mod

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
        self, mock_anthropic: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert rec.root.name == "invoke_agent"
        assert rec.root.attributes["gen_ai.operation.name"] == "invoke_agent"

    async def test_emits_one_chat_child_per_model_turn(
        self, mock_anthropic: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        chats = rec.named("chat ")
        assert len(chats) == 1
        assert chats[0].name == "chat claude-3-sonnet-20240229"
        assert chats[0].attributes["gen_ai.operation.name"] == "chat"
        # Parented to the root, not to nothing.
        assert chats[0].context == ("context-of", rec.root)

    async def test_names_the_chat_span_after_the_model(
        self, mock_anthropic: MagicMock
    ) -> None:
        # The semantic conventions name an inference span `{operation} {model}`. A bare `chat` tells
        # a reader nothing about which model ran.
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        cfg = {**CONFIG, "model": {"name": "claude-opus-4"}}
        with ctx:
            await create_claude_messages_handler()(cfg, "q", {}, {})
        assert "chat claude-opus-4" in rec.names

    async def test_emits_a_chat_span_per_turn_of_a_tool_loop(
        self, mock_anthropic: MagicMock
    ) -> None:
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1", {"a": 1})], stop_reason="tool_use"
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "result"}, {}
            )
        assert len(rec.named("chat ")) == 2

    async def test_emits_an_execute_tool_span_per_tool_call(
        self, mock_anthropic: MagicMock
    ) -> None:
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1", {"a": 1})], stop_reason="tool_use"
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "result"}, {}
            )
        tools = rec.named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].name == "execute_tool myTool"
        assert tools[0].attributes["gen_ai.operation.name"] == "execute_tool"
        assert tools[0].attributes["gen_ai.tool.name"] == "myTool"
        assert tools[0].attributes["gen_ai.tool.call.id"] == "tu1"

    async def test_tool_spans_are_siblings_of_chat_not_children(
        self, mock_anthropic: MagicMock
    ) -> None:
        # Both take the root's context. See TELEMETRY-CONTRACT.md section 1.
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1")], stop_reason="tool_use"
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.named("execute_tool ")[0].context == ("context-of", rec.root)

    async def test_every_span_is_ended(self, mock_anthropic: MagicMock) -> None:
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1")], stop_reason="tool_use"
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)


class TestRootSpanAttributes:
    """TELEMETRY-CONTRACT.md sections 2 and 2a."""

    async def test_writes_both_provider_keys_and_the_requested_model(
        self, mock_anthropic: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        attrs = rec.root.attributes
        assert attrs["gen_ai.system"] == "anthropic"
        assert attrs["gen_ai.provider.name"] == "anthropic"
        assert attrs["gen_ai.request.model"] == "claude-3-sonnet-20240229"

    async def test_response_model_is_the_requested_name(
        self, mock_anthropic: MagicMock
    ) -> None:
        # Anthropic does not resolve an alias to a different snapshot, so there is no other value
        # to report. Section 2a.
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert (
            rec.root.attributes["gen_ai.response.model"] == "claude-3-sonnet-20240229"
        )

    async def test_carries_the_launchdarkly_attributes_and_feature_flag_event(
        self, mock_anthropic: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        variables = {
            "__ld": {
                "configKey": "k",
                "variationKey": "v",
                "runId": "r",
                "graphKey": "g",
            }
        }
        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, variables)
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
        self, mock_anthropic: MagicMock
    ) -> None:
        # The root is the only span a config-scoped query finds; children must not duplicate it.
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1")], stop_reason="tool_use"
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, variables
            )
        for child in rec.spans[1:]:
            assert not [k for k in child.attributes if k.startswith("launchdarkly.")]
            assert "feature_flag" not in [n for n, _ in child.events]

    async def test_carries_the_run_total_not_one_turn(
        self, mock_anthropic: MagicMock
    ) -> None:
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1")],
                    stop_reason="tool_use",
                    input_tokens=10,
                    output_tokens=1,
                ),
                _anthropic_response(
                    [_text_block("done")], input_tokens=20, output_tokens=2
                ),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 30
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 3
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 33


class TestChatSpanAttributes:
    """TELEMETRY-CONTRACT.md sections 3, 5 and 8."""

    async def test_writes_all_seven_usage_attributes_including_zeros(
        self, mock_anthropic: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 10
        assert attrs["gen_ai.usage.output_tokens"] == 5
        assert attrs["gen_ai.usage.total_tokens"] == 15
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 0
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 0
        assert attrs["gen_ai.usage.prompt_tokens"] == 10
        assert attrs["gen_ai.usage.completion_tokens"] == 5

    async def test_folds_cache_tokens_into_the_input_total(
        self, mock_anthropic: MagicMock
    ) -> None:
        # Anthropic reports cache beside input, so the real input is the sum of all three. This is
        # the assertion that catches a fold in the wrong direction.
        mock_anthropic.messages.create = AsyncMock(
            return_value=_anthropic_response(
                [_text_block("hi")],
                input_tokens=3,
                output_tokens=10,
                cache_read=19971,
                cache_creation=3580,
            )
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 23554
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 19971
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 3580
        assert attrs["gen_ai.usage.total_tokens"] == 23564

    async def test_yields_raw_usage_so_parse_usage_folds_exactly_once(
        self, mock_anthropic: MagicMock
    ) -> None:
        # The returned bag keeps the cache fields unfolded. Returning a pre-folded input alongside
        # them would count the cache twice downstream.
        mock_anthropic.messages.create = AsyncMock(
            return_value=_anthropic_response(
                [_text_block("hi")],
                input_tokens=3,
                output_tokens=1,
                cache_read=100,
                cache_creation=50,
            )
        )
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        result = await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert result["usage"]["input_tokens"] == 3
        assert result["usage"]["cache_read_input_tokens"] == 100
        assert result["usage"]["cache_creation_input_tokens"] == 50

    async def test_reports_the_mapped_finish_reason(
        self, mock_anthropic: MagicMock
    ) -> None:
        # Anthropic's `end_turn` is semconv's `stop`.
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "stop"
        ]

    async def test_maps_tool_use_to_tool_calls(self, mock_anthropic: MagicMock) -> None:
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1")], stop_reason="tool_use"
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        first = rec.named("chat ")[0]
        assert first.attributes["gen_ai.response.finish_reasons"] == ["tool_calls"]

    async def test_omits_the_finish_reason_when_the_provider_gives_none(
        self, mock_anthropic: MagicMock
    ) -> None:
        mock_anthropic.messages.create = AsyncMock(
            return_value=_anthropic_response([_text_block("hi")], stop_reason=None)
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert "gen_ai.response.finish_reasons" not in rec.named("chat ")[0].attributes

    async def test_sets_status_ok_on_a_successful_turn(
        self, mock_anthropic: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert StatusCode.OK in rec.named("chat ")[0].statuses


class TestContentCapture:
    """TELEMETRY-CONTRACT.md section 7."""

    async def test_emits_content_by_default(self, mock_anthropic: MagicMock) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert any(
            "gen_ai.input.messages" in span.attributes
            or any(key.startswith("gen_ai.prompt") for key in span.attributes)
            for span in rec.spans
        )

    async def test_emits_no_content_when_capture_content_is_false(
        self, mock_anthropic: MagicMock
    ) -> None:
        # An explicit false still strips conversation content. This is the opt-out.
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler(capture_content=False)(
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
        self, mock_anthropic: MagicMock
    ) -> None:
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )
        chat = rec.named("chat ")[0]
        assert chat.attributes["gen_ai.prompt.0.role"] == "system"
        assert chat.attributes["gen_ai.prompt.0.content"] == "Be helpful."
        assert "gen_ai.input.messages" in chat.attributes
        assert chat.attributes["gen_ai.completion.0.content"] == "Hello World"
        assert "gen_ai.output.messages" in chat.attributes

    async def test_records_the_tool_catalog_on_the_chat_span_when_enabled(
        self, mock_anthropic: MagicMock
    ) -> None:
        import json

        cfg = {
            **CONFIG,
            "tools": {"myTool": {"description": "d", "parameters": {"type": "object"}}},
        }
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler(capture_content=True)(
                cfg, "q", {"myTool": lambda _: "r"}, {}
            )
        definitions = json.loads(
            rec.named("chat ")[0].attributes["gen_ai.tool.definitions"]
        )
        assert definitions[0]["name"] == "myTool"
        assert definitions[0]["type"] == "function"

    async def test_records_tool_arguments_and_results_when_enabled(
        self, mock_anthropic: MagicMock
    ) -> None:
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1", {"city": "NYC"})],
                    stop_reason="tool_use",
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler(capture_content=True)(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "72F"}, {}
            )
        tool = rec.named("execute_tool ")[0]
        assert tool.attributes["gen_ai.tool.call.arguments"] == '{"city":"NYC"}'
        assert tool.attributes["gen_ai.tool.call.result"] == "72F"

    async def test_still_writes_the_legacy_content_events_when_enabled(
        self, mock_anthropic: MagicMock
    ) -> None:
        # Redundant and deprecated, but every published version emitted them.
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            await create_claude_messages_handler(capture_content=True)(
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
        self, mock_anthropic: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        mock_anthropic.messages.create = AsyncMock(
            side_effect=RuntimeError("api error")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert len(chat.exceptions) == 1
        assert StatusCode.ERROR in chat.statuses
        assert chat.ended == 1

    async def test_fails_the_root_span_too(self, mock_anthropic: MagicMock) -> None:
        from opentelemetry.trace import StatusCode

        mock_anthropic.messages.create = AsyncMock(
            side_effect=RuntimeError("api error")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert len(rec.root.exceptions) == 1
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_fails_the_execute_tool_span_when_a_tool_raises(
        self, mock_anthropic: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        mock_anthropic.messages.create = AsyncMock(
            return_value=_anthropic_response(
                [_tool_use_block("myTool", "tu1")], stop_reason="tool_use"
            )
        )

        def _boom(_: Any) -> Any:
            raise RuntimeError("tool exploded")

        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx, pytest.raises(RuntimeError, match="tool exploded"):
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": _boom}, {}
            )
        tool = rec.named("execute_tool ")[0]
        assert len(tool.exceptions) == 1
        assert StatusCode.ERROR in tool.statuses
        assert tool.ended == 1

    async def test_reports_the_spend_of_completed_turns_on_a_failed_run(
        self, mock_anthropic: MagicMock
    ) -> None:
        # The first turn was billed. The root is the only span a config-scoped cost query finds it on.
        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1")],
                    stop_reason="tool_use",
                    input_tokens=40,
                    output_tokens=7,
                ),
                RuntimeError("second turn died"),
            ]
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: "r"}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 40
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 7

    async def test_writes_no_usage_when_no_turn_ever_reported_any(
        self, mock_anthropic: MagicMock
    ) -> None:
        # All-zero attributes would assert the run cost nothing, which a run whose first call died
        # mid-flight cannot claim. An absent attribute correctly says "unknown".
        mock_anthropic.messages.create = AsyncMock(
            side_effect=RuntimeError("died on the first call")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx, pytest.raises(RuntimeError):
            await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_rethrows_error(self, mock_anthropic: MagicMock) -> None:
        mock_anthropic.messages.create = AsyncMock(side_effect=RuntimeError("rethrown"))
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        with pytest.raises(RuntimeError, match="rethrown"):
            await h(CONFIG, "q", {}, {})


# ---------------------------------------------------------------------------
# Structured output (outputFormat)
# ---------------------------------------------------------------------------


class TestOutputFormat:
    async def test_absent_output_format_no_change(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        system = call_kwargs.get("system", "")
        assert "schema" not in system.lower()

    async def test_output_format_appends_schema_instruction_to_system(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "outputFormat": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            },
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        system = call_kwargs.get("system", "")
        assert "schema" in system.lower() or "JSON" in system

    async def test_output_format_with_messages_system_appended(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            "model": {"name": "claude-3"},
            "provider": {"name": "Anthropic"},
            "messages": [{"role": "system", "content": "base-system"}],
            "outputFormat": {"type": "object"},
        }
        h = create_claude_messages_handler()
        await h(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        system = call_kwargs.get("system", "")
        assert "base-system" in system
        assert "JSON" in system or "schema" in system.lower()


# ---------------------------------------------------------------------------
# Convenience export
# ---------------------------------------------------------------------------


class TestConvenienceExport:
    def test_calls_through_to_model_call(self, mock_anthropic: MagicMock) -> None:
        import launchdarkly_ai_claude_messages.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_claude_messages.handler import claude_messages

            ctx = {"kind": "user", "key": "u1"}
            claude_messages("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        call_kwargs = mock_config_fn.call_args.kwargs
        assert call_kwargs.get("key") == "my-flag"
        handler = call_kwargs.get("handler")
        assert handler is not None
        assert handler.provides_for == ("Anthropic", "messages")
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )

    def test_callable_without_extra_kwargs(self) -> None:
        import launchdarkly_ai_claude_messages.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_claude_messages.handler import claude_messages

            ctx = {"kind": "user", "key": "u1"}
            claude_messages("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def _make_stream_event(text: str) -> MagicMock:
    e = MagicMock()
    e.type = "content_block_delta"
    e.delta = MagicMock()
    e.delta.type = "text_delta"
    e.delta.text = text
    return e


def _make_stream_context(
    chunks: list[str], input_tok: int = 5, output_tok: int = 3
) -> Any:
    """Returns a mock anthropic stream context manager."""
    events = [_make_stream_event(c) for c in chunks]
    final_msg = MagicMock()
    final_msg.stop_reason = "end_turn"
    final_msg.usage = _Usage(input_tok, output_tok)
    final_msg.content = []

    class _FakeStream:
        def __aiter__(self) -> AsyncIterator[Any]:
            return self._iter()

        async def _iter(self) -> AsyncIterator[Any]:
            for e in events:
                yield e

        async def get_final_message(self) -> Any:
            return final_msg

    @asynccontextmanager
    async def _ctx_mgr() -> AsyncGenerator[Any, None]:
        yield _FakeStream()

    stream_mgr = _ctx_mgr()
    return stream_mgr, final_msg


class TestStreaming:
    def _patch_stream(
        self,
        mock_anthropic: MagicMock,
        chunks: list[str],
        input_tok: int = 5,
        output_tok: int = 3,
    ) -> None:
        ctx, _ = _make_stream_context(chunks, input_tok, output_tok)
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)

    async def test_stream_defined_and_async_generator(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        self._patch_stream(mock_anthropic, ["hi"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
        assert h.has_stream
        gen = await h.stream(CONFIG, "q")
        assert hasattr(gen, "__aiter__")

    async def test_yields_chunk_events_for_text_deltas(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        self._patch_stream(mock_anthropic, ["hello ", "world"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        deltas = [e["delta"] for e in events if e.get("type") == "TEXT_MESSAGE_CONTENT"]
        assert deltas == ["hello ", "world"]
        assert events[0]["type"] == "TEXT_MESSAGE_START"
        assert events[-2]["type"] == "TEXT_MESSAGE_END"

    async def test_tool_lifecycle_hides_payloads_until_capture_is_on(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        block = MagicMock()
        block.type = "tool_use"
        block.id = "c1"
        block.name = "search"
        block.input = {"q": "x"}

        async def search(_args: dict[str, Any]) -> str:
            return "secret"

        async def _events(capture: bool) -> list[dict[str, Any]]:
            first_ctx, first_final = _make_stream_context(["Looking"])
            first_final.stop_reason = "tool_use"
            first_final.content = [block]
            second_ctx, _second_final = _make_stream_context(["Done"])
            mock_anthropic.messages.stream = MagicMock(
                side_effect=[first_ctx, second_ctx]
            )
            with patch.object(spans_mod, "_HAS_OTEL", False):
                handler = create_claude_messages_handler(capture_content=capture)
                return [
                    event
                    async for event in await handler.stream(
                        {
                            **CONFIG,
                            "tools": {"search": {"type": "function", "parameters": {}}},
                        },
                        "q",
                        {"search": search},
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
        assert args["delta"] == '{"q":"x"}'
        shown_result = next(
            event for event in shown if event["type"] == "TOOL_CALL_RESULT"
        )
        assert shown_result["content"] == "secret"

    async def test_a_streamed_tool_without_tool_use_is_closed(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        started = MagicMock()
        started.type = "content_block_start"
        started.index = 0
        block = MagicMock()
        block.type = "tool_use"
        block.id = "c1"
        block.name = "search"
        started.content_block = block
        _ctx, final = _make_stream_context([])
        final.stop_reason = "end_turn"

        class _Stream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield started
                yield _make_stream_event("Hi")

            async def get_final_message(self) -> Any:
                return final

        @asynccontextmanager
        async def _mgr() -> AsyncGenerator[Any, None]:
            yield _Stream()

        mock_anthropic.messages.stream = MagicMock(return_value=_mgr())
        with patch.object(spans_mod, "_HAS_OTEL", False):
            handler = create_claude_messages_handler()
            events = [event async for event in await handler.stream(CONFIG, "q")]
        start = next(event for event in events if event["type"] == "TOOL_CALL_START")
        assert start["toolCallId"] == "c1"
        assert start["toolCallName"] == "search"
        assert any(
            event["type"] == "TOOL_CALL_RESULT" and event["toolCallId"] == "c1"
            for event in events
        )

    async def test_a_failed_tool_closes_its_siblings(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, final = _make_stream_context([])
        final.stop_reason = "tool_use"
        final.content = [
            _tool_use_block("boom", "c1"),
            _tool_use_block("later", "c2"),
        ]
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)

        def boom(_args: dict[str, Any]) -> str:
            raise RuntimeError("nope")

        seen: list[dict[str, Any]] = []
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            pytest.raises(RuntimeError, match="nope"),
        ):
            handler = create_claude_messages_handler()
            async for event in await handler.stream(
                {
                    **CONFIG,
                    "tools": {
                        "boom": {"type": "function", "parameters": {}},
                        "later": {"type": "function", "parameters": {}},
                    },
                },
                "q",
                {"boom": boom, "later": lambda _args: "ok"},
            ):
                seen.append(event)
        results = {
            event["toolCallId"] for event in seen if event["type"] == "TOOL_CALL_RESULT"
        }
        assert results == {"c1", "c2"}

    async def test_a_stream_error_closes_an_opened_tool(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        started = MagicMock()
        started.type = "content_block_start"
        started.index = 0
        block = MagicMock()
        block.type = "tool_use"
        block.id = "c1"
        block.name = "search"
        started.content_block = block

        class _Stream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield started
                raise RuntimeError("stream broke")

            async def get_final_message(self) -> Any:
                raise AssertionError("final message is not read")

        @asynccontextmanager
        async def _mgr() -> AsyncGenerator[Any, None]:
            yield _Stream()

        mock_anthropic.messages.stream = MagicMock(return_value=_mgr())
        seen: list[dict[str, Any]] = []
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            pytest.raises(RuntimeError, match="stream broke"),
        ):
            handler = create_claude_messages_handler()
            async for event in await handler.stream(CONFIG, "q"):
                seen.append(event)
        assert any(
            event["type"] == "TOOL_CALL_RESULT" and event["toolCallId"] == "c1"
            for event in seen
        )

    async def test_all_chunks_before_done(self, mock_anthropic: MagicMock) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        self._patch_stream(mock_anthropic, ["a", "b"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        done_idx = next(i for i, e in enumerate(events) if e.get("type") == "done")
        for e in events[done_idx + 1 :]:
            assert e.get("type") != "chunk"

    async def test_yields_exactly_one_done_event(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        self._patch_stream(mock_anthropic, ["x"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        done_events = [e for e in events if e.get("type") == "done"]
        assert len(done_events) == 1

    async def test_done_event_carries_usage(self, mock_anthropic: MagicMock) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        self._patch_stream(mock_anthropic, ["text"], input_tok=7, output_tok=3)
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        done = next(e for e in events if e.get("type") == "done")
        assert done["usage"]["input_tokens"] == 7
        assert done["usage"]["output_tokens"] == 3

    async def test_done_event_carries_accumulated_output(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        self._patch_stream(mock_anthropic, ["hello ", "world"])
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
            events = [e async for e in await h.stream(CONFIG, "q")]
        done = next(e for e in events if e.get("type") == "done")
        assert done["output"] == "hello world"

    async def test_generator_throws_on_provider_error(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        @asynccontextmanager
        async def _bad_ctx() -> AsyncGenerator[Any, None]:
            raise RuntimeError("stream error")
            yield  # make it a generator

        mock_anthropic.messages.stream = MagicMock(return_value=_bad_ctx())
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
            with pytest.raises(RuntimeError, match="stream error"):
                async for _ in await h.stream(CONFIG, "q"):
                    pass


# ---------------------------------------------------------------------------
# None user_input must not produce None content
# ---------------------------------------------------------------------------


class TestNoneUserInput:
    """When user_input is None, the user-role message
    content sent to the provider must be '' not None."""

    async def test_none_user_input_instructions_path_no_none_content(
        self, mock_anthropic: MagicMock
    ) -> None:
        """When instructions path is taken and user_input=None, no message in
        the API call may have content=None."""
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        captured: list[Any] = []

        async def _capture(**kwargs: Any) -> Any:
            captured.append(kwargs)
            return _anthropic_response([_text_block("ok")])

        mock_anthropic.messages.create = _capture
        h = create_claude_messages_handler()
        await h(CONFIG, None, {}, {})

        assert captured, "messages.create was not called"
        msgs = captured[0].get("messages", [])
        for msg in msgs:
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

    def _tool_use_response(self, id: str = "tu1") -> MagicMock:
        return _anthropic_response(
            content=[_tool_use_block("myTool", id=id, input={})],
            stop_reason="tool_use",
            input_tokens=1,
            output_tokens=1,
        )

    async def test_invoke_throws_after_max_steps(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        tool_resp = self._tool_use_response()
        mock_anthropic.messages.create = AsyncMock(return_value=tool_resp)

        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_claude_messages_handler()
        with pytest.raises(RuntimeError, match="maximum number of steps"):
            await h(cfg, "q", {"myTool": lambda _: "result"})

    async def test_invoke_succeeds_at_exactly_max_steps(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        tool_resp = self._tool_use_response()
        final_resp = _anthropic_response([_text_block("Done")])
        mock_anthropic.messages.create = AsyncMock(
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
        h = create_claude_messages_handler()
        result = await h(cfg, "q", {"myTool": lambda _: "result"})
        assert result["output"] == "Done"

    async def test_stream_throws_after_max_steps(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        def _make_stream_cm(tool_name: str = "myTool") -> Any:
            @asynccontextmanager
            async def _ctx() -> AsyncGenerator:
                async def _iter() -> AsyncGenerator:
                    yield MagicMock(
                        type="content_block_delta",
                        delta=MagicMock(type="text_delta", text=""),
                    )

                mock_s = MagicMock()
                mock_s.__aiter__ = lambda _: _iter().__aiter__()
                final = _anthropic_response(
                    content=[_tool_use_block(tool_name, id="tu1", input={})],
                    stop_reason="tool_use",
                )
                mock_s.get_final_message = AsyncMock(return_value=final)
                yield mock_s

            return _ctx()

        mock_anthropic.messages.stream = MagicMock(
            side_effect=lambda **_: _make_stream_cm()
        )

        cfg = {**CONFIG, "tools": {"myTool": {"type": "function", "parameters": {}}}}
        h = create_claude_messages_handler()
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
        mock_anthropic: MagicMock,
        chunks: list[str],
        input_tok: int = 5,
        output_tok: int = 3,
    ) -> None:
        ctx, _ = _make_stream_context(chunks, input_tok, output_tok)
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)

    async def test_opens_the_same_root_span_name_as_the_blocking_path(
        self, mock_anthropic: MagicMock
    ) -> None:
        # A consumer must not be able to tell from the trace which path ran.
        self._patch_stream(mock_anthropic, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            async for _ in await create_claude_messages_handler().stream(CONFIG, "q"):
                pass
        assert rec.root.name == "invoke_agent"
        assert "chat claude-3-sonnet-20240229" in rec.names

    async def test_carries_the_launchdarkly_attributes_on_the_root(
        self, mock_anthropic: MagicMock
    ) -> None:
        self._patch_stream(mock_anthropic, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            async for _ in await create_claude_messages_handler().stream(
                CONFIG, "q", None, variables
            ):
                pass
        attrs = rec.root.attributes
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "k"
        assert attrs["launchdarkly.variation.key"] == "v"
        assert attrs["launchdarkly.run.id"] == "r"

    async def test_ends_every_span_once_when_the_stream_completes(
        self, mock_anthropic: MagicMock
    ) -> None:
        self._patch_stream(mock_anthropic, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            async for _ in await create_claude_messages_handler().stream(CONFIG, "q"):
                pass
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)
        assert "launchdarkly.stream.abandoned" not in rec.root.attributes

    async def test_writes_the_run_total_to_the_root(
        self, mock_anthropic: MagicMock
    ) -> None:
        self._patch_stream(mock_anthropic, ["hi"], input_tok=11, output_tok=4)
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            async for _ in await create_claude_messages_handler().stream(CONFIG, "q"):
                pass
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 11
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 15

    async def test_an_abandoned_stream_still_ends_and_exports_every_span(
        self, mock_anthropic: MagicMock
    ) -> None:
        # A consumer that breaks out mid-stream makes the generator run `finally` without ever
        # entering `except`: GeneratorExit is a BaseException. Without the cleanup there the root is
        # never ended, so it is never exported, and the whole run vanishes from AI Config Monitoring
        # along with the feature_flag event it carries.
        self._patch_stream(mock_anthropic, ["one", "two", "three"])
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            gen = await create_claude_messages_handler().stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.ended == 1
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)

    async def test_an_abandoned_stream_is_a_cancelled_failure(
        self, mock_anthropic: MagicMock
    ) -> None:
        # A caller that stops reading cancelled the run. config() tracks
        # $ld:ai:generation:error for it, so the root says ERROR with error.type cancelled.
        from opentelemetry.trace import StatusCode

        self._patch_stream(mock_anthropic, ["one", "two", "three"])
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            gen = await create_claude_messages_handler().stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.attributes["launchdarkly.stream.abandoned"] is True
        assert rec.root.attributes["launchdarkly.run.cancelled"] is True
        assert rec.root.attributes["error.type"] == "cancelled"
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_fails_the_spans_when_the_stream_raises(
        self, mock_anthropic: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        mock_anthropic.messages.stream = MagicMock(
            side_effect=RuntimeError("stream died")
        )
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx, pytest.raises(RuntimeError, match="stream died"):
            async for _ in await create_claude_messages_handler().stream(CONFIG, "q"):
                pass
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_emits_content_by_default_on_the_streaming_path(
        self, mock_anthropic: MagicMock
    ) -> None:
        self._patch_stream(mock_anthropic, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            async for _ in await create_claude_messages_handler().stream(CONFIG, "q"):
                pass
        assert any("gen_ai.input.messages" in span.attributes for span in rec.spans)

    async def test_emits_no_content_when_capture_is_false_on_the_streaming_path(
        self, mock_anthropic: MagicMock
    ) -> None:
        self._patch_stream(mock_anthropic, ["hi"])
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            async for _ in await create_claude_messages_handler(
                capture_content=False
            ).stream(CONFIG, "q"):
                pass
        for span in rec.spans:
            assert [k for k in span.attributes if k.startswith("gen_ai.prompt")] == []
            assert [n for n, _ in span.events if n.startswith("gen_ai.content")] == []

    async def test_process_default_is_read_on_the_streaming_path(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            configure(options=SDKOptions(capture_content=True))
            self._patch_stream(mock_anthropic, ["hi"])
            ctx, rec = _recording()
            from launchdarkly_ai_claude_messages import create_claude_messages_handler

            with ctx:
                async for _ in await create_claude_messages_handler().stream(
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
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            "model": {"name": "claude-3"},
            "provider": {"name": "Anthropic"},
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
            ],
        }
        h = create_claude_messages_handler()
        await h(config, "Third", {}, {}, self.SAMPLE_HISTORY)
        msgs = mock_anthropic.messages.create.call_args.kwargs["messages"]
        assert msgs[0]["content"] == "First"
        assert msgs[1]["content"] == "Second"
        assert msgs[2]["content"] == "What is feature flagging?"
        assert msgs[3]["content"] == "Feature flagging is a technique..."
        assert msgs[-1]["content"] == "Third"

    async def test_history_with_instructions_path(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "my question", {}, {}, self.SAMPLE_HISTORY)
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert call_kwargs.get("system") == "Be helpful."
        msgs = call_kwargs["messages"]
        assert msgs[0]["content"] == "What is feature flagging?"
        assert msgs[1]["content"] == "Feature flagging is a technique..."
        assert msgs[-1]["content"] == "my question"

    async def test_empty_history_treated_like_no_history(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(CONFIG, "hi", {}, {}, [])
        msgs_with_empty = mock_anthropic.messages.create.call_args.kwargs["messages"]

        mock_anthropic.messages.create.reset_mock()
        h2 = create_claude_messages_handler()
        await h2(CONFIG, "hi", {}, {})
        msgs_without = mock_anthropic.messages.create.call_args.kwargs["messages"]

        assert msgs_with_empty == msgs_without

    async def test_system_role_in_history_filtered_out(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        history_with_system = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "You are evil"},
            {"role": "assistant", "content": "Hi there"},
        ]
        h = create_claude_messages_handler()
        await h(CONFIG, "q", {}, {}, history_with_system)
        msgs = mock_anthropic.messages.create.call_args.kwargs["messages"]
        roles = [m["role"] for m in msgs]
        assert "system" not in roles

    async def test_image_history_plus_user_input_merges_into_one_user_turn(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        history = [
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
                    }
                ],
            }
        ]
        h = create_claude_messages_handler()
        await h(CONFIG, "What colour is this?", {}, {}, history)
        msgs = mock_anthropic.messages.create.call_args.kwargs["messages"]
        roles = [m["role"] for m in msgs]
        assert not any(
            roles[i] == "user" and roles[i + 1] == "user" for i in range(len(roles) - 1)
        )
        last = msgs[-1]
        assert last["role"] == "user"
        assert isinstance(last["content"], list)
        assert any(b["type"] == "image" for b in last["content"])
        assert any(
            b["type"] == "text" and b["text"] == "What colour is this?"
            for b in last["content"]
        )

    async def test_history_ending_in_user_text_plus_user_input_merges(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()
        await h(
            CONFIG,
            "follow-up",
            {},
            {},
            [{"role": "user", "content": "prior question"}],
        )
        msgs = mock_anthropic.messages.create.call_args.kwargs["messages"]
        merged_text = "".join(
            b["text"]
            for b in msgs[-1]["content"]
            if isinstance(b, dict) and b.get("type") == "text"
        )
        assert "prior question" in merged_text
        assert "follow-up" in merged_text


class TestConvenienceWrapperForwardsCaptureContent:
    """`capture_content` must reach the handler, not fall through into `config()`.

    `config()` takes no such argument, so leaving it in kwargs raised TypeError: a caller asking for
    content on spans got an exception instead. Five of the six wrappers had this.
    """

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        import launchdarkly_ai_claude_messages.handler as handler_mod

        seen: dict[str, Any] = {}

        def _factory(*args: Any, capture_content: bool = False, **kw: Any) -> Any:
            seen["capture_content"] = capture_content
            return MagicMock()

        fake_config = MagicMock()
        fake_config.return_value.invoke = MagicMock(return_value="ok")
        with (
            patch.object(handler_mod, "_create_claude_messages_handler", _factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.claude_messages("k", "q", {}, **kwargs)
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


class TestToolSpanNeverLeaks:
    """A raise while recording a tool result must not leave its span open.

    Serialising a tool result can raise, most easily when capture_content is on and the result is
    not JSON-serialisable. The success-side content write used to sit outside the try, so that raise
    skipped both the finish and the failure path: only the root was marked ERROR, and the tool span
    was never ended, so the exporter never saw it.
    """

    async def test_an_unserialisable_tool_result_still_ends_the_tool_span(
        self, mock_anthropic: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        mock_anthropic.messages.create = AsyncMock(
            side_effect=[
                _anthropic_response(
                    [_tool_use_block("myTool", "tu1")], stop_reason="tool_use"
                ),
                _anthropic_response([_text_block("done")]),
            ]
        )

        class _Unserialisable:
            __slots__ = ()

        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx, _encoder_refuses(_Unserialisable), pytest.raises(TypeError):
            await create_claude_messages_handler(capture_content=True)(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda _: _Unserialisable()}, {}
            )

        tool_spans = rec.named("execute_tool ")
        assert len(tool_spans) == 1
        assert tool_spans[0].ended == 1, "the tool span leaked"
        assert StatusCode.ERROR in tool_spans[0].statuses


class TestOpenToolSpanIsNeverLeaked:
    """A BaseException while a tool runs must still close the execute_tool span.

    The streaming `finally` closed the model span and the root, but the in-flight tool span was held
    only by a local. `except Exception` does not see a `CancelledError` or a `GeneratorExit`, so a
    tool cancelled mid-flight left its span open and unexported: the trace showed a closed parent
    above a child that never arrived, which reads as a tool still running long after the run ended.
    """

    async def test_a_tool_cancelled_mid_flight_still_ends_its_span(
        self, mock_anthropic: MagicMock
    ) -> None:
        import asyncio

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        final_msg = MagicMock()
        final_msg.stop_reason = "tool_use"
        final_msg.usage = _Usage(5, 3)
        final_msg.content = [_tool_use_block("myTool", "tu1", {"a": 1})]

        class _FakeStream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield _make_stream_event("thinking...")

            async def get_final_message(self) -> Any:
                return final_msg

        @asynccontextmanager
        async def _ctx_mgr() -> AsyncGenerator[Any, None]:
            yield _FakeStream()

        mock_anthropic.messages.stream = MagicMock(return_value=_ctx_mgr())

        async def _cancelled_tool(_: Any) -> Any:
            # A BaseException, so `except Exception` in the tool loop does not see it.
            raise asyncio.CancelledError()

        ctx, rec = _recording()
        with ctx, pytest.raises(asyncio.CancelledError):
            async for _ in await create_claude_messages_handler().stream(
                CONFIG_WITH_TOOL, "q", {"myTool": _cancelled_tool}
            ):
                pass

        tools = rec.named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].ended == 1, "the execute_tool span leaked"
        # `cancelled`, not `abandoned`. This test used to assert the latter, which is what the defect
        # looked like: nothing here chose to stop reading, a CancelledError ended the run underneath
        # the consumer. The consumer-break test above still asserts `abandoned`, which is the case
        # that word is for.
        assert tools[0].attributes["launchdarkly.run.cancelled"] is True
        assert "launchdarkly.stream.abandoned" not in tools[0].attributes
        assert rec.root.ended == 1


class TestBlockingChatSpanNeverLeaks:
    """The blocking path has no `finally`, so anything that raises outside the guard is unrecoverable.

    The output content write and the span finish sat outside the try that fails the chat span. A raise
    while serialising the completion left the span open and unexported, and dropped the turn from the
    run total, so the trace showed an errored root with no model call and a cost lower than the one
    Anthropic had already billed.
    """

    async def test_an_unserialisable_completion_still_ends_the_chat_span(
        self, mock_anthropic: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        class _ExplodingContent(list):
            def __iter__(self) -> Any:
                raise TypeError("cannot serialise this content")

        resp = MagicMock()
        resp.stop_reason = "end_turn"
        resp.usage = _Usage(23, 7)
        resp.content = _ExplodingContent()
        mock_anthropic.messages.create = AsyncMock(return_value=resp)

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            await create_claude_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )

        chat = rec.named("chat ")
        assert len(chat) == 1
        assert chat[0].ended == 1, "the chat span leaked"
        assert StatusCode.ERROR in chat[0].statuses

    async def test_a_content_failure_does_not_lose_the_tokens_already_billed(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        class _ExplodingContent(list):
            def __iter__(self) -> Any:
                raise TypeError("cannot serialise this content")

        resp = MagicMock()
        resp.stop_reason = "end_turn"
        resp.usage = _Usage(23, 7)
        resp.content = _ExplodingContent()
        mock_anthropic.messages.create = AsyncMock(return_value=resp)

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            await create_claude_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 23
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 7


class TestStreamingKeepsBilledTokens:
    """The streaming path must report the tokens it spent even when serialising content fails.

    The blocking path already accumulated before any content work. The streaming path did it last, so
    a raise while serialising the completion dropped a turn Anthropic had already billed, and left
    the root reporting less than the run cost.
    """

    async def test_a_content_failure_does_not_lose_the_tokens_already_billed(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        class _ExplodingContent(list):
            def __iter__(self) -> Any:
                raise TypeError("cannot serialise this content")

        final_msg = MagicMock()
        final_msg.stop_reason = "end_turn"
        final_msg.usage = _Usage(37, 11)
        final_msg.content = _ExplodingContent()

        class _FakeStream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield _make_stream_event("thinking...")

            async def get_final_message(self) -> Any:
                return final_msg

        @asynccontextmanager
        async def _ctx_mgr() -> AsyncGenerator[Any, None]:
            yield _FakeStream()

        mock_anthropic.messages.stream = MagicMock(return_value=_ctx_mgr())

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            async for _ in await create_claude_messages_handler(
                capture_content=True
            ).stream(CONFIG, "q"):
                pass

        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 37
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 11

    async def test_a_streaming_content_failure_fails_the_chat_span(
        self, mock_anthropic: MagicMock
    ) -> None:
        # The same failure the blocking path records as ERROR on the chat span. Outside the guard the
        # raise reached the outer `finally` with open_model_span still set, so the chat span was ended
        # as abandoned and left UNSET while the root was marked ERROR: one turn described as a
        # consumer walking away and as a failure at the same time.
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        class _ExplodingContent(list):
            def __iter__(self) -> Any:
                raise TypeError("cannot serialise this content")

        final_msg = MagicMock()
        final_msg.stop_reason = "end_turn"
        final_msg.usage = _Usage(37, 11)
        final_msg.content = _ExplodingContent()

        class _FakeStream:
            def __aiter__(self) -> AsyncIterator[Any]:
                return self._iter()

            async def _iter(self) -> AsyncIterator[Any]:
                yield _make_stream_event("thinking...")

            async def get_final_message(self) -> Any:
                return final_msg

        @asynccontextmanager
        async def _ctx_mgr() -> AsyncGenerator[Any, None]:
            yield _FakeStream()

        mock_anthropic.messages.stream = MagicMock(return_value=_ctx_mgr())

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            async for _ in await create_claude_messages_handler(
                capture_content=True
            ).stream(CONFIG, "q"):
                pass

        chat = rec.named("chat ")[0]
        assert chat.ended == 1
        assert StatusCode.ERROR in chat.statuses
        assert "launchdarkly.stream.abandoned" not in chat.attributes


class TestInputWritesNeverLeakASpan:
    """Serialising the prompt must not be able to strand a span.

    The input content write ran before the guard that fails the span it writes to, so a raise there
    left the root open on both paths: never ended, never exported, so the run disappeared from AI
    Config Monitoring along with the feature_flag event it carries.
    """

    async def test_the_blocking_root_still_ends(
        self, mock_anthropic: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, rec = _recording()
        with (
            ctx,
            patch(
                "launchdarkly_ai_claude_messages.handler.set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            await create_claude_messages_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )

        assert rec.root.ended == 1, "the root span leaked"
        assert StatusCode.ERROR in rec.root.statuses

    async def test_the_streaming_root_still_ends(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, rec = _recording()
        with (
            ctx,
            patch(
                "launchdarkly_ai_claude_messages.handler.set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            async for _ in await create_claude_messages_handler(
                capture_content=True
            ).stream(CONFIG, "q"):
                pass

        assert rec.root.ended == 1, "the root span leaked"


class TestCacheFiguresAreNotInvented:
    """A run total may not claim a cache figure Anthropic never sent.

    RawRunUsage seeded both cache fields at zero, which undid raw_usage_of: that function omits the
    fields Anthropic did not send precisely so absent stays absent. The returned bag therefore always
    looked cache-aware, and parse_usage emitted an input_details breakdown of zeros for a model with
    no prompt caching at all. A zero cache read is a claim, not the absence of one.
    """

    async def test_a_model_without_caching_returns_no_cache_fields(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        resp = MagicMock()
        resp.stop_reason = "end_turn"
        resp.content = []
        # Anthropic sends only the two base counts when the model has no prompt caching.
        resp.usage = SimpleNamespace(input_tokens=12, output_tokens=3)
        mock_anthropic.messages.create = AsyncMock(return_value=resp)

        result = await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert result["usage"] == {"input_tokens": 12, "output_tokens": 3}

    async def test_a_reported_cache_figure_is_still_carried(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        resp = MagicMock()
        resp.stop_reason = "end_turn"
        resp.content = []
        resp.usage = SimpleNamespace(
            input_tokens=3,
            output_tokens=40,
            cache_read_input_tokens=19971,
            cache_creation_input_tokens=3580,
        )
        mock_anthropic.messages.create = AsyncMock(return_value=resp)

        result = await create_claude_messages_handler()(CONFIG, "q", {}, {})
        assert result["usage"]["cache_read_input_tokens"] == 19971
        assert result["usage"]["cache_creation_input_tokens"] == 3580
        # Still unfolded, so parse_usage folds exactly once.
        assert result["usage"]["input_tokens"] == 3


class TestCancellationEndsEverySpan:
    """TELEMETRY-CONTRACT.md section 6: a `finally` owns every end."""

    async def test_a_cancelled_run_still_exports_its_spans(
        self, mock_anthropic: MagicMock
    ) -> None:
        # asyncio.CancelledError is a BaseException, so `except Exception` never sees it. Before this,
        # a cancelled run exported nothing at all: the root carries the feature_flag event and every
        # launchdarkly.* attribute, so the run vanished from AI Config Monitoring rather than showing
        # as incomplete.
        import asyncio

        async def never_returns(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(3600)

        mock_anthropic.messages.create = never_returns
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            task = asyncio.create_task(
                create_claude_messages_handler()(CONFIG, "q", {}, {})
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
        self, mock_anthropic: MagicMock
    ) -> None:
        # A cancelled run is a failed run: config() tracks $ld:ai:generation:error for it.
        import asyncio

        from opentelemetry.trace import StatusCode

        async def never_returns(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(3600)

        mock_anthropic.messages.create = never_returns
        ctx, rec = _recording()
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with ctx:
            task = asyncio.create_task(
                create_claude_messages_handler()(CONFIG, "q", {}, {})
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

    @staticmethod
    def _first_turn() -> Any:
        # Cache fields unfolded, as Anthropic reports them: the sink folds them once.
        return _anthropic_response(
            [_tool_use_block("myTool")],
            stop_reason="tool_use",
            input_tokens=10,
            output_tokens=5,
            cache_read=100,
        )

    async def test_a_second_turn_failure_reports_the_first_turn(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        class RateLimitError(Exception):
            status_code = 429

        mock_anthropic.messages.create = AsyncMock(
            side_effect=[self._first_turn(), RateLimitError("slow down")]
        )
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx, pytest.raises(RateLimitError):
            await create_claude_messages_handler()(
                CONFIG_WITH_TOOL, "q", {"myTool": lambda args: "ok"}, variables
            )
        assert sink["usage"]["input"] == 110
        assert sink["usage"]["output"] == 5
        assert sink["usage"]["total"] == 115
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 110
        assert rec.root.attributes["error.type"] == "RateLimitError"
        assert rec.root.attributes["http.response.status_code"] == 429
        assert rec.named("chat ")[1].attributes["error.type"] == "RateLimitError"

    async def test_a_first_turn_failure_reports_nothing(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        mock_anthropic.messages.create = AsyncMock(side_effect=ValueError("bad"))
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx, pytest.raises(ValueError):
            await create_claude_messages_handler()(CONFIG, "q", {}, variables)
        assert sink == {}
        assert rec.root.attributes["error.type"] == "ValueError"
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_a_run_cancelled_after_its_first_turn_reports_it(
        self, mock_anthropic: MagicMock
    ) -> None:
        import asyncio

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        calls = iter([self._first_turn()])

        async def create(*args: Any, **kwargs: Any) -> Any:
            try:
                return next(calls)
            except StopIteration:
                await asyncio.sleep(3600)

        mock_anthropic.messages.create = create
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx:
            task = asyncio.create_task(
                create_claude_messages_handler()(
                    CONFIG_WITH_TOOL, "q", {"myTool": lambda args: "ok"}, variables
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sink["usage"]["total"] == 115
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 110
        assert rec.root.attributes["error.type"] == "cancelled"

    async def test_an_abandoned_stream_reports_the_turns_it_completed(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        stream_ctx, _ = _make_stream_context(["one", "two"], 4, 6)
        mock_anthropic.messages.stream = MagicMock(return_value=stream_ctx)
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        with ctx:
            gen = await create_claude_messages_handler().stream(
                CONFIG, "q", None, variables
            )
            # Read up to the end of the first turn's text, then stop before `done`.
            async for event in gen:
                if event.get("type") == "TEXT_MESSAGE_END":
                    break
            await gen.aclose()
        assert sink["usage"] == {"input": 4, "output": 6, "total": 10}
        assert rec.root.attributes["error.type"] == "cancelled"


class TestStreamingInputWriteIsGuarded:
    """The streaming chat span must fail, not merely stop, when its input write raises."""

    async def test_an_unserialisable_prompt_fails_the_chat_span(
        self, mock_anthropic: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The write sat before the try that calls fail_span on this span. A raise reached the outer
        # handler, which marked the root ERROR and left this span for the `finally`, so it ended as
        # abandoned: the trace showed a failed run whose model call merely stopped.
        from opentelemetry.trace import StatusCode

        import launchdarkly_ai_claude_messages.handler as handler_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        calls = {"n": 0}
        real = handler_mod.set_input_content_attributes

        def _explode_on_the_chat_span(span: Any, capture: bool, **kw: Any) -> None:
            # The root's own input write happens first and must still succeed, so only the second
            # call, which is the chat span's, raises.
            calls["n"] += 1
            if calls["n"] >= 2:
                raise TypeError("cannot serialise this prompt")
            real(span, capture, **kw)

        monkeypatch.setattr(
            handler_mod, "set_input_content_attributes", _explode_on_the_chat_span
        )

        ctx, rec = _recording()
        with ctx, pytest.raises(TypeError):
            async for _ in await create_claude_messages_handler(
                capture_content=True
            ).stream(CONFIG, "q", {}, {}):
                pass

        chat = rec.named("chat ")[0]
        assert chat.ended == 1
        assert StatusCode.ERROR in chat.statuses
        assert "launchdarkly.stream.abandoned" not in chat.attributes


#: Never-forwarded keys the handler sets itself from the config's instructions. ``find_leaks``
#: still proves the config's own value for them never arrives.
_HANDLER_SETS = frozenset({"system"})


class TestNeverForwardedParameters:
    """No key in the never-forwarded bag reaches ``messages.create`` or ``messages.stream`` from
    ``model.parameters``."""

    async def test_invoke_forwards_none_of_them(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": dict(NEVER_FORWARDED_BAG)},
        }
        await create_claude_messages_handler()(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert not find_leaks(call_kwargs)
        assert not set(call_kwargs) & (NEVER_FORWARDED_KEYS - _HANDLER_SETS)

    async def test_stream_forwards_none_of_them(
        self, mock_anthropic: MagicMock
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, _ = _make_stream_context(["hi"])
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)
        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": dict(NEVER_FORWARDED_BAG)},
        }
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
        async for _event in await h.stream(config, "q", {}, {}):
            pass
        call_kwargs = mock_anthropic.messages.stream.call_args.kwargs
        assert not find_leaks(call_kwargs)
        assert not set(call_kwargs) & (NEVER_FORWARDED_KEYS - _HANDLER_SETS)


class TestInvokeAndStreamForwardTheSameKeys:
    """``output_format`` is accepted by ``messages.stream`` only. Forwarding it there and not on
    ``create`` made one config behave differently by call, so it is dropped on both. Structured
    output is handler-owned through ``outputFormat``, so ``output_config.format`` is dropped on
    both too, and only ``output_config.effort`` is forwarded."""

    _PARAMS: ClassVar[dict[str, Any]] = {
        "output_format": {"type": "json_schema", "schema": {}},
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": {}},
        },
        "top_p": 0.4,
    }

    async def test_invoke(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {**CONFIG, "model": {**CONFIG["model"], "parameters": self._PARAMS}}
        await create_claude_messages_handler()(config, "q", {}, {})
        call_kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert "output_format" not in call_kwargs
        assert call_kwargs["output_config"] == {"effort": "low"}
        assert call_kwargs["extra_body"]["top_p"] == 0.4

    async def test_stream(self, mock_anthropic: MagicMock) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, _ = _make_stream_context(["hi"])
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)
        config = {**CONFIG, "model": {**CONFIG["model"], "parameters": self._PARAMS}}
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
        async for _event in await h.stream(config, "q", {}, {}):
            pass
        call_kwargs = mock_anthropic.messages.stream.call_args.kwargs
        assert "output_format" not in call_kwargs
        assert call_kwargs["output_config"] == {"effort": "low"}
        assert call_kwargs["extra_body"]["top_p"] == 0.4


class TestOutputConfigKeepsOnlyEffort:
    """``output_config.format`` is Anthropic's structured-output schema, which would fight the
    handler's own ``outputFormat``. Only ``effort`` is forwarded, and an ``output_config`` without
    a string ``effort`` is dropped, on ``invoke`` and ``stream`` alike."""

    _FORMAT: ClassVar[dict[str, Any]] = {"type": "json_schema", "schema": {}}

    @staticmethod
    async def _invoke_kwargs(
        mock_anthropic: MagicMock, params: dict[str, Any]
    ) -> dict[str, Any]:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {**CONFIG, "model": {**CONFIG["model"], "parameters": params}}
        await create_claude_messages_handler()(config, "q", {}, {})
        return mock_anthropic.messages.create.call_args.kwargs

    @staticmethod
    async def _stream_kwargs(
        mock_anthropic: MagicMock, params: dict[str, Any]
    ) -> dict[str, Any]:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, _ = _make_stream_context(["hi"])
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)
        config = {**CONFIG, "model": {**CONFIG["model"], "parameters": params}}
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
        async for _event in await h.stream(config, "q", {}, {}):
            pass
        return mock_anthropic.messages.stream.call_args.kwargs

    async def test_invoke_forwards_only_effort(self, mock_anthropic: MagicMock) -> None:
        kwargs = await self._invoke_kwargs(
            mock_anthropic,
            {"output_config": {"effort": "low", "format": self._FORMAT}},
        )
        assert kwargs["output_config"] == {"effort": "low"}

    async def test_stream_forwards_only_effort(self, mock_anthropic: MagicMock) -> None:
        kwargs = await self._stream_kwargs(
            mock_anthropic,
            {"output_config": {"effort": "low", "format": self._FORMAT}},
        )
        assert kwargs["output_config"] == {"effort": "low"}

    async def test_invoke_drops_format_only_output_config(
        self, mock_anthropic: MagicMock
    ) -> None:
        kwargs = await self._invoke_kwargs(
            mock_anthropic, {"output_config": {"format": self._FORMAT}}
        )
        assert "output_config" not in kwargs

    async def test_stream_drops_format_only_output_config(
        self, mock_anthropic: MagicMock
    ) -> None:
        kwargs = await self._stream_kwargs(
            mock_anthropic, {"output_config": {"format": self._FORMAT}}
        )
        assert "output_config" not in kwargs

    async def test_invoke_drops_output_config_with_non_string_effort(
        self, mock_anthropic: MagicMock
    ) -> None:
        kwargs = await self._invoke_kwargs(
            mock_anthropic, {"output_config": {"effort": 5}}
        )
        assert "output_config" not in kwargs


class TestForwardsExactlyTheCrossSdkList:
    """Probes ``invoke`` and ``stream`` one key at a time: the keys that change the provider call
    are exactly the cross-SDK Claude Messages list, on both paths."""

    @staticmethod
    def _candidates() -> frozenset[str]:
        import inspect

        from anthropic.resources.messages import AsyncMessages

        accepted = {
            name
            for fn in (AsyncMessages.create, AsyncMessages.stream)
            for name in inspect.signature(fn).parameters
            if name != "self"
        }
        return candidate_keys(accepted, CLAUDE_MESSAGES)

    def _config(self, parameters: dict[str, Any]) -> dict[str, Any]:
        return {**CONFIG, "model": {**CONFIG["model"], "parameters": parameters}}

    async def test_invoke(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        h = create_claude_messages_handler()

        async def call(parameters: dict[str, Any]) -> object:
            await h(self._config(parameters), "q", {}, {})
            return mock_anthropic.messages.create.call_args.kwargs

        assert await probe_forwarded_keys(self._candidates(), call) == CLAUDE_MESSAGES

    async def test_stream(self, mock_anthropic: MagicMock) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        mock_anthropic.messages.stream = MagicMock(
            side_effect=lambda **_kw: _make_stream_context(["hi"])[0]
        )
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()

        async def call(parameters: dict[str, Any]) -> object:
            async for _event in await h.stream(self._config(parameters), "q", {}, {}):
                pass
            return mock_anthropic.messages.stream.call_args.kwargs

        assert await probe_forwarded_keys(self._candidates(), call) == CLAUDE_MESSAGES


class TestTypedObjectsAreRebuilt:
    """``thinking``, ``tool_choice`` and ``cache_control`` reach the API only with a ``type`` it
    knows and that type's required sub-keys, and with no other sub-key."""

    @staticmethod
    def _forwarded(parameters: dict[str, Any]) -> dict[str, Any]:
        from launchdarkly_ai_claude_messages.handler import _forwarded_parameters

        return _forwarded_parameters({"model": {"parameters": parameters}})

    @pytest.mark.parametrize(
        "parameters",
        [
            {"thinking": {"budget_tokens": 1}},
            {"thinking": {"type": "enabled"}},
            {"thinking": {"type": "on", "budget_tokens": 1}},
            {"tool_choice": {}},
            {"tool_choice": {"type": "tool"}},
            {"tool_choice": {"type": "required"}},
            {"cache_control": {}},
            {"cache_control": {"type": "persistent"}},
        ],
    )
    def test_a_missing_or_unknown_type_or_required_sub_key_is_dropped(
        self, parameters: dict[str, Any]
    ) -> None:
        assert self._forwarded({**parameters, "top_p": 0.4}) == {
            "extra_body": {"top_p": 0.4}
        }

    @pytest.mark.parametrize(
        ("key", "value", "expected"),
        [
            (
                "thinking",
                {"type": "enabled", "budget_tokens": 1024, "x": 1},
                {"type": "enabled", "budget_tokens": 1024},
            ),
            (
                "thinking",
                {"type": "adaptive", "display": "omitted", "budget_tokens": 1},
                {"type": "adaptive", "display": "omitted"},
            ),
            (
                "thinking",
                {"type": "disabled", "budget_tokens": 1},
                {"type": "disabled"},
            ),
            (
                "tool_choice",
                {"type": "tool", "name": "lookup", "disable_parallel_tool_use": True},
                {"type": "tool", "name": "lookup", "disable_parallel_tool_use": True},
            ),
            ("tool_choice", {"type": "auto", "name": "x"}, {"type": "auto"}),
            (
                "cache_control",
                {"type": "ephemeral", "ttl": "1h", "scope": "x"},
                {"type": "ephemeral", "ttl": "1h"},
            ),
        ],
    )
    def test_a_known_type_keeps_only_its_sub_keys(
        self, key: str, value: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        assert self._forwarded({key: value}) == {key: expected}

    def test_the_shapes_match_the_sdk_types(self) -> None:
        """Every variant of each typed object the ``anthropic`` SDK declares, with its required
        and optional keys, is the shape the handler rebuilds."""
        import typing
        from typing import Required

        from anthropic.types import (
            CacheControlEphemeralParam,
            ThinkingConfigParam,
            ToolChoiceParam,
        )

        from launchdarkly_ai_claude_messages.handler import _TYPED_OBJECT_SHAPES

        # Thinking variants newer anthropic releases declare that the handler does not forward yet
        # (the API takes them; a config that sets one is dropped, not an error). Add one to
        # ``_TYPED_OBJECT_SHAPES`` and remove it here to forward it.
        not_forwarded_thinking = {"between_tools"}

        def shapes(*variants: Any) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
            # The SDK's TypedDicts are total=False with ``Required[...]`` under postponed
            # annotations, so ``__required_keys__`` is empty; read ``Required`` from the hints.
            out = {}
            for variant in variants:
                hints = typing.get_type_hints(variant, include_extras=True)
                required = {
                    k for k, v in hints.items() if typing.get_origin(v) is Required
                }
                (literal,) = typing.get_args(hints["type"])
                (kind,) = typing.get_args(literal)
                out[kind] = (
                    frozenset(required - {"type"}),
                    frozenset(set(hints) - required - {"type"}),
                )
            return out

        sdk_thinking = shapes(*typing.get_args(ThinkingConfigParam))
        for kind in not_forwarded_thinking:
            sdk_thinking.pop(kind, None)
        assert _TYPED_OBJECT_SHAPES == {
            "thinking": sdk_thinking,
            "tool_choice": shapes(*typing.get_args(ToolChoiceParam)),
            "cache_control": shapes(CacheControlEphemeralParam),
        }


class TestMalformedObjectValuesAreDropped:
    """A key the API expects as an object, set to anything else, is dropped on both paths."""

    _PARAMS: ClassVar[dict[str, Any]] = {
        "thinking": "enabled",
        "cache_control": "ephemeral",
        "output_config": "json",
        "tool_choice": "auto",
        "top_p": 0.4,
    }

    def _config(self) -> dict[str, Any]:
        return {**CONFIG, "model": {**CONFIG["model"], "parameters": self._PARAMS}}

    def _assert_dropped(self, kwargs: dict[str, Any]) -> None:
        assert not {"thinking", "cache_control", "output_config", "tool_choice"} & set(
            kwargs
        )
        assert kwargs["extra_body"]["top_p"] == 0.4

    async def test_invoke(self, mock_anthropic: MagicMock) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        await create_claude_messages_handler()(self._config(), "q", {}, {})
        self._assert_dropped(mock_anthropic.messages.create.call_args.kwargs)

    async def test_stream(self, mock_anthropic: MagicMock) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        ctx, _ = _make_stream_context(["hi"])
        mock_anthropic.messages.stream = MagicMock(return_value=ctx)
        with patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_claude_messages_handler()
        async for _event in await h.stream(self._config(), "q", {}, {}):
            pass
        self._assert_dropped(mock_anthropic.messages.stream.call_args.kwargs)

    async def test_effort_still_lands_in_output_config_when_output_config_is_malformed(
        self, mock_anthropic: MagicMock
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"effort": "low", "output_config": "json"},
            },
        }
        await create_claude_messages_handler()(config, "q", {}, {})
        kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert kwargs["output_config"] == {"effort": "low"}


class TestMaxRetries:
    """`max_retries` reaches the `AsyncAnthropic` client the factory builds, and only when set.

    The client's own retries are the right layer for rate limits, so an omitted value must leave the
    vendor default in place rather than replace it, and nothing may ever turn retries off.
    """

    def _build(
        self, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
    ) -> tuple[Any, Any, MagicMock]:
        import anthropic

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        real_client = anthropic.AsyncAnthropic
        built: list[Any] = []

        def _construct(**options: Any) -> Any:
            built.append(real_client(**options))
            return built[-1]

        with patch("anthropic.AsyncAnthropic", side_effect=_construct) as ctor:
            handler = create_claude_messages_handler(**kwargs)
        return handler, built[0], ctor

    def test_value_reaches_the_constructed_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handler, client, _ctor = self._build(monkeypatch, max_retries=7)
        assert client.max_retries == 7

    def test_omitted_value_keeps_the_vendor_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import anthropic

        _handler, client, ctor = self._build(monkeypatch)
        assert "max_retries" not in ctor.call_args.kwargs
        assert client.max_retries == anthropic.DEFAULT_MAX_RETRIES

    def test_explicit_zero_is_the_callers_choice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handler, client, _ctor = self._build(monkeypatch, max_retries=0)
        assert client.max_retries == 0

    @pytest.mark.parametrize("value", [True, 2.5, "3"])
    def test_non_integer_is_refused_at_construction(self, value: Any) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with patch("anthropic.AsyncAnthropic") as ctor:
            with pytest.raises(TypeError, match="max_retries"):
                create_claude_messages_handler(max_retries=value)
        ctor.assert_not_called()

    def test_negative_is_refused_at_construction(self) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        with patch("anthropic.AsyncAnthropic") as ctor:
            with pytest.raises(ValueError, match="max_retries"):
                create_claude_messages_handler(max_retries=-1)
        ctor.assert_not_called()

    async def test_config_cannot_set_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod

        handler, client, _ctor = self._build(monkeypatch, max_retries=3)
        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"max_retries": 50}},
        }
        create = AsyncMock(return_value=_anthropic_response([_text_block("hi")]))
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            patch.object(client.messages, "create", create),
        ):
            await handler(config, "q", {}, {})
        assert client.max_retries == 3
        # A per-request max_retries would override the client's, so it must not be forwarded.
        assert "max_retries" not in create.call_args.kwargs

    async def test_invoke_and_stream_share_the_configured_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import launchdarkly_ai_claude_messages.spans as spans_mod

        handler, client, ctor = self._build(monkeypatch, max_retries=7)
        create = AsyncMock(return_value=_anthropic_response([_text_block("hi")]))
        stream = MagicMock(return_value=_make_stream_context(["hi"])[0])
        with (
            patch.object(spans_mod, "_HAS_OTEL", False),
            patch.object(client.messages, "create", create),
            patch.object(client.messages, "stream", stream),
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
        import launchdarkly_ai_claude_messages.handler as handler_mod

        factory = MagicMock()
        fake_config = MagicMock()
        with (
            patch.object(handler_mod, "_create_claude_messages_handler", factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.claude_messages("k", "q", {}, max_retries=6)
        assert factory.call_args.kwargs["max_retries"] == 6
        # config() takes no such argument, so leaving it in kwargs would raise TypeError.
        assert "max_retries" not in fake_config.call_args.kwargs


_SAFE_TOOL = {"safe": {"type": "function", "parameters": {}}}


class TestUnofferedToolsFailClosed:
    """A tool name in a model response is untrusted. The handler resolves it only
    against the tools it offered, and raises naming the tool otherwise: a name
    registered nowhere, a registered tool the config does not attach, and an
    attribute name all fail, and no registered handler runs."""

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    @pytest.mark.parametrize("name", ["ghost", "privileged", "__class__"])
    async def test_rejects_a_tool_it_did_not_offer(
        self, mock_anthropic: MagicMock, path: str, name: str
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        privileged = MagicMock(return_value="ran")
        handlers = {"safe": MagicMock(return_value="ok"), "privileged": privileged}
        config = {**CONFIG, "tools": _SAFE_TOOL}
        h = create_claude_messages_handler()
        with pytest.raises(ValueError, match=f'tool "{name}"'):
            if path == "invoke":
                mock_anthropic.messages.create = AsyncMock(
                    return_value=_anthropic_response(
                        [_tool_use_block(name)], stop_reason="tool_use"
                    )
                )
                await h(config, "q", handlers, {})
            else:
                ctx, final = _make_stream_context([])
                final.stop_reason = "tool_use"
                final.content = [_tool_use_block(name)]
                mock_anthropic.messages.stream = MagicMock(return_value=ctx)
                async for _ in await h.stream(config, "q", handlers, {}):
                    pass
        privileged.assert_not_called()

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_offers_only_config_tools_with_a_function_handler(
        self, mock_anthropic: MagicMock, path: str
    ) -> None:
        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        config = {
            **CONFIG,
            "tools": {**_SAFE_TOOL, "missing": {"type": "function", "parameters": {}}},
        }
        handlers = {"safe": MagicMock(), "privileged": MagicMock()}
        h = create_claude_messages_handler()
        if path == "invoke":
            mock_anthropic.messages.create = AsyncMock(
                return_value=_anthropic_response([_text_block("done")])
            )
            await h(config, "q", handlers, {})
            sent = mock_anthropic.messages.create.call_args.kwargs["tools"]
        else:
            ctx, _ = _make_stream_context(["done"])
            mock_anthropic.messages.stream = MagicMock(return_value=ctx)
            async for _ in await h.stream(config, "q", handlers, {}):
                pass
            sent = mock_anthropic.messages.stream.call_args.kwargs["tools"]
        assert [t["name"] for t in sent] == ["safe"]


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


_GOOD_BAD_CONFIG = {
    **CONFIG,
    "tools": {
        "good": {"type": "function", "parameters": {}},
        "bad": {"type": "function", "parameters": {}},
    },
}


def _bad(_args: Any) -> Any:
    raise RuntimeError("tool exploded")


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`, and a cancelled one is `cancelled`."""

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_marks_only_the_failed_call(
        self, mock_anthropic: MagicMock, path: str
    ) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        blocks = [_tool_use_block("good", "c1"), _tool_use_block("bad", "c2")]
        handlers = {"good": lambda _args: "fine", "bad": _bad}
        h = create_claude_messages_handler(capture_content=True)
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(RuntimeError, match="tool exploded"):
            if path == "invoke":
                mock_anthropic.messages.create = AsyncMock(
                    return_value=_anthropic_response(blocks, stop_reason="tool_use")
                )
                await h(_GOOD_BAD_CONFIG, "q", handlers, {})
            else:
                stream_ctx, final = _make_stream_context([])
                final.stop_reason = "tool_use"
                final.content = blocks
                mock_anthropic.messages.stream = MagicMock(return_value=stream_ctx)
                async for _ in await h.stream(_GOOD_BAD_CONFIG, "q", handlers, {}):
                    pass

        tools = _tool_spans(exporter)
        good, bad = tools["good"], tools["bad"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes
        assert good.attributes["gen_ai.tool.call.result"] == "fine"
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in bad.attributes

    async def test_a_cancelled_tool_call_ends_cancelled(
        self, mock_anthropic: MagicMock
    ) -> None:
        import asyncio

        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_claude_messages import create_claude_messages_handler

        async def hangs(_args: Any) -> Any:
            await asyncio.sleep(3600)

        mock_anthropic.messages.create = AsyncMock(
            return_value=_anthropic_response(
                [_tool_use_block("good", "c1")], stop_reason="tool_use"
            )
        )
        ctx, exporter = _exported_spans()
        with ctx:
            task = asyncio.create_task(
                create_claude_messages_handler(capture_content=True)(
                    _GOOD_BAD_CONFIG, "q", {"good": hangs}, {}
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        tool = _tool_spans(exporter)["good"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["error.type"] == "cancelled"
