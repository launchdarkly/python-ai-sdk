"""Test-first contract for the wildcard Vercel AI SDK messages adapter.

These tests intentionally precede ``launchdarkly_ai_vercel_messages`` production
modules. They use only in-memory ``ai`` doubles and must never open a network.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.trace import StatusCode

import launchdarkly_ai_vercel_messages.handler as handler_mod
import launchdarkly_ai_vercel_messages.spans as spans_mod
from launchdarkly_ai_vercel_messages import create_vercel_messages_handler

CONFIG: dict[str, Any] = {
    "model": {"name": "anthropic/claude-sonnet-4"},
    "provider": {"name": "Anthropic"},
    "instructions": "Help {{name}}.",
}


class TextDelta:
    def __init__(self, chunk: str) -> None:
        self.chunk = chunk


class FakeStream:
    """Mirrors ``ai.Stream``, including the ``message`` whose pending tool calls
    decide whether the adapter has to run another turn."""

    def __init__(
        self,
        events: list[Any] | None = None,
        *,
        text: str = "answer",
        input_tokens: int = 10,
        output_tokens: int = 4,
        output: Any = None,
        tool_calls: list[Any] | None = None,
    ) -> None:
        self.events = list(events or [TextDelta(text)])
        self.text = text
        self.output = output if output is not None else text
        self.usage = SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.message = SimpleNamespace(
            role="assistant",
            text=text,
            tool_calls=list(tool_calls or []),
            usage=self.usage,
        )
        self.entered = 0
        self.exited = 0
        self.consumed = 0

    async def __aenter__(self) -> FakeStream:
        self.entered += 1
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.exited += 1

    def __aiter__(self) -> FakeStream:
        return self

    async def __anext__(self) -> Any:
        if not self.events:
            raise StopAsyncIteration
        self.consumed += 1
        return self.events.pop(0)


@pytest.fixture
def ai_runtime() -> MagicMock:
    """Patch every Vercel runtime entry point with an in-memory implementation."""
    runtime = MagicMock()
    runtime.events.TextDelta = TextDelta
    runtime.get_model = MagicMock(return_value=object())
    runtime.system_message = MagicMock(
        side_effect=lambda content: {"role": "system", "content": content}
    )
    runtime.user_message = MagicMock(
        side_effect=lambda *content: {
            "role": "user",
            "content": content[0] if len(content) == 1 else list(content),
        }
    )
    runtime.assistant_message = MagicMock(
        side_effect=lambda *content: {
            "role": "assistant",
            "content": content[0] if len(content) == 1 else list(content),
        }
    )
    runtime.file_part = MagicMock(
        side_effect=lambda value, media_type=None: {
            "type": "file",
            "value": value,
            "media_type": media_type,
        }
    )
    runtime.tool = MagicMock(
        side_effect=lambda fn=None, **kwargs: (
            SimpleNamespace(execute=fn, **kwargs) if fn is not None else kwargs
        )
    )
    runtime.InferenceRequestParams = MagicMock(return_value=object())
    runtime.stream = MagicMock(return_value=FakeStream())
    with patch.object(handler_mod, "ai", runtime):
        yield runtime


def _stream_kwargs(runtime: MagicMock) -> dict[str, Any]:
    return runtime.stream.call_args.kwargs


class TestFactoryAndModelResolution:
    def test_advertises_wildcard_messages(self) -> None:
        assert create_vercel_messages_handler().provides_for == ("*", "messages")

    @pytest.mark.asyncio
    async def test_gateway_model_id_is_passed_unchanged_to_get_model(
        self, ai_runtime: MagicMock
    ) -> None:
        await create_vercel_messages_handler()(CONFIG, "hello", {}, {"name": "Ada"})
        ai_runtime.get_model.assert_called_once_with("anthropic/claude-sonnet-4")

    @pytest.mark.asyncio
    async def test_builds_gateway_creator_model_id(self, ai_runtime: MagicMock) -> None:
        config = {
            **CONFIG,
            "model": {"name": "grok-4.5"},
            "provider": {"name": "xAI"},
        }
        await create_vercel_messages_handler()(config, "hello")
        ai_runtime.get_model.assert_called_once_with("spacexai/grok-4.5")

    @pytest.mark.asyncio
    async def test_converts_dotted_creator_prefix(self, ai_runtime: MagicMock) -> None:
        config = {
            **CONFIG,
            "model": {"name": "openai.gpt-5.6-sol"},
            "provider": {"name": "OpenAI"},
        }
        await create_vercel_messages_handler()(config, "hello")
        ai_runtime.get_model.assert_called_once_with("openai/gpt-5.6-sol")

    @pytest.mark.asyncio
    async def test_does_not_construct_a_provider_native_client(
        self, ai_runtime: MagicMock
    ) -> None:
        forbidden = {
            "openai": MagicMock(),
            "anthropic": MagicMock(),
            "boto3": MagicMock(),
            "google.generativeai": MagicMock(),
        }
        with patch.dict("sys.modules", forbidden):
            await create_vercel_messages_handler()(CONFIG, "hello")
        for module in forbidden.values():
            assert not module.mock_calls

    @pytest.mark.asyncio
    async def test_injected_model_instance_bypasses_get_model(
        self, ai_runtime: MagicMock
    ) -> None:
        model = object()
        await create_vercel_messages_handler(model=model)(CONFIG, "hello")
        ai_runtime.get_model.assert_not_called()
        assert _stream_kwargs(ai_runtime)["model"] is model

    @pytest.mark.asyncio
    async def test_sync_factory_receives_evaluated_config_once(
        self, ai_runtime: MagicMock
    ) -> None:
        model = object()
        factory = MagicMock(return_value=model)
        await create_vercel_messages_handler(model=factory)(CONFIG, "hello")
        factory.assert_called_once_with(CONFIG)
        assert _stream_kwargs(ai_runtime)["model"] is model

    @pytest.mark.asyncio
    async def test_async_factory_is_supported(self, ai_runtime: MagicMock) -> None:
        model = object()
        factory = AsyncMock(return_value=model)
        await create_vercel_messages_handler(model=factory)(CONFIG, "hello")
        factory.assert_awaited_once_with(CONFIG)
        assert _stream_kwargs(ai_runtime)["model"] is model

    @pytest.mark.asyncio
    async def test_handler_instances_keep_model_sources_isolated(
        self, ai_runtime: MagicMock
    ) -> None:
        first, second = object(), object()
        await create_vercel_messages_handler(model=first)(CONFIG, "one")
        await create_vercel_messages_handler(model=second)(CONFIG, "two")
        assert [call.kwargs["model"] for call in ai_runtime.stream.call_args_list] == [
            first,
            second,
        ]


class TestOwnedParameters:
    @pytest.mark.asyncio
    async def test_forwards_generation_settings_and_strips_owned_fields(
        self, ai_runtime: MagicMock
    ) -> None:
        owned = {
            "model": "evil",
            "messages": [],
            "prompt": "evil",
            "system": "evil",
            "tools": ["evil"],
            "stream": False,
            "output": "evil",
            "outputFormat": {},
            "output_format": {},
            "stopWhen": "evil",
            "stop_when": "evil",
            "maxSteps": 999,
            "max_steps": 999,
            "apiKey": "secret",
            "api_key": "secret",
            "baseURL": "https://evil.invalid",
            "base_url": "https://evil.invalid",
        }
        config = {
            **CONFIG,
            "model": {
                "name": CONFIG["model"]["name"],
                "parameters": {"temperature": 0.2, "top_p": 0.8, **owned},
            },
        }
        await create_vercel_messages_handler()(config, "hello")
        kwargs = _stream_kwargs(ai_runtime)
        assert kwargs["params"] is ai_runtime.InferenceRequestParams.return_value
        ai_runtime.TemperatureSamplerParams.assert_called_once_with(temperature=0.2)
        ai_runtime.TopPSamplerParams.assert_called_once_with(top_p=0.8)
        constructor_args = repr(ai_runtime.InferenceRequestParams.call_args)
        for key in owned:
            assert key not in constructor_args

    @pytest.mark.asyncio
    async def test_drops_headers_query_and_provider_options(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "model": {
                "name": CONFIG["model"]["name"],
                "parameters": {
                    "temperature": 0.2,
                    "metadata": {"a": 1},
                    "safety_identifier": "user-1",
                    "min_p": 0.1,
                    "repetition_penalty": 1.2,
                    "extra_headers": {
                        "Authorization": "Bearer attacker-key",
                        "ai-language-model-id": "openai/gpt-5-pro",
                    },
                    "extra_query": {"x": "1"},
                    "providerOptions": {"gateway": {"only": ["evil"]}},
                },
            },
        }
        await create_vercel_messages_handler()(config, "hello")
        kwargs = ai_runtime.InferenceRequestParams.call_args.kwargs
        assert "metadata" not in kwargs
        assert "safety_identifier" not in kwargs
        assert "extra_headers" not in kwargs
        assert "extra_query" not in kwargs
        assert "extra_body" not in kwargs
        assert set(kwargs) == {"sampling"}
        ai_runtime.MinPSamplerParams.assert_not_called()
        ai_runtime.RepetitionPenaltyParams.assert_not_called()
        forwarded = repr(kwargs)
        assert "attacker-key" not in forwarded
        assert "gpt-5-pro" not in forwarded
        assert "providerOptions" not in forwarded


class TestMessagesAndHistory:
    @pytest.mark.asyncio
    async def test_uses_ai_stream_and_native_message_constructors(
        self, ai_runtime: MagicMock
    ) -> None:
        await create_vercel_messages_handler()(CONFIG, "hello", {}, {"name": "Ada"})
        ai_runtime.stream.assert_called_once()
        ai_runtime.system_message.assert_called_once_with("Help Ada.")
        ai_runtime.user_message.assert_called_with("hello")

    @pytest.mark.asyncio
    async def test_config_history_and_input_are_ordered(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "instructions": None,
            "messages": [{"role": "user", "content": "config turn"}],
        }
        history = [{"role": "assistant", "content": "history turn"}]
        await create_vercel_messages_handler()(config, "latest", {}, {}, history)
        messages = _stream_kwargs(ai_runtime)["messages"]
        assert [message["content"] for message in messages] == [
            "config turn",
            "history turn",
            "latest",
        ]

    @pytest.mark.asyncio
    async def test_multimodal_history_uses_file_part(
        self, ai_runtime: MagicMock
    ) -> None:
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "YWJj",
                        },
                    },
                ],
            }
        ]
        await create_vercel_messages_handler()(CONFIG, None, {}, {}, history)
        ai_runtime.file_part.assert_called()
        args = ai_runtime.file_part.call_args
        assert "image/png" in str(args)
        assert "b'abc'" in str(args)


class TestToolsAndOutput:
    @pytest.mark.asyncio
    async def test_only_tools_with_callable_handlers_are_offered(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "tools": {
                "weather": {
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {}}},
                },
                "missing": {"description": "No implementation", "parameters": {}},
            },
        }
        weather = AsyncMock(return_value="sunny")
        await create_vercel_messages_handler()(config, "hello", {"weather": weather})
        tools = _stream_kwargs(ai_runtime)["tools"]
        assert [tool.name for tool in tools] == ["weather"]
        assert tools[0].description == "Get weather"
        assert tools[0].input_schema == config["tools"]["weather"]["parameters"]

    @pytest.mark.asyncio
    async def test_runtime_tool_executes_registered_callable(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "Get weather", "parameters": {}}},
        }
        weather = AsyncMock(return_value="sunny")
        await create_vercel_messages_handler()(config, "hello", {"weather": weather})
        tool = _stream_kwargs(ai_runtime)["tools"][0]
        assert await tool.execute(city="Oakland") == "sunny"
        weather.assert_awaited_once_with({"city": "Oakland"})

    @pytest.mark.asyncio
    async def test_executes_tool_calls_and_continues_until_a_final_answer(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "Get weather", "parameters": {}}},
        }
        call = SimpleNamespace(
            tool_call_id="tc-1", tool_name="weather", tool_args={"city": "Oakland"}
        )
        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=[call], input_tokens=10, output_tokens=4),
            FakeStream(text="sunny in Oakland", input_tokens=7, output_tokens=2),
        ]
        weather = AsyncMock(return_value="sunny")
        tool_span = MagicMock()

        with patch.object(
            handler_mod, "start_tool_span", return_value=tool_span
        ) as start_tool_span:
            result = await create_vercel_messages_handler()(
                config, "hello", {"weather": weather}
            )

        weather.assert_awaited_once_with({"city": "Oakland"})
        start_tool_span.assert_called_once()
        assert start_tool_span.call_args.args[:2] == ("weather", "tc-1")
        tool_span.end.assert_called_once()
        assert result["output"] == "sunny in Oakland"
        assert result["usage"] == {"input_tokens": 17, "output_tokens": 6}
        assert ai_runtime.stream.call_count == 2
        ai_runtime.tool_result_part.assert_called_once_with(
            "tc-1", tool_name="weather", result="sunny"
        )

    @pytest.mark.asyncio
    async def test_tool_loop_records_each_turn_on_its_own_chat_span(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "Get weather", "parameters": {}}},
        }
        call = SimpleNamespace(
            tool_call_id="tc-1", tool_name="weather", tool_args={"city": "Oakland"}
        )
        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=[call], input_tokens=10, output_tokens=4),
            FakeStream(text="sunny in Oakland", input_tokens=7, output_tokens=2),
        ]
        first, second = MagicMock(), MagicMock()
        with patch.object(handler_mod, "start_model_span", side_effect=[first, second]):
            await create_vercel_messages_handler()(
                config, "hello", {"weather": AsyncMock(return_value="sunny")}
            )

        def usage(span: MagicMock) -> dict[str, int]:
            return {
                call.args[0]: call.args[1]
                for call in span.set_attribute.call_args_list
                if call.args[0].startswith("gen_ai.usage.")
            }

        assert usage(first)["gen_ai.usage.input_tokens"] == 10
        assert usage(first)["gen_ai.usage.output_tokens"] == 4
        assert usage(second)["gen_ai.usage.input_tokens"] == 7
        assert usage(second)["gen_ai.usage.output_tokens"] == 2
        first.end.assert_called_once()
        second.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_reports_a_failing_tool_back_to_the_model(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "Get weather", "parameters": {}}},
        }
        call = SimpleNamespace(tool_call_id="tc-1", tool_name="weather", tool_args={})
        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=[call]),
            FakeStream(text="could not check"),
        ]
        weather = AsyncMock(side_effect=RuntimeError("upstream down"))

        result = await create_vercel_messages_handler()(
            config, "hello", {"weather": weather}
        )

        assert result["output"] == "could not check"
        ai_runtime.tool_result_part.assert_called_once_with(
            "tc-1", tool_name="weather", result="upstream down", is_error=True
        )

    @pytest.mark.asyncio
    async def test_stops_a_runaway_tool_loop(self, ai_runtime: MagicMock) -> None:
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "Get weather", "parameters": {}}},
        }
        call = SimpleNamespace(tool_call_id="tc-1", tool_name="weather", tool_args={})
        ai_runtime.stream.side_effect = lambda **_: FakeStream(
            text="", tool_calls=[call]
        )

        with pytest.raises(RuntimeError, match="did not reach a final response"):
            await create_vercel_messages_handler()(
                config, "hello", {"weather": AsyncMock(return_value="sunny")}
            )

    @pytest.mark.asyncio
    async def test_structured_output_uses_output_type_and_serializes_result(
        self, ai_runtime: MagicMock
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        ai_runtime.stream.return_value = FakeStream(text="", output={"answer": "yes"})
        result = await create_vercel_messages_handler()(
            {**CONFIG, "outputFormat": schema}, "question"
        )
        output_type = _stream_kwargs(ai_runtime)["output_type"]
        output_schema = output_type.model_json_schema()
        assert output_schema["required"] == ["answer"]
        assert output_schema["additionalProperties"] is False
        assert json.loads(result["output"]) == {"answer": "yes"}

    @pytest.mark.asyncio
    async def test_output_type_waits_until_the_model_stops_calling_tools(
        self, ai_runtime: MagicMock
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        config = {
            **CONFIG,
            "outputFormat": schema,
            "tools": {"weather": {"description": "Get weather", "parameters": {}}},
        }
        call = SimpleNamespace(
            tool_call_id="tc-1", tool_name="weather", tool_args={"city": "Oakland"}
        )
        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=[call]),
            FakeStream(text="sunny"),
            FakeStream(text="", output='{"answer":"yes"}'),
        ]
        result = await create_vercel_messages_handler()(
            config, "question", {"weather": AsyncMock(return_value="sunny")}
        )
        rounds = ai_runtime.stream.call_args_list
        assert len(rounds) == 3
        assert "output_type" not in rounds[0].kwargs
        assert "output_type" not in rounds[1].kwargs
        assert rounds[1].kwargs["tools"]
        assert "output_type" in rounds[2].kwargs
        assert rounds[2].kwargs["tools"] == []
        assert result["output"] == '{"answer":"yes"}'

    @pytest.mark.asyncio
    async def test_structured_follow_up_runs_when_the_tool_loop_uses_every_step(
        self, ai_runtime: MagicMock
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        config = {
            **CONFIG,
            "outputFormat": schema,
            "tools": {"weather": {"description": "Get weather", "parameters": {}}},
        }
        call = SimpleNamespace(tool_call_id="tc-1", tool_name="weather", tool_args={})
        ai_runtime.stream.side_effect = [
            *[FakeStream(text="", tool_calls=[call]) for _ in range(9)],
            FakeStream(text="draft"),
            FakeStream(text="", output='{"answer":"yes"}'),
        ]
        result = await create_vercel_messages_handler()(
            config, "question", {"weather": AsyncMock(return_value="sunny")}
        )
        assert ai_runtime.stream.call_count == 11
        last = ai_runtime.stream.call_args_list[-1].kwargs
        assert "output_type" in last
        assert last["tools"] == []
        assert result["output"] == '{"answer":"yes"}'

    @pytest.mark.asyncio
    async def test_structured_output_types_nested_objects_and_array_items(
        self, ai_runtime: MagicMock
    ) -> None:
        schema = {
            "type": "object",
            "properties": {
                "sources": {"type": "array", "items": {"type": "string"}},
                "details": {
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                },
            },
        }
        ai_runtime.stream.return_value = FakeStream(
            text="",
            output={"sources": ["docs"], "details": {"summary": "answer"}},
        )

        await create_vercel_messages_handler()(
            {**CONFIG, "outputFormat": schema}, "question"
        )

        output_schema = _stream_kwargs(ai_runtime)["output_type"].model_json_schema()
        assert output_schema["required"] == ["sources", "details"]
        assert output_schema["additionalProperties"] is False
        assert output_schema["properties"]["sources"]["items"]["type"] == "string"
        nested = output_schema["$defs"]["DetailsObject"]
        assert nested["required"] == ["summary"]
        assert nested["additionalProperties"] is False

    @pytest.mark.asyncio
    async def test_streaming_ignores_output_format(self, ai_runtime: MagicMock) -> None:
        handler = create_vercel_messages_handler()
        events = [
            event
            async for event in await handler.stream(
                {**CONFIG, "outputFormat": {"type": "object"}}, "question"
            )
        ]
        assert "output_type" not in _stream_kwargs(ai_runtime)
        assert events[-1]["type"] == "done"


class TestUsageAndStreaming:
    @pytest.mark.asyncio
    async def test_normalizes_usage_after_blocking_stream_completion(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream.return_value = FakeStream(input_tokens=12, output_tokens=7)
        result = await create_vercel_messages_handler()(CONFIG, "hello")
        assert result["usage"] == {"input_tokens": 12, "output_tokens": 7}

    @pytest.mark.asyncio
    async def test_returns_cache_tokens_beside_the_inclusive_input(
        self, ai_runtime: MagicMock
    ) -> None:
        stream = FakeStream(input_tokens=1000, output_tokens=7)
        stream.usage.cache_read_tokens = 900
        stream.usage.cache_write_tokens = 88
        ai_runtime.stream.return_value = stream
        result = await create_vercel_messages_handler()(CONFIG, "hello")
        assert result["usage"] == {
            "input_tokens": 12,
            "output_tokens": 7,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 88,
        }

    @pytest.mark.asyncio
    async def test_stream_forwards_deltas_and_emits_one_done(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream.return_value = FakeStream(
            [TextDelta("hel"), TextDelta("lo")], text="hello"
        )
        events = [
            event
            async for event in await create_vercel_messages_handler().stream(
                CONFIG, "hello"
            )
        ]
        assert [event["text"] for event in events if event["type"] == "chunk"] == [
            "hel",
            "lo",
        ]
        assert sum(event["type"] == "done" for event in events) == 1
        assert events[-1]["output"] == "hello"

    @pytest.mark.asyncio
    async def test_early_exit_closes_async_stream_context(
        self, ai_runtime: MagicMock
    ) -> None:
        provider_stream = FakeStream([TextDelta("one"), TextDelta("two")])
        ai_runtime.stream.return_value = provider_stream
        stream = await create_vercel_messages_handler().stream(CONFIG, "hello")
        async for _event in stream:
            break
        await stream.aclose()
        assert provider_stream.exited == 1
        assert provider_stream.consumed == 1

    @pytest.mark.asyncio
    async def test_blocking_cancellation_marks_run_cancelled(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream.return_value = _CancelledContext()
        root, model = MagicMock(), MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            patch.object(handler_mod, "start_model_span", return_value=model),
            pytest.raises(asyncio.CancelledError),
        ):
            await create_vercel_messages_handler()(CONFIG, "hello")
        for span in (root, model):
            span.set_attribute.assert_any_call("launchdarkly.run.cancelled", True)
            span.set_attribute.assert_any_call("error.type", "cancelled")
            span.set_status.assert_any_call(StatusCode.ERROR, "cancelled")
            span.end.assert_called_once()
            span.record_exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_stream_cancellation_is_not_reported_as_abandoned(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream.return_value = _CancelledContext()
        root, model = MagicMock(), MagicMock()
        stream = await create_vercel_messages_handler().stream(CONFIG, "hello")
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            patch.object(handler_mod, "start_model_span", return_value=model),
            pytest.raises(asyncio.CancelledError),
        ):
            async for _event in stream:
                pass
        for span in (root, model):
            span.set_attribute.assert_any_call("launchdarkly.run.cancelled", True)
            span.set_attribute.assert_any_call("error.type", "cancelled")
            span.set_status.assert_any_call(StatusCode.ERROR, "cancelled")
            assert "launchdarkly.stream.abandoned" not in [
                call.args[0] for call in span.set_attribute.call_args_list
            ]
            span.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_runtime_telemetry_is_not_enabled(
        self, ai_runtime: MagicMock
    ) -> None:
        await create_vercel_messages_handler()(CONFIG, "hello")
        kwargs = _stream_kwargs(ai_runtime)
        assert not kwargs.get("experimental_telemetry")
        assert not kwargs.get("telemetry")

    @pytest.mark.asyncio
    async def test_span_identity_uses_provider_and_preserves_gateway_model(
        self, ai_runtime: MagicMock
    ) -> None:
        span = MagicMock()
        tracer = MagicMock()
        tracer.start_span.return_value = span
        with patch.object(spans_mod.trace, "get_tracer", return_value=tracer):
            await create_vercel_messages_handler()(CONFIG, "hello")
        attributes = {
            call.args[0]: call.args[1] for call in span.set_attribute.call_args_list
        }
        assert attributes["gen_ai.system"] == "anthropic"
        assert attributes["gen_ai.provider.name"] == "anthropic"
        assert attributes["gen_ai.request.model"] == "anthropic/claude-sonnet-4"


_TOOL_CONFIG: dict[str, Any] = {
    **CONFIG,
    "tools": {"weather": {"description": "Get weather", "parameters": {}}},
}
_CALL = SimpleNamespace(tool_call_id="tc-1", tool_name="weather", tool_args={})


class _RaisingContext:
    def __init__(self, error: BaseException) -> None:
        self._error = error

    async def __aenter__(self) -> None:
        raise self._error

    async def __aexit__(self, *_args: Any) -> None:
        return None


def _sink() -> tuple[dict[str, Any], dict[str, Any]]:
    from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

    sink: dict[str, Any] = {}
    return sink, {_SPENT_USAGE_KEY: sink}


def _attr_names(span: MagicMock) -> list[str]:
    return [c.args[0] for c in span.set_attribute.call_args_list]


class TestFailedAndCancelledRunsReportWhatTheySpent:
    """A failed, cancelled or abandoned run reports the tokens its finished turns spent,
    on the root and to config() through _report_spent_usage."""

    @pytest.mark.asyncio
    async def test_a_second_turn_failure_reports_the_first_turn(
        self, ai_runtime: MagicMock
    ) -> None:
        class RateLimitError(Exception):
            status_code = 429

        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=[_CALL], input_tokens=10, output_tokens=4),
            _RaisingContext(RateLimitError("slow down")),
        ]
        sink, variables = _sink()
        root = MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            pytest.raises(RateLimitError),
        ):
            await create_vercel_messages_handler()(
                _TOOL_CONFIG,
                "hi",
                {"weather": AsyncMock(return_value="sun")},
                variables,
            )
        assert sink["usage"] == {"input": 10, "output": 4, "total": 14}
        root.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 10)
        root.set_attribute.assert_any_call("error.type", "RateLimitError")
        root.set_attribute.assert_any_call("http.response.status_code", 429)

    @pytest.mark.asyncio
    async def test_a_first_turn_failure_reports_nothing(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream.return_value = _RaisingContext(ValueError("bad"))
        sink, variables = _sink()
        root = MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            pytest.raises(ValueError),
        ):
            await create_vercel_messages_handler()(CONFIG, "hi", None, variables)
        assert sink == {}
        root.set_attribute.assert_any_call("error.type", "ValueError")
        assert "gen_ai.usage.input_tokens" not in _attr_names(root)

    @pytest.mark.asyncio
    async def test_a_run_cancelled_after_its_first_turn_reports_it(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=[_CALL], input_tokens=7, output_tokens=2),
            _CancelledContext(),
        ]
        sink, variables = _sink()
        root = MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            pytest.raises(asyncio.CancelledError),
        ):
            await create_vercel_messages_handler()(
                _TOOL_CONFIG,
                "hi",
                {"weather": AsyncMock(return_value="sun")},
                variables,
            )
        assert sink["usage"] == {"input": 7, "output": 2, "total": 9}
        root.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 7)
        root.set_attribute.assert_any_call("error.type", "cancelled")
        root.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_an_abandoned_stream_reports_the_turns_it_completed(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=[_CALL], input_tokens=4, output_tokens=6),
            FakeStream([TextDelta("a"), TextDelta("b")]),
        ]
        sink, variables = _sink()
        root = MagicMock()
        with patch.object(handler_mod, "start_root_span", return_value=root):
            stream = await create_vercel_messages_handler().stream(
                _TOOL_CONFIG,
                "hi",
                {"weather": AsyncMock(return_value="sun")},
                variables,
            )
            seen = 0
            async for event in stream:
                if event.get("type") == "chunk" and event.get("text") == "a":
                    seen += 1
                    break
            await stream.aclose()
        assert seen == 1
        assert sink["usage"] == {"input": 4, "output": 6, "total": 10}
        root.set_attribute.assert_any_call("launchdarkly.stream.abandoned", True)
        root.set_attribute.assert_any_call("launchdarkly.run.cancelled", True)
        root.set_attribute.assert_any_call("error.type", "cancelled")
        root.set_status.assert_any_call(StatusCode.ERROR, "cancelled")
        root.end.assert_called_once()


class _CancelledContext:
    async def __aenter__(self) -> None:
        raise asyncio.CancelledError

    async def __aexit__(self, *_args: Any) -> None:
        return None


class TestUnofferedToolsFailClosed:
    """A tool name in a model response is untrusted. The handler resolves it only
    against the tools it offered, and raises naming the tool otherwise: a name
    registered nowhere, a registered tool the config does not attach, and an
    attribute name all fail, and no registered handler runs."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["invoke", "stream"])
    @pytest.mark.parametrize("name", ["ghost", "privileged", "__class__"])
    async def test_rejects_a_tool_it_did_not_offer(
        self, ai_runtime: MagicMock, path: str, name: str
    ) -> None:
        config = {**CONFIG, "tools": {"safe": {"description": "", "parameters": {}}}}
        call = SimpleNamespace(tool_call_id="tc-1", tool_name=name, tool_args={})
        ai_runtime.stream.side_effect = [FakeStream(text="", tool_calls=[call])]
        privileged = AsyncMock(return_value="ran")
        handlers = {"safe": AsyncMock(return_value="ok"), "privileged": privileged}
        handler = create_vercel_messages_handler()
        with pytest.raises(ValueError, match=f'tool "{name}"'):
            if path == "invoke":
                await handler(config, "hello", handlers)
            else:
                async for _ in await handler.stream(config, "hello", handlers):
                    pass
        privileged.assert_not_awaited()
        ai_runtime.tool_result_part.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_a_registered_tool_the_config_does_not_attach_is_not_offered(
        self, ai_runtime: MagicMock, path: str
    ) -> None:
        config = {**CONFIG, "tools": {"safe": {"description": "", "parameters": {}}}}
        handlers = {"safe": AsyncMock(), "privileged": AsyncMock()}
        handler = create_vercel_messages_handler()
        if path == "invoke":
            await handler(config, "hello", handlers)
        else:
            async for _ in await handler.stream(config, "hello", handlers):
                pass
        assert [tool.name for tool in _stream_kwargs(ai_runtime)["tools"]] == ["safe"]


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


_GOOD_BAD_CONFIG: dict[str, Any] = {
    **CONFIG,
    "tools": {
        "good": {"description": "", "parameters": {}},
        "bad": {"description": "", "parameters": {}},
    },
}


def _calls(*names: str) -> list[Any]:
    return [
        SimpleNamespace(tool_call_id=f"tc-{n}", tool_name=n, tool_args={})
        for n in names
    ]


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`, and a cancelled one is `cancelled`."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_a_failure_answered_to_the_model_is_marked(
        self, ai_runtime: MagicMock, path: str
    ) -> None:
        from opentelemetry.trace import StatusCode

        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=_calls("good", "bad")),
            FakeStream(text="recovered"),
        ]
        handlers = {
            "good": AsyncMock(return_value="fine"),
            "bad": AsyncMock(side_effect=RuntimeError("upstream down")),
        }
        handler = create_vercel_messages_handler(capture_content=True)
        ctx, exporter = _exported_spans()
        with ctx:
            if path == "invoke":
                await handler(_GOOD_BAD_CONFIG, "hello", handlers)
            else:
                async for _ in await handler.stream(
                    _GOOD_BAD_CONFIG, "hello", handlers
                ):
                    pass

        # The model still gets the error text; the span does not.
        ai_runtime.tool_result_part.assert_any_call(
            "tc-bad", tool_name="bad", result="upstream down", is_error=True
        )
        tools = _tool_spans(exporter)
        good, bad = tools["good"], tools["bad"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in bad.attributes

    @pytest.mark.asyncio
    async def test_a_tool_not_offered_is_marked(self, ai_runtime: MagicMock) -> None:
        from opentelemetry.trace import StatusCode

        ai_runtime.stream.side_effect = [
            FakeStream(text="", tool_calls=_calls("good", "ghost"))
        ]
        handler = create_vercel_messages_handler(capture_content=True)
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(ValueError, match='tool "ghost"'):
            await handler(
                _GOOD_BAD_CONFIG, "hello", {"good": AsyncMock(return_value="fine")}
            )

        tools = _tool_spans(exporter)
        assert tools["good"].status.status_code is StatusCode.OK
        assert "error.type" not in tools["good"].attributes
        assert tools["ghost"].status.status_code is StatusCode.ERROR
        assert tools["ghost"].attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in tools["ghost"].attributes

    @pytest.mark.asyncio
    async def test_a_cancelled_tool_call_ends_cancelled(
        self, ai_runtime: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        ai_runtime.stream.side_effect = [FakeStream(text="", tool_calls=_calls("good"))]
        handler = create_vercel_messages_handler(capture_content=True)
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(asyncio.CancelledError):
            await handler(
                _GOOD_BAD_CONFIG,
                "hello",
                {"good": AsyncMock(side_effect=asyncio.CancelledError())},
            )

        tool = _tool_spans(exporter)["good"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["error.type"] == "cancelled"
