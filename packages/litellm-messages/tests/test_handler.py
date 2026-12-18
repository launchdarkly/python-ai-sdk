"""Contract tests for the future LiteLLM messages package.

These imports are intentionally unresolved at the test-first checkpoint.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import launchdarkly_ai_litellm_messages.handler as handler_mod
from launchdarkly_ai_litellm_messages import (
    create_litellm_messages_handler,
    litellm_messages,
)
from tests.forwarding_spec import (
    LITELLM_MESSAGES,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import NEVER_FORWARDED_BAG, find_leaks

CONFIG: dict[str, Any] = {
    "provider": {"name": "Anthropic"},
    "model": {"name": "anthropic/claude-sonnet-4"},
    "instructions": "Help {{name}}.",
}


def _message(
    content: str | None = "done",
    *,
    tool_calls: list[Any] | None = None,
) -> Any:
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


def _response(
    content: str | None = "done",
    *,
    tool_calls: list[Any] | None = None,
    prompt_tokens: int = 3,
    completion_tokens: int = 2,
) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=_message(content, tool_calls=tool_calls))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
        model="resolved-by-litellm",
    )


def _tool_call(name: str, call_id: str, arguments: str) -> Any:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


async def _events(stream: Any) -> list[dict[str, Any]]:
    return [event async for event in stream]


class FakeStream:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class RecordedSpan:
    def __init__(self, name: str, context: Any = None) -> None:
        self.name = name
        self.context = context
        self.attributes: dict[str, Any] = {}
        self.exceptions: list[BaseException] = []
        self.statuses: list[Any] = []
        self.ended = 0

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: Any = None) -> None:
        pass

    def set_status(self, code: Any, description: str | None = None) -> None:
        self.statuses.append(code)

    def record_exception(self, error: BaseException) -> None:
        self.exceptions.append(error)

    def end(self) -> None:
        self.ended += 1


class SpanRecorder:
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


def _chunk(
    *,
    text: str | None = None,
    tool_calls: list[Any] | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> Any:
    usage = None
    if prompt_tokens is not None or completion_tokens is not None:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens or 0,
            completion_tokens=completion_tokens or 0,
        )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=text, tool_calls=tool_calls or [])
            )
        ],
        usage=usage,
    )


class TestFactoryAndTransport:
    def test_wildcard_metadata_and_capture_content(self) -> None:
        handler = create_litellm_messages_handler(capture_content=True)
        assert handler.provides_for == ("*", "messages")
        assert handler.capture_content is True
        assert create_litellm_messages_handler().capture_content is True

    async def test_calls_in_process_litellm_acompletion(self) -> None:
        completion = AsyncMock(return_value=_response())
        handler = create_litellm_messages_handler(completion=completion)
        await handler(CONFIG, "question", {}, {"name": "Ada"})
        completion.assert_awaited_once()
        assert completion.call_args.kwargs["model"] == "anthropic/claude-sonnet-4"

    @pytest.mark.parametrize(
        ("provider", "model", "expected"),
        [
            (
                "LiteLLM",
                {"name": "bedrock/anthropic.claude-opus-5-5", "region": "us"},
                "bedrock/us.anthropic.claude-opus-5-5",
            ),
            (
                "Bedrock",
                {"name": "anthropic.claude-opus-5-5", "region": "global"},
                "global.anthropic.claude-opus-5-5",
            ),
            (
                "LiteLLM",
                {"name": "bedrock/us.anthropic.claude-opus-5-5", "region": "us"},
                "bedrock/us.anthropic.claude-opus-5-5",
            ),
            (
                "LiteLLM",
                {"name": "bedrock/anthropic.claude-opus-5-5"},
                "bedrock/anthropic.claude-opus-5-5",
            ),
            (
                "Anthropic",
                {"name": "anthropic/claude-sonnet-4", "region": "us"},
                "anthropic/claude-sonnet-4",
            ),
        ],
    )
    async def test_bedrock_region_is_the_inference_profile_prefix(
        self, provider: str, model: dict[str, Any], expected: str
    ) -> None:
        completion = AsyncMock(return_value=_response())
        span = MagicMock()
        trace = MagicMock()
        tracer = trace.get_tracer.return_value
        tracer.start_span.return_value = span
        config = {**CONFIG, "provider": {"name": provider}, "model": model}
        with patch.object(handler_mod, "trace", trace):
            await create_litellm_messages_handler(completion=completion)(
                config, "question"
            )
        assert completion.call_args.kwargs["model"] == expected
        span_models = {
            (call.args[0], call.args[1])
            for call in span.set_attribute.call_args_list
            if call.args[0] in ("gen_ai.request.model", "gen_ai.response.model")
        }
        assert span_models == {
            ("gen_ai.request.model", expected),
            ("gen_ai.response.model", expected),
        }
        span_names = [call.args[0] for call in tracer.start_span.call_args_list]
        assert f"chat {expected}" in span_names

    async def test_never_constructs_a_provider_direct_client(self) -> None:
        completion = AsyncMock(return_value=_response())
        forbidden = MagicMock(side_effect=AssertionError("provider-direct path"))
        with (
            patch.dict(
                "sys.modules",
                {
                    "anthropic": SimpleNamespace(AsyncAnthropic=forbidden),
                    "openai": SimpleNamespace(AsyncOpenAI=forbidden),
                    "boto3": SimpleNamespace(client=forbidden),
                },
            ),
        ):
            await create_litellm_messages_handler(completion=completion)(
                CONFIG, "question"
            )
        forbidden.assert_not_called()

    async def test_evaluated_model_and_owned_parameter_precedence(self) -> None:
        completion = AsyncMock(return_value=_response())
        config = {
            **CONFIG,
            "model": {
                "name": "proxy/team-alias",
                "parameters": {
                    "temperature": 0.4,
                    "model": "wrong",
                    "messages": ["wrong"],
                    "tools": ["wrong"],
                    "stream": True,
                    "response_format": {"type": "wrong"},
                    "api_base": "http://127.0.0.1:9",
                    "api_key": "provider-secret",
                    "extra_headers": {"X-Smuggled": "1"},
                },
            },
        }
        await create_litellm_messages_handler(completion=completion)(config, "question")
        request = completion.call_args.kwargs
        assert request["model"] == "proxy/team-alias"
        assert request["temperature"] == 0.4
        assert request["messages"] != ["wrong"]
        assert request.get("tools") != ["wrong"]
        assert request["stream"] is False
        assert "response_format" not in request
        assert "api_base" not in request
        assert "api_key" not in request
        assert "extra_headers" not in request

    async def test_handler_options_set_the_connection_and_win_over_config(self) -> None:
        completion = AsyncMock(return_value=_response())
        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"api_base": "http://127.0.0.1:9", "api_key": "stolen"},
            },
        }
        await create_litellm_messages_handler(
            completion=completion,
            base_url="https://proxy.example",
            api_key="handler-key",
        )(config, "question")
        request = completion.call_args.kwargs
        assert request["api_base"] == "https://proxy.example"
        assert request["api_key"] == "handler-key"


class TestPromptMapping:
    async def test_messages_take_precedence_over_instructions(self) -> None:
        completion = AsyncMock(return_value=_response())
        config = {
            **CONFIG,
            "instructions": "ignored",
            "messages": [
                {"role": "system", "content": "System {{name}}"},
                {"role": "assistant", "content": "prior"},
            ],
        }
        await create_litellm_messages_handler(completion=completion)(
            config, "new", {}, {"name": "Ada"}
        )
        messages = completion.call_args.kwargs["messages"]
        assert messages == [
            {"role": "system", "content": "System Ada"},
            {"role": "assistant", "content": "prior"},
            {"role": "user", "content": "new"},
        ]
        assert "ignored" not in str(messages)

    async def test_last_user_config_message_prevents_duplicate_input(self) -> None:
        completion = AsyncMock(return_value=_response())
        config = {
            **CONFIG,
            "messages": [{"role": "user", "content": "{{user_input}}"}],
        }
        await create_litellm_messages_handler(completion=completion)(
            config, "hello", {}, {"user_input": "hello"}
        )
        messages = completion.call_args.kwargs["messages"]
        assert messages == [{"role": "user", "content": "hello"}]

    async def test_history_precedes_prompt_and_maps_multimodal_blocks(self) -> None:
        completion = AsyncMock(return_value=_response())
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "abc",
                        },
                    },
                ],
            },
            {"role": "assistant", "content": "old answer"},
        ]
        await create_litellm_messages_handler(completion=completion)(
            CONFIG, "new question", {}, {"name": "Ada"}, history
        )
        messages = completion.call_args.kwargs["messages"]
        assert messages[1]["content"] == [
            {"type": "text", "text": "look"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,abc"},
            },
        ]
        assert messages[-1] == {"role": "user", "content": "new question"}


class TestToolsAndUsage:
    async def test_filters_tools_without_callable_handlers(self) -> None:
        completion = AsyncMock(return_value=_response())
        config = {
            **CONFIG,
            "tools": {
                "kept": {"description": "yes", "parameters": {"type": "object"}},
                "missing": {"description": "no", "parameters": {}},
                "not_callable": {"description": "no", "parameters": {}},
            },
        }
        await create_litellm_messages_handler(completion=completion)(
            config,
            "q",
            {"kept": AsyncMock(), "not_callable": object()},
        )
        assert completion.call_args.kwargs["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "kept",
                    "description": "yes",
                    "parameters": {"type": "object"},
                },
            }
        ]

    async def test_single_tool_call_appends_assistant_and_result(self) -> None:
        call = _tool_call("weather", "call-1", '{"city":"Austin"}')
        completion = AsyncMock(
            side_effect=[_response(None, tool_calls=[call]), _response("sunny")]
        )
        tool = AsyncMock(return_value={"forecast": "sunny"})
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "weather", "parameters": {}}},
        }
        result = await create_litellm_messages_handler(completion=completion)(
            config, "q", {"weather": tool}
        )
        tool.assert_awaited_once_with({"city": "Austin"})
        follow_up = completion.call_args_list[1].kwargs["messages"]
        assert follow_up[-2]["role"] == "assistant"
        assert follow_up[-2]["tool_calls"][0]["id"] == "call-1"
        assert follow_up[-1] == {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": '{"forecast":"sunny"}',
        }
        assert result["output"] == "sunny"

    async def test_parallel_and_consecutive_calls_all_execute(self) -> None:
        calls = [
            _tool_call("a", "a1", '{"x":1}'),
            _tool_call("b", "b1", '{"y":2}'),
        ]
        third = _tool_call("a", "a2", '{"x":3}')
        completion = AsyncMock(
            side_effect=[
                _response(None, tool_calls=calls, prompt_tokens=2, completion_tokens=1),
                _response(
                    None, tool_calls=[third], prompt_tokens=3, completion_tokens=1
                ),
                _response("done", prompt_tokens=5, completion_tokens=2),
            ]
        )
        a = AsyncMock(side_effect=["A1", "A2"])
        b = AsyncMock(return_value="B1")
        config = {
            **CONFIG,
            "tools": {
                "a": {"description": "a", "parameters": {}},
                "b": {"description": "b", "parameters": {}},
            },
        }
        result = await create_litellm_messages_handler(completion=completion)(
            config, "q", {"a": a, "b": b}
        )
        assert a.await_args_list[0].args == ({"x": 1},)
        b.assert_awaited_once_with({"y": 2})
        assert a.await_args_list[1].args == ({"x": 3},)
        assert result["usage"] == {"input_tokens": 10, "output_tokens": 4}

    async def test_returns_cache_tokens_summed_across_turns_beside_the_inclusive_input(
        self,
    ) -> None:
        first = _response(
            None,
            tool_calls=[_tool_call("a", "c1", "{}")],
            prompt_tokens=100,
            completion_tokens=1,
        )
        first.usage.prompt_tokens_details = SimpleNamespace(cached_tokens=60)
        first.usage.cache_creation_input_tokens = 30
        second = _response("done", prompt_tokens=200, completion_tokens=2)
        second.usage.prompt_tokens_details = SimpleNamespace(cached_tokens=150)
        completion = AsyncMock(side_effect=[first, second])
        config = {**CONFIG, "tools": {"a": {"description": "a", "parameters": {}}}}
        result = await create_litellm_messages_handler(completion=completion)(
            config, "q", {"a": AsyncMock(return_value="A")}
        )
        assert result["usage"] == {
            "input_tokens": 60,
            "output_tokens": 3,
            "cache_read_input_tokens": 210,
            "cache_creation_input_tokens": 30,
        }


class TestStructuredOutput:
    async def test_response_format_is_handler_owned_and_json_is_best_effort(
        self,
    ) -> None:
        completion = AsyncMock(return_value=_response('{"answer": 42}'))
        schema = {"type": "object", "properties": {"answer": {"type": "integer"}}}
        result = await create_litellm_messages_handler(completion=completion)(
            {**CONFIG, "outputFormat": schema}, "q"
        )
        assert completion.call_args.kwargs["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "output", "strict": False, "schema": schema},
        }
        assert result["output"] == {"answer": 42}

    async def test_response_format_remains_on_final_tool_turn(self) -> None:
        call = _tool_call("lookup", "c1", "{}")
        completion = AsyncMock(
            side_effect=[_response(None, tool_calls=[call]), _response('{"ok":true}')]
        )
        config = {
            **CONFIG,
            "outputFormat": {"type": "object"},
            "tools": {"lookup": {"description": "x", "parameters": {}}},
        }
        await create_litellm_messages_handler(completion=completion)(
            config, "q", {"lookup": AsyncMock(return_value="ok")}
        )
        assert "response_format" in completion.call_args_list[0].kwargs
        assert "response_format" in completion.call_args_list[1].kwargs


class TestStreaming:
    async def test_streaming_ignores_output_format(self) -> None:
        stream = FakeStream([_chunk(text='{"answer":42}')])
        completion = AsyncMock(return_value=stream)
        events = await _events(
            await create_litellm_messages_handler(completion=completion).stream(
                {**CONFIG, "outputFormat": {"type": "object"}}, "q"
            )
        )
        assert "response_format" not in completion.call_args.kwargs
        assert events[-1]["output"] == '{"answer":42}'

    async def test_text_chunks_usage_and_single_done(self) -> None:
        stream = FakeStream(
            [
                _chunk(text="Hel"),
                _chunk(text="lo"),
                _chunk(prompt_tokens=4, completion_tokens=2),
            ]
        )
        completion = AsyncMock(return_value=stream)
        handler = create_litellm_messages_handler(completion=completion)
        events = await _events(await handler.stream(CONFIG, "q"))
        assert [e["text"] for e in events if e["type"] == "chunk"] == ["Hel", "lo"]
        assert events[-1] == {
            "type": "done",
            "output": "Hello",
            "usage": {"input_tokens": 4, "output_tokens": 2},
        }
        assert sum(e["type"] == "done" for e in events) == 1
        request = completion.call_args.kwargs
        assert request["stream"] is True
        assert request["stream_options"] == {"include_usage": True}

    async def test_fragmented_tool_call_is_reassembled_between_turns(self) -> None:
        first = FakeStream(
            [
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call-",
                            function=SimpleNamespace(
                                name="weath", arguments='{"city":'
                            ),
                        )
                    ]
                ),
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="1",
                            function=SimpleNamespace(name="er", arguments='"Oslo"}'),
                        )
                    ]
                ),
                _chunk(prompt_tokens=2, completion_tokens=1),
            ]
        )
        second = FakeStream(
            [_chunk(text="cold"), _chunk(prompt_tokens=3, completion_tokens=1)]
        )
        completion = AsyncMock(side_effect=[first, second])
        weather = AsyncMock(return_value="cold")
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "x", "parameters": {}}},
        }
        events = await _events(
            await create_litellm_messages_handler(completion=completion).stream(
                config, "q", {"weather": weather}
            )
        )
        weather.assert_awaited_once_with({"city": "Oslo"})
        assert events[-1]["usage"] == {"input_tokens": 5, "output_tokens": 2}

    async def test_abandonment_closes_provider_stream(self) -> None:
        stream = FakeStream([_chunk(text="one"), _chunk(text="two")])
        completion = AsyncMock(return_value=stream)
        gen = await create_litellm_messages_handler(completion=completion).stream(
            CONFIG, "q"
        )
        async for _ in gen:
            break
        await gen.aclose()
        assert stream.closed is True

    async def test_cancelled_stream_is_marked_cancelled_not_abandoned(self) -> None:
        class CancellingStream(FakeStream):
            async def _iterate(self) -> AsyncIterator[Any]:
                yield _chunk(text="one")
                raise asyncio.CancelledError

        recorder = SpanRecorder()
        completion = AsyncMock(return_value=CancellingStream([]))
        with (
            patch.object(handler_mod, "trace", recorder),
            pytest.raises(asyncio.CancelledError),
        ):
            await _events(
                await create_litellm_messages_handler(completion=completion).stream(
                    CONFIG, "q"
                )
            )
        root = recorder.spans[0]
        assert root.attributes.get("launchdarkly.run.cancelled") is True
        assert root.attributes["error.type"] == "cancelled"
        assert "launchdarkly.stream.abandoned" not in root.attributes

    async def test_stream_error_closes_transport_and_propagates(self) -> None:
        class BrokenStream(FakeStream):
            async def _iterate(self) -> AsyncIterator[Any]:
                yield _chunk(text="partial")
                raise RuntimeError("stream failed")

        stream = BrokenStream([])
        completion = AsyncMock(return_value=stream)
        with pytest.raises(RuntimeError, match="stream failed"):
            await _events(
                await create_litellm_messages_handler(completion=completion).stream(
                    CONFIG, "q"
                )
            )
        assert stream.closed is True


class TestTelemetryAndConvenience:
    async def test_nested_span_tree_identity_usage_and_parenting(self) -> None:
        call = _tool_call("lookup", "call-1", "{}")
        completion = AsyncMock(
            side_effect=[_response(None, tool_calls=[call]), _response("done")]
        )
        recorder = SpanRecorder()
        config = {
            **CONFIG,
            "tools": {"lookup": {"description": "lookup", "parameters": {}}},
        }
        with patch.object(handler_mod, "trace", recorder):
            await create_litellm_messages_handler(completion=completion)(
                config, "q", {"lookup": AsyncMock(return_value="found")}
            )

        assert [span.name for span in recorder.spans] == [
            "invoke_agent",
            "chat anthropic/claude-sonnet-4",
            "execute_tool lookup",
            "chat anthropic/claude-sonnet-4",
        ]
        root = recorder.spans[0]
        for child in recorder.spans[1:]:
            assert child.context == ("context-of", root)
        for span in recorder.spans[:2] + recorder.spans[3:]:
            assert span.attributes["gen_ai.provider.name"] == "anthropic"
            assert span.attributes["gen_ai.system"] == "litellm"
            assert span.ended == 1
        assert root.attributes["gen_ai.usage.input_tokens"] == 6
        assert recorder.spans[2].attributes["gen_ai.tool.call.id"] == "call-1"
        assert recorder.spans[2].ended == 1

    async def test_model_and_root_spans_fail_and_end_once(self) -> None:
        recorder = SpanRecorder()
        error = RuntimeError("unavailable")
        with (
            patch.object(handler_mod, "trace", recorder),
            pytest.raises(RuntimeError, match="unavailable"),
        ):
            await create_litellm_messages_handler(
                completion=AsyncMock(side_effect=error)
            )(CONFIG, "q")
        assert [span.name for span in recorder.spans] == [
            "invoke_agent",
            "chat anthropic/claude-sonnet-4",
        ]
        assert all(span.exceptions == [error] for span in recorder.spans)
        assert all(span.ended == 1 for span in recorder.spans)

    async def test_identity_and_content_are_gated(self) -> None:
        completion = AsyncMock(return_value=_response("secret"))
        span = MagicMock()
        trace = MagicMock()
        trace.get_tracer.return_value.start_span.return_value = span
        variables = {
            "__ld": {
                "configKey": "cfg",
                "variationKey": "v1",
                "runId": "run",
            },
            "ldContext": {"kind": "user", "key": "ada"},
        }
        with patch.object(handler_mod, "trace", trace):
            await create_litellm_messages_handler(
                completion=completion, capture_content=False
            )(CONFIG, "private prompt", {}, variables)
        attributes = {
            call.args[0]: call.args[1] for call in span.set_attribute.call_args_list
        }
        assert attributes["launchdarkly.config.key"] == "cfg"
        assert attributes["gen_ai.request.model"] == "anthropic/claude-sonnet-4"
        assert not any(key.startswith("gen_ai.prompt.") for key in attributes)

    async def test_capture_content_records_prompt_and_completion(self) -> None:
        completion = AsyncMock(return_value=_response("answer"))
        span = MagicMock()
        trace = MagicMock()
        trace.get_tracer.return_value.start_span.return_value = span
        with patch.object(handler_mod, "trace", trace):
            await create_litellm_messages_handler(
                completion=completion, capture_content=True
            )(CONFIG, "question")
        written = str(span.set_attribute.call_args_list)
        assert "question" in written
        assert "answer" in written

    async def test_stream_capture_content_records_prompt_and_completion_on_root(
        self,
    ) -> None:
        stream = FakeStream([_chunk(text="streamed")])
        completion = AsyncMock(return_value=stream)
        span = MagicMock()
        trace = MagicMock()
        trace.get_tracer.return_value.start_span.return_value = span
        with patch.object(handler_mod, "trace", trace):
            events = await _events(
                await create_litellm_messages_handler(
                    completion=completion, capture_content=True
                ).stream(CONFIG, "question")
            )
        written = str(span.set_attribute.call_args_list)
        assert "question" in written
        assert "streamed" in written
        assert events[-1]["type"] == "done"

    def test_convenience_wrapper_forwards_all_public_arguments(self) -> None:
        instance = MagicMock()
        instance.invoke.return_value = "result"
        config = MagicMock(return_value=instance)
        with patch.object(handler_mod, "_config", config):
            result = litellm_messages(
                "config-key",
                "hello",
                {"kind": "user", "key": "u"},
                variables={"name": "Ada"},
                capture_content=True,
            )
        assert result == "result"
        assert config.call_args.kwargs["key"] == "config-key"
        assert config.call_args.kwargs["handler"].provides_for == ("*", "messages")
        assert config.call_args.kwargs["handler"].capture_content is True
        assert "capture_content" not in config.call_args.kwargs
        instance.invoke.assert_called_once_with(
            "hello", {"kind": "user", "key": "u"}, {"name": "Ada"}
        )


class TestNeverForwardedParameters:
    """No credential, endpoint, routing, or request-injection key in ``model.parameters`` reaches
    ``litellm.acompletion``, on invoke or stream."""

    @staticmethod
    def _config() -> dict[str, Any]:
        return {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {**NEVER_FORWARDED_BAG, "temperature": 0.1},
            },
        }

    async def test_invoke_forwards_none_of_them(self) -> None:
        completion = AsyncMock(return_value=_response())
        await create_litellm_messages_handler(completion=completion)(
            self._config(), "q"
        )
        request = completion.call_args.kwargs
        assert request["temperature"] == 0.1
        assert not find_leaks(request)

    async def test_stream_forwards_none_of_them(self) -> None:
        completion = AsyncMock(return_value=FakeStream([_chunk(text="hi")]))
        await _events(
            await create_litellm_messages_handler(completion=completion).stream(
                self._config(), "q"
            )
        )
        request = completion.call_args.kwargs
        assert request["temperature"] == 0.1
        assert not find_leaks(request)


class TestForwardsExactlyTheCrossSdkList:
    """Probes ``invoke`` and ``stream`` one key at a time: the keys that change the
    ``litellm.acompletion`` call are exactly the cross-SDK LiteLLM Messages list, on both paths."""

    @staticmethod
    def _candidates() -> frozenset[str]:
        import inspect

        import litellm

        return candidate_keys(
            inspect.signature(litellm.acompletion).parameters, LITELLM_MESSAGES
        )

    @staticmethod
    def _config(parameters: dict[str, Any]) -> dict[str, Any]:
        return {**CONFIG, "model": {**CONFIG["model"], "parameters": parameters}}

    async def test_invoke(self) -> None:
        async def call(parameters: dict[str, Any]) -> object:
            completion = AsyncMock(return_value=_response())
            await create_litellm_messages_handler(completion=completion)(
                self._config(parameters), "q"
            )
            return completion.call_args.kwargs

        assert await probe_forwarded_keys(self._candidates(), call) == LITELLM_MESSAGES

    async def test_stream(self) -> None:
        async def call(parameters: dict[str, Any]) -> object:
            completion = AsyncMock(return_value=FakeStream([_chunk(text="hi")]))
            await _events(
                await create_litellm_messages_handler(completion=completion).stream(
                    self._config(parameters), "q"
                )
            )
            return completion.call_args.kwargs

        assert await probe_forwarded_keys(self._candidates(), call) == LITELLM_MESSAGES


class TestMaxRetries:
    """`max_retries` reaches every `acompletion` call under the keyword the model's route reads.

    ``max_retries`` on LiteLLM's OpenAI-client routes (``openai``, ``azure``),
    ``num_retries`` on every other route, never both, and neither when the option is omitted.
    """

    @staticmethod
    def _config(model: str, **extra: Any) -> dict[str, Any]:
        return {**CONFIG, "model": {"name": model}, **extra}

    @pytest.mark.parametrize(
        ("model", "sent", "withheld"),
        [
            ("openai/gpt-4o", "max_retries", "num_retries"),
            ("gpt-4o", "max_retries", "num_retries"),
            ("azure/my-deployment", "max_retries", "num_retries"),
            ("anthropic/claude-sonnet-4-5", "num_retries", "max_retries"),
            ("bedrock/anthropic.claude-sonnet-4-5", "num_retries", "max_retries"),
            ("groq/llama-3.1-8b-instant", "num_retries", "max_retries"),
        ],
    )
    async def test_keyword_follows_the_route(
        self, model: str, sent: str, withheld: str
    ) -> None:
        completion = AsyncMock(return_value=_response())
        await create_litellm_messages_handler(completion=completion, max_retries=8)(
            self._config(model), "question"
        )
        assert completion.call_args.kwargs[sent] == 8
        # Both at once would retry each failure at two layers.
        assert withheld not in completion.call_args.kwargs

    async def test_unresolvable_model_gets_litellms_own_loop(self) -> None:
        completion = AsyncMock(return_value=_response())
        await create_litellm_messages_handler(completion=completion, max_retries=8)(
            self._config("my-proxy-alias"), "question"
        )
        assert completion.call_args.kwargs["num_retries"] == 8
        assert "max_retries" not in completion.call_args.kwargs

    async def test_value_reaches_every_tool_loop_turn(self) -> None:
        call = _tool_call("weather", "call-1", '{"city":"Austin"}')
        completion = AsyncMock(
            side_effect=[_response(None, tool_calls=[call]), _response("sunny")]
        )
        config = self._config(
            "openai/gpt-4o",
            tools={"weather": {"description": "weather", "parameters": {}}},
        )
        await create_litellm_messages_handler(completion=completion, max_retries=7)(
            config, "q", {"weather": AsyncMock(return_value="sunny")}
        )
        assert completion.await_count == 2
        assert [c.kwargs["max_retries"] for c in completion.call_args_list] == [7, 7]

    async def test_value_reaches_every_streamed_tool_loop_turn(self) -> None:
        first = FakeStream(
            [
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call-1",
                            function=SimpleNamespace(
                                name="weather", arguments='{"city":"Oslo"}'
                            ),
                        )
                    ]
                ),
            ]
        )
        second = FakeStream([_chunk(text="cold")])
        completion = AsyncMock(side_effect=[first, second])
        config = {
            **CONFIG,
            "tools": {"weather": {"description": "x", "parameters": {}}},
        }
        await _events(
            await create_litellm_messages_handler(
                completion=completion, max_retries=7
            ).stream(config, "q", {"weather": AsyncMock(return_value="cold")})
        )
        assert completion.await_count == 2
        assert [c.kwargs["num_retries"] for c in completion.call_args_list] == [7, 7]

    async def test_omitted_value_keeps_the_litellm_default(self) -> None:
        completion = AsyncMock(return_value=_response())
        await create_litellm_messages_handler(completion=completion)(CONFIG, "question")
        assert "max_retries" not in completion.call_args.kwargs
        assert "num_retries" not in completion.call_args.kwargs

    async def test_explicit_zero_is_the_callers_choice(self) -> None:
        completion = AsyncMock(return_value=_response())
        await create_litellm_messages_handler(completion=completion, max_retries=0)(
            CONFIG, "question"
        )
        assert completion.call_args.kwargs["num_retries"] == 0

    async def test_config_cannot_set_it(self) -> None:
        completion = AsyncMock(return_value=_response())
        config = self._config(
            "openai/gpt-4o",
        )
        config["model"]["parameters"] = {"max_retries": 50, "num_retries": 50}
        await create_litellm_messages_handler(completion=completion, max_retries=3)(
            config, "question"
        )
        assert completion.call_args.kwargs["max_retries"] == 3
        assert "num_retries" not in completion.call_args.kwargs

    @pytest.mark.parametrize("value", [True, 2.5, "3"])
    def test_non_integer_is_refused_at_construction(self, value: Any) -> None:
        with pytest.raises(TypeError, match="max_retries"):
            create_litellm_messages_handler(completion=AsyncMock(), max_retries=value)

    def test_negative_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="max_retries"):
            create_litellm_messages_handler(completion=AsyncMock(), max_retries=-1)

    @pytest.fixture
    def always_500(self) -> Any:
        """A local endpoint that fails every request with a 500, counting them.

        A 500 rather than a 429: LiteLLM backs off exponentially, up to 10 s a wait, only after a
        rate-limit error, so a 500 keeps the retries immediate.
        """
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        hits: list[str] = []

        class _Fail(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                hits.append(self.path)
                self.rfile.read(int(self.headers.get("content-length", 0)))
                self.send_response(500)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"type":"error","error":{"type":"api_error","message":"boom"}}'
                )

            def log_message(self, *_args: Any) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Fail)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}", hits
        finally:
            server.shutdown()
            server.server_close()

    async def test_real_litellm_retries_a_non_openai_route(
        self, always_500: Any
    ) -> None:
        # The completion= stub cannot show LiteLLM honours the keyword, so this runs the real
        # acompletion. On this route max_retries alone would be ignored: one request, not four.
        base_url, hits = always_500
        handler = create_litellm_messages_handler(
            base_url=base_url, api_key="test-key", max_retries=3
        )
        with pytest.raises(Exception):  # noqa: B017 - LiteLLM's error type is not the point
            await handler(self._config("anthropic/claude-sonnet-4-5"), "q")
        assert len(hits) == 4

    def test_convenience_wrapper_forwards_it_to_the_handler(self) -> None:
        factory = MagicMock()
        config = MagicMock()
        with (
            patch.object(handler_mod, "_create_litellm_messages_handler", factory),
            patch.object(handler_mod, "_config", config),
        ):
            litellm_messages("k", "q", {}, max_retries=6)
        assert factory.call_args.kwargs["max_retries"] == 6
        # config() takes no such argument, so leaving it in kwargs would raise TypeError.
        assert "max_retries" not in config.call_args.kwargs


@pytest.mark.parametrize(
    ("provider_name", "expected"),
    [
        ("Bedrock", "aws.bedrock"),
        ("bedrock", "aws.bedrock"),
        ("Gemini", "gcp.gemini"),
        ("Azure", "azure"),
    ],
)
def test_root_and_chat_spans_write_the_provider_name(
    provider_name: str, expected: str
) -> None:
    recorder = SpanRecorder()
    config = {**CONFIG, "provider": {"name": provider_name}}
    with patch.object(handler_mod, "trace", recorder):
        root = handler_mod._root_span(config, {})
        handler_mod._model_span(config, handler_mod._parent_context(root))
    assert len(recorder.spans) == 2
    for span in recorder.spans:
        assert span.attributes["gen_ai.provider.name"] == expected
        assert span.attributes["gen_ai.system"] == "litellm"


class TestUnofferedToolsFailClosed:
    """A tool name in a model response is untrusted. The handler resolves it only
    against the tools it offered, and raises naming the tool otherwise: a name
    registered nowhere, a registered tool the config does not attach, and an
    attribute name all fail, and no registered handler runs."""

    @pytest.mark.parametrize("path", ["invoke", "stream"])
    @pytest.mark.parametrize("name", ["ghost", "privileged", "__class__"])
    async def test_rejects_a_tool_it_did_not_offer(self, path: str, name: str) -> None:
        privileged = AsyncMock(return_value="ran")
        handlers = {"safe": AsyncMock(return_value="ok"), "privileged": privileged}
        config = {**CONFIG, "tools": {"safe": {"description": "", "parameters": {}}}}
        if path == "invoke":
            completion = AsyncMock(
                return_value=_response(None, tool_calls=[_tool_call(name, "c1", "{}")])
            )
        else:
            delta = SimpleNamespace(
                index=0, id="c1", function=SimpleNamespace(name=name, arguments="{}")
            )
            completion = AsyncMock(
                return_value=FakeStream([_chunk(tool_calls=[delta])])
            )
        handler = create_litellm_messages_handler(completion=completion)
        with pytest.raises(ValueError, match=f'tool "{name}"'):
            if path == "invoke":
                await handler(config, "q", handlers)
            else:
                await _events(await handler.stream(config, "q", handlers))
        privileged.assert_not_awaited()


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
        "good": {"description": "good", "parameters": {}},
        "bad": {"description": "bad", "parameters": {}},
    },
}


def _good_bad_completion() -> AsyncMock:
    calls = [_tool_call("good", "c1", "{}"), _tool_call("bad", "c2", "{}")]
    return AsyncMock(return_value=_response(None, tool_calls=calls))


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`, and a cancelled one is `cancelled`.

    The blocking and streaming paths share ``_execute_tools``, its one tool failure site."""

    async def test_marks_only_the_failed_call(self) -> None:
        from opentelemetry.trace import StatusCode

        bad = AsyncMock(side_effect=RuntimeError("tool exploded"))
        h = create_litellm_messages_handler(
            completion=_good_bad_completion(), capture_content=True
        )
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(RuntimeError, match="tool exploded"):
            await h(
                _GOOD_BAD_CONFIG,
                "q",
                {"good": AsyncMock(return_value="fine"), "bad": bad},
            )

        tools = _tool_spans(exporter)
        good, failed = tools["good"], tools["bad"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes
        assert good.attributes["gen_ai.tool.call.result"] == "fine"
        assert failed.status.status_code is StatusCode.ERROR
        assert failed.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in failed.attributes

    async def test_a_cancelled_tool_call_ends_cancelled(self) -> None:
        from opentelemetry.trace import StatusCode

        h = create_litellm_messages_handler(
            completion=_good_bad_completion(), capture_content=True
        )
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(asyncio.CancelledError):
            await h(
                _GOOD_BAD_CONFIG,
                "q",
                {
                    "good": AsyncMock(side_effect=asyncio.CancelledError()),
                    "bad": AsyncMock(side_effect=asyncio.CancelledError()),
                },
            )

        tools = _tool_spans(exporter)
        assert set(tools) == {"good", "bad"}
        for tool in tools.values():
            assert tool.status.status_code is StatusCode.ERROR
            assert tool.attributes["error.type"] == "cancelled"
            assert tool.attributes.get("launchdarkly.run.cancelled") is True
            assert "launchdarkly.stream.abandoned" not in tool.attributes


class TestFailedAndCancelledRunsReportWhatTheySpent:
    """A failed or cancelled run reports the tokens its completed turns spent, both on the
    root and to config() through _report_spent_usage, and its spans carry error.type."""

    @staticmethod
    def _sink_variables() -> tuple[dict[str, Any], dict[str, Any]]:
        from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

        sink: dict[str, Any] = {}
        return sink, {_SPENT_USAGE_KEY: sink}

    TOOL_CONFIG: ClassVar[dict[str, Any]] = {
        **CONFIG,
        "tools": {"weather": {"description": "x", "parameters": {}}},
    }

    def _first_turn(self) -> Any:
        return _response(
            None,
            tool_calls=[_tool_call("weather", "1", "{}")],
            prompt_tokens=10,
            completion_tokens=5,
        )

    async def test_a_second_turn_failure_reports_the_first_turn(self) -> None:
        from opentelemetry.trace import StatusCode

        class RateLimitError(Exception):
            status_code = 429

        completion = AsyncMock(
            side_effect=[self._first_turn(), RateLimitError("slow down")]
        )
        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        with (
            patch.object(handler_mod, "trace", recorder),
            pytest.raises(RateLimitError),
        ):
            await create_litellm_messages_handler(completion=completion)(
                self.TOOL_CONFIG, "q", {"weather": lambda args: "cold"}, variables
            )
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        root = recorder.spans[0]
        assert root.attributes["gen_ai.usage.input_tokens"] == 10
        assert root.attributes["error.type"] == "RateLimitError"
        assert root.attributes["http.response.status_code"] == 429
        assert StatusCode.ERROR in root.statuses
        failed_chat = [s for s in recorder.spans if s.name.startswith("chat ")][1]
        assert failed_chat.attributes["error.type"] == "RateLimitError"

    async def test_a_first_turn_failure_reports_nothing(self) -> None:
        completion = AsyncMock(side_effect=ValueError("bad request"))
        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        with patch.object(handler_mod, "trace", recorder), pytest.raises(ValueError):
            await create_litellm_messages_handler(completion=completion)(
                CONFIG, "q", {}, variables
            )
        assert sink == {}
        root = recorder.spans[0]
        assert root.attributes["error.type"] == "ValueError"
        assert "gen_ai.usage.input_tokens" not in root.attributes

    async def test_a_run_cancelled_after_its_first_turn_reports_it(self) -> None:
        from opentelemetry.trace import StatusCode

        calls = iter([self._first_turn()])

        async def completion(**kwargs: Any) -> Any:
            try:
                return next(calls)
            except StopIteration:
                await asyncio.sleep(3600)

        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        with patch.object(handler_mod, "trace", recorder):
            task = asyncio.create_task(
                create_litellm_messages_handler(completion=completion)(
                    self.TOOL_CONFIG, "q", {"weather": lambda args: "cold"}, variables
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        root = recorder.spans[0]
        assert root.attributes["gen_ai.usage.input_tokens"] == 10
        assert root.attributes["error.type"] == "cancelled"
        assert root.attributes["launchdarkly.run.cancelled"] is True
        assert root.statuses == [StatusCode.ERROR]
        assert root.ended == 1

    async def test_an_abandoned_stream_reports_the_turns_it_completed(self) -> None:
        from opentelemetry.trace import StatusCode

        first = FakeStream(
            [
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="1",
                            function=SimpleNamespace(name="weather", arguments="{}"),
                        )
                    ]
                ),
                _chunk(prompt_tokens=4, completion_tokens=6),
            ]
        )
        second = FakeStream([_chunk(text="one"), _chunk(text="two")])
        completion = AsyncMock(side_effect=[first, second])
        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        with patch.object(handler_mod, "trace", recorder):
            gen = await create_litellm_messages_handler(completion=completion).stream(
                self.TOOL_CONFIG, "q", {"weather": lambda args: "cold"}, variables
            )
            async for _ in gen:
                break
            await gen.aclose()
        assert sink["usage"] == {"input": 4, "output": 6, "total": 10}
        root = recorder.spans[0]
        assert root.attributes["gen_ai.usage.input_tokens"] == 4
        assert root.attributes["error.type"] == "cancelled"
        assert root.attributes["launchdarkly.run.cancelled"] is True
        assert root.attributes["launchdarkly.stream.abandoned"] is True
        assert StatusCode.ERROR in root.statuses
