"""Test-first contract for the wildcard native Vercel ``ai.Agent`` adapter."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

import launchdarkly_ai_vercel_agents.graph as graph_mod
import launchdarkly_ai_vercel_agents.handler as handler_mod
from launchdarkly_ai_vercel_agents import (
    create_vercel_agents_handler,
    vercel_graph,
)

CONFIG: dict[str, Any] = {
    "model": {
        "name": "anthropic/claude-sonnet-4",
        "parameters": {"temperature": 0.2},
    },
    "provider": {"name": "Anthropic"},
    "instructions": "Be concise.",
}


class TextDelta:
    def __init__(self, chunk: str) -> None:
        self.chunk = chunk


class AgentStream:
    """Mirrors ``ai.agents.AgentStream``.

    The real type exposes ``output`` and per-message usage, and has no ``text``
    or aggregate ``usage``; a double carrying those would hide a handler that
    reads them and silently returns an empty response.
    """

    def __init__(
        self,
        events: list[Any] | None = None,
        *,
        text: str = "answer",
        input_tokens: int = 8,
        output_tokens: int = 3,
        turns: int = 1,
    ) -> None:
        self.events = list(events or [TextDelta(text)])
        self.output = text
        self.messages = [
            SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=input_tokens, output_tokens=output_tokens
                )
            )
            for _ in range(turns)
        ]
        self.entered = 0
        self.exited = 0
        self.consumed = 0

    async def __aenter__(self) -> AgentStream:
        self.entered += 1
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.exited += 1

    def __aiter__(self) -> AgentStream:
        return self

    async def __anext__(self) -> Any:
        if not self.events:
            raise StopAsyncIteration
        self.consumed += 1
        return self.events.pop(0)


@pytest.fixture
def ai_runtime() -> MagicMock:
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
    agent = MagicMock()
    agent.run = MagicMock(return_value=AgentStream())
    runtime.Agent = MagicMock(return_value=agent)
    with patch.object(handler_mod, "ai", runtime):
        yield runtime


class TestNativeAgent:
    def test_advertises_wildcard_agent(self) -> None:
        assert create_vercel_agents_handler().provides_for == ("*", "agent")

    @pytest.mark.asyncio
    async def test_constructs_native_ai_agent_and_runs_it(
        self, ai_runtime: MagicMock
    ) -> None:
        await create_vercel_agents_handler()(CONFIG, "hello")
        ai_runtime.Agent.assert_called_once()
        agent = ai_runtime.Agent.return_value
        agent.run.assert_called_once()
        assert agent.run.call_args.kwargs["model"] is ai_runtime.get_model.return_value

    @pytest.mark.asyncio
    async def test_does_not_fall_back_to_messages_stream(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.stream = MagicMock()
        await create_vercel_agents_handler()(CONFIG, "hello")
        ai_runtime.Agent.assert_called_once()
        ai_runtime.stream.assert_not_called()

    @pytest.mark.asyncio
    async def test_preserves_gateway_model_id(self, ai_runtime: MagicMock) -> None:
        await create_vercel_agents_handler()(CONFIG, "hello")
        ai_runtime.get_model.assert_called_once_with("anthropic/claude-sonnet-4")

    @pytest.mark.asyncio
    async def test_builds_gateway_creator_model_id(self, ai_runtime: MagicMock) -> None:
        config = {
            **CONFIG,
            "model": {"name": "grok-4.5"},
            "provider": {"name": "xAI"},
        }
        await create_vercel_agents_handler()(config, "hello")
        ai_runtime.get_model.assert_called_once_with("spacexai/grok-4.5")

    @pytest.mark.asyncio
    async def test_converts_dotted_creator_prefix(self, ai_runtime: MagicMock) -> None:
        config = {
            **CONFIG,
            "model": {"name": "openai.gpt-5.6-sol"},
            "provider": {"name": "OpenAI"},
        }
        await create_vercel_agents_handler()(config, "hello")
        ai_runtime.get_model.assert_called_once_with("openai/gpt-5.6-sol")

    @pytest.mark.asyncio
    async def test_model_factory_receives_config_once(
        self, ai_runtime: MagicMock
    ) -> None:
        model = object()
        factory = AsyncMock(return_value=model)
        await create_vercel_agents_handler(model=factory)(CONFIG, "hello")
        factory.assert_awaited_once_with(CONFIG)
        assert ai_runtime.Agent.return_value.run.call_args.kwargs["model"] is model

    @pytest.mark.asyncio
    async def test_system_history_and_input_use_native_messages(
        self, ai_runtime: MagicMock
    ) -> None:
        history = [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "reply"},
        ]
        await create_vercel_agents_handler()(CONFIG, "latest", {}, {}, history)
        messages = ai_runtime.Agent.return_value.run.call_args.kwargs["messages"]
        assert [message["role"] for message in messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert messages[-1]["content"] == "latest"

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
                            "type": "url",
                            "url": "https://example.invalid/image.png",
                            "media_type": "image/png",
                        },
                    },
                ],
            }
        ]
        await create_vercel_agents_handler()(CONFIG, None, {}, {}, history)
        ai_runtime.file_part.assert_called_once()
        assert "example.invalid/image.png" in str(ai_runtime.file_part.call_args)

    @pytest.mark.asyncio
    async def test_only_callable_tools_reach_agent(self, ai_runtime: MagicMock) -> None:
        config = {
            **CONFIG,
            "tools": {
                "lookup": {
                    "description": "Look up a value",
                    "parameters": {"type": "object"},
                },
                "missing": {"description": "No implementation", "parameters": {}},
            },
        }
        lookup = AsyncMock(return_value="found")
        await create_vercel_agents_handler()(config, "hello", {"lookup": lookup})
        tools = ai_runtime.Agent.call_args.kwargs["tools"]
        assert [tool.name for tool in tools] == ["lookup"]
        tool_span = MagicMock()
        with patch.object(
            handler_mod, "start_tool_span", return_value=tool_span
        ) as start_tool_span:
            assert await tools[0].execute(key="x") == "found"
        start_tool_span.assert_called_once()
        assert start_tool_span.call_args.args[0] == "lookup"
        tool_span.end.assert_called_once()
        lookup.assert_awaited_once_with({"key": "x"})

    @pytest.mark.asyncio
    async def test_a_registered_tool_the_config_does_not_attach_is_not_given(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "tools": {"safe": {"description": "d", "parameters": {"type": "object"}}},
        }
        handlers = {"safe": AsyncMock(), "privileged": AsyncMock()}
        await create_vercel_agents_handler()(config, "hello", handlers)
        tools = ai_runtime.Agent.call_args.kwargs["tools"]
        assert [tool.name for tool in tools] == ["safe"]

    @pytest.mark.asyncio
    async def test_agent_receives_model_settings_as_request_params(
        self, ai_runtime: MagicMock
    ) -> None:
        await create_vercel_agents_handler()(CONFIG, "hello")
        run_kwargs = ai_runtime.Agent.return_value.run.call_args.kwargs
        assert run_kwargs["params"] is ai_runtime.InferenceRequestParams.return_value
        ai_runtime.TemperatureSamplerParams.assert_called_once_with(temperature=0.2)

    @pytest.mark.asyncio
    async def test_drops_headers_query_and_provider_options(
        self, ai_runtime: MagicMock
    ) -> None:
        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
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
        await create_vercel_agents_handler()(config, "hello")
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

    @pytest.mark.asyncio
    async def test_blocking_result_normalizes_text_and_usage(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.Agent.return_value.run.return_value = AgentStream(
            text="done", input_tokens=21, output_tokens=5
        )
        result = await create_vercel_agents_handler()(CONFIG, "hello")
        assert result == {
            "output": "done",
            "usage": {"input_tokens": 21, "output_tokens": 5},
        }

    @pytest.mark.asyncio
    async def test_sums_usage_across_every_turn_of_a_tool_loop(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.Agent.return_value.run.return_value = AgentStream(
            text="done", input_tokens=21, output_tokens=5, turns=3
        )
        result = await create_vercel_agents_handler()(CONFIG, "hello")
        assert result["usage"] == {"input_tokens": 63, "output_tokens": 15}

    @pytest.mark.asyncio
    async def test_sums_cache_tokens_across_turns_beside_the_inclusive_input(
        self, ai_runtime: MagicMock
    ) -> None:
        stream = AgentStream(text="done", input_tokens=500, output_tokens=5, turns=2)
        for message in stream.messages:
            message.usage.cache_read_tokens = 400
            message.usage.cache_write_tokens = 50
        ai_runtime.Agent.return_value.run.return_value = stream
        result = await create_vercel_agents_handler()(CONFIG, "hello")
        assert result["usage"] == {
            "input_tokens": 100,
            "output_tokens": 10,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 100,
        }

    @pytest.mark.asyncio
    async def test_opens_one_chat_span_per_model_turn(
        self, ai_runtime: MagicMock
    ) -> None:
        class Boundary:
            def __init__(
                self, kind: str, input_tokens: int = 0, output_tokens: int = 0
            ) -> None:
                self.kind = kind
                self.usage = SimpleNamespace(
                    input_tokens=input_tokens, output_tokens=output_tokens
                )

        ai_runtime.Agent.return_value.run.return_value = AgentStream(
            [
                Boundary("stream_start"),
                TextDelta("a"),
                Boundary("stream_end", 3, 1),
                Boundary("stream_start"),
                TextDelta("b"),
                Boundary("stream_end", 4, 2),
            ],
            text="ab",
            input_tokens=7,
            output_tokens=3,
        )
        first, second = MagicMock(), MagicMock()
        with patch.object(handler_mod, "start_model_span", side_effect=[first, second]):
            result = await create_vercel_agents_handler()(CONFIG, "hello")

        def usage(span: MagicMock) -> dict[str, int]:
            return {
                call.args[0]: call.args[1]
                for call in span.set_attribute.call_args_list
                if str(call.args[0]).startswith("gen_ai.usage.")
            }

        assert result["usage"] == {"input_tokens": 7, "output_tokens": 3}
        assert usage(first)["gen_ai.usage.input_tokens"] == 3
        assert usage(first)["gen_ai.usage.output_tokens"] == 1
        assert usage(second)["gen_ai.usage.input_tokens"] == 4
        assert usage(second)["gen_ai.usage.output_tokens"] == 2
        first.end.assert_called_once()
        second.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_structured_output_is_requested_and_serialized(
        self, ai_runtime: MagicMock
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }

        class Answer(BaseModel):
            answer: str

        stream = AgentStream(text="")
        stream.output = Answer(answer="yes")
        ai_runtime.Agent.return_value.run.return_value = stream

        result = await create_vercel_agents_handler()(
            {**CONFIG, "outputFormat": schema}, "question"
        )

        run_kwargs = ai_runtime.Agent.return_value.run.call_args.kwargs
        assert run_kwargs["output_type"] is not None
        assert result["output"] == '{"answer":"yes"}'

    @pytest.mark.asyncio
    async def test_stream_forwards_text_and_closes_context(
        self, ai_runtime: MagicMock
    ) -> None:
        provider_stream = AgentStream([TextDelta("a"), TextDelta("b")], text="ab")
        ai_runtime.Agent.return_value.run.return_value = provider_stream
        events = [
            event
            async for event in await create_vercel_agents_handler().stream(
                CONFIG, "hello"
            )
        ]
        assert [event.get("text") for event in events[:-1]] == ["a", "b"]
        assert events[-1]["type"] == "done"
        assert provider_stream.exited == 1

    @pytest.mark.asyncio
    async def test_early_stream_exit_closes_context(
        self, ai_runtime: MagicMock
    ) -> None:
        provider_stream = AgentStream([TextDelta("a"), TextDelta("b")])
        ai_runtime.Agent.return_value.run.return_value = provider_stream
        stream = await create_vercel_agents_handler().stream(CONFIG, "hello")
        async for _event in stream:
            break
        await stream.aclose()
        assert provider_stream.exited == 1
        assert provider_stream.consumed == 1

    @pytest.mark.asyncio
    async def test_blocking_cancellation_marks_run_cancelled(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.Agent.return_value.run.return_value = _CancelledContext()
        root, model = MagicMock(), MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            patch.object(handler_mod, "start_model_span", return_value=model),
            pytest.raises(asyncio.CancelledError),
        ):
            await create_vercel_agents_handler()(CONFIG, "hello")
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
        ai_runtime.Agent.return_value.run.return_value = _CancelledContext()
        root, model = MagicMock(), MagicMock()
        stream = await create_vercel_agents_handler().stream(CONFIG, "hello")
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


def _turn_end(input_tokens: int, output_tokens: int) -> Any:
    return SimpleNamespace(
        kind="stream_end",
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class _FailingStream(AgentStream):
    """Yields its events, then raises *error* where the next event would be."""

    def __init__(self, events: list[Any], error: BaseException) -> None:
        super().__init__(events)
        self._error = error

    async def __anext__(self) -> Any:
        if not self.events:
            raise self._error
        return await super().__anext__()


def _sink() -> tuple[dict[str, Any], dict[str, Any]]:
    from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

    sink: dict[str, Any] = {}
    return sink, {_SPENT_USAGE_KEY: sink}


class TestFailedAndCancelledRunsReportWhatTheySpent:
    """A failed, cancelled or abandoned run reports the tokens its finished turns spent,
    on the root and to config() through _report_spent_usage."""

    @pytest.mark.asyncio
    async def test_a_second_turn_failure_reports_the_first_turn(
        self, ai_runtime: MagicMock
    ) -> None:
        class RateLimitError(Exception):
            status_code = 429

        ai_runtime.Agent.return_value.run.return_value = _FailingStream(
            [_turn_end(10, 5)], RateLimitError("slow down")
        )
        sink, variables = _sink()
        root = MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            pytest.raises(RateLimitError),
        ):
            await create_vercel_agents_handler()(CONFIG, "hi", None, variables)
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        root.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 10)
        root.set_attribute.assert_any_call("error.type", "RateLimitError")
        root.set_attribute.assert_any_call("http.response.status_code", 429)

    @pytest.mark.asyncio
    async def test_a_first_turn_failure_reports_nothing(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.Agent.return_value.run.return_value = _FailingStream(
            [], ValueError("bad")
        )
        sink, variables = _sink()
        root = MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            pytest.raises(ValueError),
        ):
            await create_vercel_agents_handler()(CONFIG, "hi", None, variables)
        assert sink == {}
        root.set_attribute.assert_any_call("error.type", "ValueError")
        assert "gen_ai.usage.input_tokens" not in [
            c.args[0] for c in root.set_attribute.call_args_list
        ]

    @pytest.mark.asyncio
    async def test_a_run_cancelled_after_its_first_turn_reports_it(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.Agent.return_value.run.return_value = _FailingStream(
            [_turn_end(7, 2)], asyncio.CancelledError()
        )
        sink, variables = _sink()
        root = MagicMock()
        with (
            patch.object(handler_mod, "start_root_span", return_value=root),
            pytest.raises(asyncio.CancelledError),
        ):
            await create_vercel_agents_handler()(CONFIG, "hi", None, variables)
        assert sink["usage"] == {"input": 7, "output": 2, "total": 9}
        root.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 7)
        root.set_attribute.assert_any_call("error.type", "cancelled")
        root.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_an_abandoned_stream_reports_the_turns_it_completed(
        self, ai_runtime: MagicMock
    ) -> None:
        ai_runtime.Agent.return_value.run.return_value = AgentStream(
            [_turn_end(4, 6), TextDelta("a"), TextDelta("b")]
        )
        sink, variables = _sink()
        root = MagicMock()
        with patch.object(handler_mod, "start_root_span", return_value=root):
            stream = await create_vercel_agents_handler().stream(
                CONFIG, "hi", None, variables
            )
            async for _event in stream:
                break
            await stream.aclose()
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


class TestGraphWrapper:
    def test_prewires_exactly_one_wildcard_handler(self) -> None:
        graph_instance = object()
        with (
            patch.object(graph_mod, "_graph", return_value=graph_instance) as graph_fn,
            patch.object(
                graph_mod,
                "_create_vercel_agents_handler",
                wraps=handler_mod._create_vercel_agents_handler,
            ) as factory,
        ):
            assert vercel_graph("graph-key") is graph_instance
        factory.assert_called_once()
        handlers = graph_fn.call_args.kwargs["handlers"]
        assert len(handlers) == 1
        assert handlers[0].provides_for == ("*", "agent")

    def test_forwards_model_and_capture_content_to_factory(self) -> None:
        model = object()
        with (
            patch.object(graph_mod, "_graph", return_value=object()),
            patch.object(
                graph_mod,
                "_create_vercel_agents_handler",
                return_value=MagicMock(provides_for=("*", "agent")),
            ) as factory,
        ):
            vercel_graph(
                "graph-key",
                model=model,
                capture_content=True,
                context={"kind": "user", "key": "u"},
            )
        factory.assert_called_once_with(model=model, capture_content=True)

    def test_caller_cannot_override_handlers(self) -> None:
        with patch.object(graph_mod, "_graph", return_value=object()) as graph_fn:
            vercel_graph("graph-key", handlers=[MagicMock()])
        handlers = graph_fn.call_args.kwargs["handlers"]
        assert len(handlers) == 1
        assert handlers[0].provides_for == ("*", "agent")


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


class _ToolCallingStream(AgentStream):
    """Runs the named tools, in order, the way ``ai.Agent`` does mid-run."""

    def __init__(self, runtime: MagicMock, *names: str) -> None:
        super().__init__()
        self._runtime = runtime
        self._names = names

    async def __anext__(self) -> Any:
        tools = {t.name: t for t in self._runtime.Agent.call_args.kwargs["tools"]}
        for name in self._names:
            await tools[name].execute()
        self._names = ()
        return await super().__anext__()


def _tool_calling_runtime(ai_runtime: MagicMock, *names: str) -> None:
    # One object per tool; the fixture's shared MagicMock return would merge them.
    ai_runtime.AgentTool = lambda _model_tool, _execute: SimpleNamespace()
    ai_runtime.Agent.return_value.run = MagicMock(
        return_value=_ToolCallingStream(ai_runtime, *names)
    )


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`, and a cancelled one is `cancelled`."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["invoke", "stream"])
    async def test_marks_only_the_failed_call(
        self, ai_runtime: MagicMock, path: str
    ) -> None:
        from opentelemetry.trace import StatusCode

        _tool_calling_runtime(ai_runtime, "good", "bad")
        handlers = {
            "good": AsyncMock(return_value="fine"),
            "bad": AsyncMock(side_effect=RuntimeError("tool exploded")),
        }
        handler = create_vercel_agents_handler(capture_content=True)
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(RuntimeError, match="tool exploded"):
            if path == "invoke":
                await handler(_GOOD_BAD_CONFIG, "hello", handlers)
            else:
                async for _ in await handler.stream(
                    _GOOD_BAD_CONFIG, "hello", handlers
                ):
                    pass

        tools = _tool_spans(exporter)
        good, bad = tools["good"], tools["bad"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in bad.attributes

    @pytest.mark.asyncio
    async def test_a_cancelled_tool_call_ends_cancelled(
        self, ai_runtime: MagicMock
    ) -> None:
        from opentelemetry.trace import StatusCode

        _tool_calling_runtime(ai_runtime, "good")
        handler = create_vercel_agents_handler(capture_content=True)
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
