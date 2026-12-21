"""Contract tests for the Bedrock Strands agents handler."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from launchdarkly_ai_bedrock_agents import create_bedrock_agents_handler
from launchdarkly_ai_bedrock_agents import handler as handler_module

BASE_CONFIG: dict[str, Any] = {
    "model": {
        "name": "anthropic.claude-sonnet-4-5",
        "region": "us",
        "parameters": {"max_tokens": 512, "temperature": 0.1},
        "custom": {"mustNeverLeak": "sentinel"},
    },
    "provider": {"name": "Bedrock"},
    "instructions": "Help {{name}}.",
}


def agent_result(text: str = "done") -> SimpleNamespace:
    return SimpleNamespace(
        message={"role": "assistant", "content": [{"text": text}]},
        metrics=SimpleNamespace(
            accumulated_usage={
                "inputTokens": 11,
                "outputTokens": 4,
                "totalTokens": 15,
            }
        ),
    )


class TestFactory:
    def test_routes_as_bedrock_agent(self) -> None:
        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent"),
        ):
            handler = create_bedrock_agents_handler()

        assert handler.provides_for == ("Bedrock", "agent")


class TestStrandsConstruction:
    async def test_constructs_bedrock_model_and_agent(self) -> None:
        model = MagicMock()
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel", return_value=model) as model_cls,
            patch("strands.Agent", return_value=agent) as agent_cls,
        ):
            result = await create_bedrock_agents_handler()(
                BASE_CONFIG, "hello", {}, {"name": "Ada"}
            )

        model_options = model_cls.call_args.kwargs
        assert model_options["model_id"] == "us.anthropic.claude-sonnet-4-5"
        assert model_options["max_tokens"] == 512
        assert model_options["temperature"] == 0.1
        assert "mustNeverLeak" not in repr(model_options)
        agent_cls.assert_called_once()
        assert agent_cls.call_args.kwargs["model"] is model
        assert agent_cls.call_args.kwargs["system_prompt"] == "Help Ada."
        agent.invoke_async.assert_awaited_once_with("hello")
        assert result["output"] == "done"

    async def test_does_not_double_prepend_matching_region_prefix(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        config = {
            **BASE_CONFIG,
            "model": {
                **BASE_CONFIG["model"],
                "region": "us",
                "name": "us.anthropic.claude-sonnet-4-5",
            },
        }

        with (
            patch("strands.models.BedrockModel") as model_cls,
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(config, "hello")

        model_id = model_cls.call_args.kwargs["model_id"]
        assert model_id == "us.anthropic.claude-sonnet-4-5"
        assert model_id != "us.us.anthropic.claude-sonnet-4-5"

    async def test_never_forwarded_parameters_are_dropped(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        config = {
            **BASE_CONFIG,
            "model": {
                **BASE_CONFIG["model"],
                "parameters": {"api_key": "leaked", "max_tokens": 5},
            },
        }

        with (
            patch("strands.models.BedrockModel") as model_cls,
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(config, "hello")

        options = model_cls.call_args.kwargs
        assert "leaked" not in repr(options)
        assert options["max_tokens"] == 5

    async def test_model_options_callback_exposes_strands_options(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        callback = MagicMock(
            return_value={
                "guardrail_id": "guardrail",
                "guardrail_version": "1",
                "additional_request_fields": {"thinking": {"type": "enabled"}},
            }
        )

        with (
            patch("strands.models.BedrockModel") as model_cls,
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler(model_options=callback)(
                BASE_CONFIG, "hello"
            )

        callback.assert_called_once_with(BASE_CONFIG)
        options = model_cls.call_args.kwargs
        assert options["model_id"] == "us.anthropic.claude-sonnet-4-5"
        assert options["guardrail_id"] == "guardrail"
        assert options["additional_request_fields"]["thinking"]["type"] == "enabled"

    async def test_model_id_cannot_be_overridden_by_options_callback(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel") as model_cls,
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler(
                model_options=lambda _config: {"model_id": "wrong"}
            )(BASE_CONFIG, "hello")

        assert (
            model_cls.call_args.kwargs["model_id"] == "us.anthropic.claude-sonnet-4-5"
        )


class TestToolConversion:
    TOOL_CONFIG: ClassVar[dict[str, Any]] = {
        **BASE_CONFIG,
        "tools": {
            "lookup": {
                "name": "lookup",
                "description": "Look up an item",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                },
            },
            "missing": {
                "name": "missing",
                "description": "No handler registered",
                "parameters": {"type": "object"},
            },
        },
    }

    async def test_converts_callable_tools_and_filters_missing_handlers(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent) as agent_cls,
        ):
            await create_bedrock_agents_handler()(
                self.TOOL_CONFIG, "hello", {"lookup": AsyncMock()}
            )

        tools = agent_cls.call_args.kwargs["tools"]
        assert [tool.tool_name for tool in tools] == ["lookup"]
        assert tools[0].tool_spec == {
            "name": "lookup",
            "description": "Look up an item",
            "inputSchema": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            },
        }

    async def test_tool_execution_invokes_handler_and_unwraps_awaitable(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        lookup = AsyncMock(return_value={"value": "found"})

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent) as agent_cls,
        ):
            await create_bedrock_agents_handler()(
                self.TOOL_CONFIG, "hello", {"lookup": lookup}
            )

        result = await agent_cls.call_args.kwargs["tools"][0](id=42)

        lookup.assert_awaited_once_with({"id": 42})
        assert result == '{"value":"found"}'

    async def test_a_non_identifier_parameter_name_fails_conversion(self) -> None:
        config = {
            **BASE_CONFIG,
            "tools": {
                "lookup": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"bad-name": {"type": "string"}},
                    },
                }
            },
        }

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent"),
            pytest.raises(ValueError, match="not a valid parameter name"),
        ):
            await create_bedrock_agents_handler()(
                config, "hello", {"lookup": lambda args: "ok"}
            )


class _ScriptedBedrockClient:
    """A boto3 bedrock-runtime stand-in: each ConverseStream call returns the next turn."""

    def __init__(self, *turns: list[dict[str, Any]]) -> None:
        self._turns = list(turns)
        self.requests: list[dict[str, Any]] = []

    def converse_stream(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        return {"stream": self._turns.pop(0)}


def tool_use_turn(tool_use_id: str, name: str, input_json: str) -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": tool_use_id, "name": name}}
            }
        },
        {"contentBlockDelta": {"delta": {"toolUse": {"input": input_json}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
        {
            "metadata": {
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
            }
        },
    ]


def text_turn(text: str) -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"text": text}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "end_turn"}},
        {
            "metadata": {
                "usage": {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15}
            }
        },
    ]


class TestModelDrivenToolCall:
    """A model-driven call must pass Strands' input validation and reach the handler.

    Strands builds its validation model from the wrapper's signature, so a real ``Agent`` loop is
    the only faithful check: calling the converted tool directly skips ``validate_input``.
    """

    CONFIG: ClassVar[dict[str, Any]] = {
        **BASE_CONFIG,
        "tools": {
            "lookup": {
                "name": "lookup",
                "description": "Look up an item",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "note": {"type": "string"},
                    },
                    "required": ["id"],
                },
            }
        },
    }

    async def test_a_model_tool_call_reaches_the_handler_and_returns_its_result(
        self,
    ) -> None:
        client = _ScriptedBedrockClient(
            tool_use_turn("tool-1", "lookup", '{"id": 42, "note": "x"}'),
            text_turn("found"),
        )
        seen: list[Any] = []
        result = await create_bedrock_agents_handler(client=client)(
            self.CONFIG,
            "find 42",
            {"lookup": lambda args: seen.append(args) or {"value": 42}},
        )

        assert seen == [{"id": 42, "note": "x"}]
        assert result["output"] == "found"
        spec = client.requests[0]["toolConfig"]["tools"][0]["toolSpec"]
        assert spec["name"] == "lookup"
        assert spec["inputSchema"]["json"]["required"] == ["id"]
        tool_result = client.requests[1]["messages"][-1]["content"][0]["toolResult"]
        assert tool_result["status"] == "success"
        assert tool_result["content"] == [{"text": '{"value":42}'}]

    async def test_an_omitted_optional_parameter_is_not_passed_to_the_handler(
        self,
    ) -> None:
        client = _ScriptedBedrockClient(
            tool_use_turn("tool-1", "lookup", '{"id": 42}'),
            text_turn("found"),
        )
        seen: list[Any] = []
        await create_bedrock_agents_handler(client=client)(
            self.CONFIG,
            "find 42",
            {"lookup": lambda args: seen.append(args) or "ok"},
        )

        assert seen == [{"id": 42}]

    async def test_an_underscore_prefixed_parameter_reaches_the_handler(self) -> None:
        config = {
            **BASE_CONFIG,
            "tools": {
                "lookup": {
                    "name": "lookup",
                    "description": "Look up an item",
                    "parameters": {
                        "type": "object",
                        "properties": {"_id": {"type": "string"}},
                        "required": ["_id"],
                    },
                }
            },
        }
        client = _ScriptedBedrockClient(
            tool_use_turn("tool-1", "lookup", '{"_id": "abc"}'), text_turn("found")
        )
        seen: list[Any] = []
        await create_bedrock_agents_handler(client=client)(
            config, "find abc", {"lookup": lambda args: seen.append(args) or "ok"}
        )

        assert seen == [{"_id": "abc"}]

    async def test_a_tool_that_declares_no_parameters_runs(self) -> None:
        config = {
            **BASE_CONFIG,
            "tools": {"now": {"name": "now", "parameters": {"type": "object"}}},
        }
        client = _ScriptedBedrockClient(
            tool_use_turn("tool-1", "now", "{}"), text_turn("done")
        )
        seen: list[Any] = []
        await create_bedrock_agents_handler(client=client)(
            config, "what time is it", {"now": lambda args: seen.append(args) or "noon"}
        )

        assert seen == [{}]


class TestToolResultSerialization:
    """Tool values reach Strands as text through the shared serializer."""

    @staticmethod
    async def _tool_result(result_value: Any) -> Any:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        config = {
            **BASE_CONFIG,
            "tools": {"lookup": {"description": "Look up", "parameters": {}}},
        }

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent) as agent_cls,
        ):
            await create_bedrock_agents_handler()(
                config, "hello", {"lookup": AsyncMock(return_value=result_value)}
            )

        return await agent_cls.call_args.kwargs["tools"][0]()

    async def test_non_ascii_dict_result_is_text_json(self) -> None:
        assert await self._tool_result({"temp": 72, "city": "Zürich"}) == (
            '{"temp":72,"city":"Zürich"}'
        )

    async def test_null_result_is_empty_text(self) -> None:
        assert await self._tool_result(None) == ""

    async def test_cyclic_result_falls_back_to_a_safe_string(self) -> None:
        cyclic: dict[str, Any] = {}
        cyclic["self"] = cyclic
        assert await self._tool_result(cyclic) == "{'self': {...}}"


class TestAbsentDescription:
    async def test_a_description_less_tool_registers_on_a_real_strands_agent(
        self,
    ) -> None:
        from strands import Agent

        config = {
            **BASE_CONFIG,
            "tools": {"lookup": {"name": "lookup", "parameters": {"type": "object"}}},
        }

        tools = handler_module._tools(config, {"lookup": lambda _args: "ok"})
        Agent(model=MagicMock(), tools=tools, callback_handler=None)

        assert tools[0].tool_spec["description"] != ""

    async def test_an_empty_description_is_omitted_like_an_absent_one(self) -> None:
        from strands import Agent

        config = {
            **BASE_CONFIG,
            "tools": {
                "lookup": {
                    "name": "lookup",
                    "description": "",
                    "parameters": {"type": "object"},
                }
            },
        }

        tools = handler_module._tools(config, {"lookup": lambda _args: "ok"})
        Agent(model=MagicMock(), tools=tools, callback_handler=None)

        assert tools[0].tool_spec["description"] != ""


class TestToolAuthorization:
    """Only config-attached function tools become Strands tools."""

    @staticmethod
    def _config(*names: str) -> dict[str, Any]:
        return {
            **BASE_CONFIG,
            "tools": {
                name: {"description": name, "parameters": {"type": "object"}}
                for name in names
            },
        }

    async def test_native_tracking_stub_is_not_offered(self) -> None:
        from launchdarkly_ai_server import NATIVE_TOOL_KEY, NativeTool

        stub = MagicMock()
        setattr(stub, NATIVE_TOOL_KEY, NativeTool("WebSearch"))
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent) as agent_cls,
        ):
            await create_bedrock_agents_handler()(
                self._config("web"), "hello", {"web": stub}
            )

        assert agent_cls.call_args.kwargs["tools"] == []
        stub.assert_not_called()

    async def test_registered_but_unattached_tool_is_not_converted(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        privileged = MagicMock()

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent) as agent_cls,
        ):
            await create_bedrock_agents_handler()(
                self._config("safe"),
                "hello",
                {"safe": MagicMock(), "privileged": privileged},
            )

        names = [tool.tool_name for tool in agent_cls.call_args.kwargs["tools"]]
        assert names == ["safe"]
        privileged.assert_not_called()


class TestClientEscapeHatch:
    async def test_preconstructed_boto3_client_is_installed_on_model(self) -> None:
        client = MagicMock(name="bedrock-runtime-client")
        model = MagicMock()
        internally_created_client = model.client
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel", return_value=model) as model_cls,
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler(
                client=client,
                api_key="must-not-reconfigure-client",
                region="us-east-1",
            )(BASE_CONFIG, "hello")

        assert model.client is client
        assert model.client is not internally_created_client
        assert "api_key" not in model_cls.call_args.kwargs
        assert "region_name" not in model_cls.call_args.kwargs

    async def test_boto_session_is_forwarded_without_raw_client(self) -> None:
        session = MagicMock(name="boto-session")
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel") as model_cls,
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler(boto_session=session)(
                BASE_CONFIG, "hello"
            )

        assert model_cls.call_args.kwargs["boto_session"] is session

    async def test_api_key_is_forwarded_without_raw_client(self) -> None:
        """Without an injected client the Bedrock API key reaches BedrockModel, which applies
        it to the client it builds; it is never written to the process environment."""
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel") as model_cls,
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler(api_key="bedrock-api-key")(
                BASE_CONFIG, "hello"
            )

        assert model_cls.call_args.kwargs["api_key"] == "bedrock-api-key"
        assert "AWS_BEARER_TOKEN_BEDROCK" not in os.environ


class TestStreamingLifecycle:
    async def test_abandoned_stream_closes_model_tool_and_root_spans(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spans: list[_RecordingSpan] = []
        monkeypatch.setattr(
            handler_module,
            "start_root_span",
            lambda *_args, **_kwargs: _new_span(spans, "root"),
        )
        monkeypatch.setattr(
            handler_module,
            "start_model_span",
            lambda *_args: _new_span(spans, "model"),
        )
        monkeypatch.setattr(
            handler_module,
            "start_tool_span",
            lambda *_args: _new_span(spans, "tool"),
        )
        monkeypatch.setattr(handler_module, "parent_context_of", lambda _span: None)

        class FakeModel:
            client = MagicMock()

            async def stream(self, *_args: Any, **_kwargs: Any):
                yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1}}}
                await asyncio.Event().wait()

        class FakeAgent:
            def __init__(self, **kwargs: Any) -> None:
                self.model = kwargs["model"]
                self.hook = kwargs["hooks"][0]

            async def stream_async(self, _prompt: Any):
                async for _event in self.model.stream([], None, None):
                    self.hook.before(
                        SimpleNamespace(
                            tool_use={
                                "toolUseId": "tool-1",
                                "name": "lookup",
                                "input": {},
                            }
                        )
                    )
                    yield {"data": "first"}
                    await asyncio.Event().wait()

        with (
            patch("strands.models.BedrockModel", return_value=FakeModel()),
            patch("strands.Agent", FakeAgent),
        ):
            provider_stream = await create_bedrock_agents_handler().stream(
                BASE_CONFIG, "hello"
            )
            assert await anext(provider_stream) == {"type": "chunk", "text": "first"}
            await provider_stream.aclose()

        assert [span.name for span in spans] == ["root", "model", "tool"]
        assert all(not span.is_recording() for span in spans)
        assert all(
            span.attributes["launchdarkly.stream.abandoned"] is True for span in spans
        )

    async def test_cancelled_stream_marks_model_tool_and_root_cancelled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spans: list[_RecordingSpan] = []
        monkeypatch.setattr(
            handler_module,
            "start_root_span",
            lambda *_args, **_kwargs: _new_span(spans, "root"),
        )
        monkeypatch.setattr(
            handler_module,
            "start_model_span",
            lambda *_args: _new_span(spans, "model"),
        )
        monkeypatch.setattr(
            handler_module,
            "start_tool_span",
            lambda *_args: _new_span(spans, "tool"),
        )
        monkeypatch.setattr(handler_module, "parent_context_of", lambda _span: None)
        entered = asyncio.Event()

        class FakeModel:
            client = MagicMock()

            async def stream(self, *_args: Any, **_kwargs: Any):
                yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1}}}
                await asyncio.Event().wait()

        class FakeAgent:
            def __init__(self, **kwargs: Any) -> None:
                self.model = kwargs["model"]
                self.hook = kwargs["hooks"][0]

            async def stream_async(self, _prompt: Any):
                async for _event in self.model.stream([], None, None):
                    self.hook.before(
                        SimpleNamespace(
                            tool_use={
                                "toolUseId": "tool-1",
                                "name": "lookup",
                                "input": {},
                            }
                        )
                    )
                    entered.set()
                    await asyncio.Event().wait()
                    yield {"data": "unreachable"}

        with (
            patch("strands.models.BedrockModel", return_value=FakeModel()),
            patch("strands.Agent", FakeAgent),
        ):
            provider_stream = await create_bedrock_agents_handler().stream(
                BASE_CONFIG, "hello"
            )
            pending = asyncio.create_task(anext(provider_stream))
            await entered.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending

        assert [span.name for span in spans] == ["root", "model", "tool"]
        assert all(not span.is_recording() for span in spans)
        assert all(
            span.attributes["launchdarkly.run.cancelled"] is True for span in spans
        )

    async def test_cancelled_invoke_reports_usage_on_root_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spans: list[_RecordingSpan] = []
        monkeypatch.setattr(
            handler_module,
            "start_root_span",
            lambda *_args, **_kwargs: _new_span(spans, "root"),
        )
        monkeypatch.setattr(
            handler_module,
            "start_model_span",
            lambda *_args: _new_span(spans, "model"),
        )
        monkeypatch.setattr(handler_module, "parent_context_of", lambda _span: None)
        entered = asyncio.Event()

        class FakeModel:
            client = MagicMock()

            async def stream(self, *_args: Any, **_kwargs: Any):
                yield {
                    "metadata": {
                        "usage": {
                            "inputTokens": 10,
                            "outputTokens": 5,
                            "totalTokens": 15,
                        }
                    }
                }

        class FakeAgent:
            def __init__(self, **kwargs: Any) -> None:
                self.model = kwargs["model"]

            async def invoke_async(self, _prompt: Any):
                async for _event in self.model.stream([], None, None):
                    pass
                entered.set()
                await asyncio.Event().wait()

        with (
            patch("strands.models.BedrockModel", return_value=FakeModel()),
            patch("strands.Agent", FakeAgent),
        ):
            pending = asyncio.create_task(
                create_bedrock_agents_handler()(BASE_CONFIG, "hello")
            )
            await entered.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending

        root = spans[0]
        assert all(not span.is_recording() for span in spans)
        assert root.attributes["launchdarkly.run.cancelled"] is True
        assert root.attributes["gen_ai.usage.input_tokens"] == 10
        assert root.attributes["gen_ai.usage.output_tokens"] == 5
        assert root.attributes["gen_ai.usage.total_tokens"] == 15


class TestStructuredOutput:
    async def test_uses_strands_structured_output_when_supported(self) -> None:
        from pydantic import BaseModel

        class Output(BaseModel):
            name: str
            tags: list[str] = []

        result = agent_result()
        result.structured_output = Output(name="Ada", tags=["x"])
        config = {
            **BASE_CONFIG,
            "outputFormat": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name"],
            },
        }
        created: list[Any] = []

        class FakeAgent:
            def __init__(
                self,
                *,
                model: Any,
                system_prompt: str | None = None,
                tools: Any = None,
                hooks: Any = None,
                callback_handler: Any = None,
                structured_output_model: Any = None,
            ) -> None:
                self.system_prompt = system_prompt
                self.structured_output_model = structured_output_model
                created.append(self)

            async def invoke_async(self, _prompt: Any) -> Any:
                return result

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", FakeAgent),
        ):
            response = await create_bedrock_agents_handler()(config, "hello")

        assert response["output"] == '{"name":"Ada","tags":["x"]}'
        assert created[0].structured_output_model.__name__ == "StructuredOutput"
        assert "Respond with valid JSON" not in (created[0].system_prompt or "")

    async def test_falls_back_to_system_instruction_when_unsupported(self) -> None:
        result = agent_result()
        config = {
            **BASE_CONFIG,
            "outputFormat": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            },
        }
        created: list[Any] = []

        class LegacyAgent:
            def __init__(
                self,
                *,
                model: Any,
                system_prompt: str | None = None,
                tools: Any = None,
                hooks: Any = None,
                callback_handler: Any = None,
            ) -> None:
                self.system_prompt = system_prompt
                created.append(self)

            async def invoke_async(self, _prompt: Any) -> Any:
                return result

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", LegacyAgent),
        ):
            response = await create_bedrock_agents_handler()(config, "hello")

        assert response["output"] == "done"
        assert "Respond with valid JSON matching this schema" in (
            created[0].system_prompt or ""
        )
        assert '{"type":"object"' in (created[0].system_prompt or "")

    async def test_stream_ignores_output_format(self) -> None:
        config = {
            **BASE_CONFIG,
            "outputFormat": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            },
        }
        created: list[Any] = []

        class FakeAgent:
            def __init__(self, **kwargs: Any) -> None:
                self.system_prompt = kwargs.get("system_prompt")
                self.options = kwargs
                created.append(self)

            async def stream_async(self, _prompt: Any) -> Any:
                yield {"data": "hi"}

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", FakeAgent),
        ):
            stream = await create_bedrock_agents_handler().stream(config, "hello")
            events = [event async for event in stream]

        assert events[-1]["output"] == "hi"
        assert "Respond with valid JSON" not in (created[0].system_prompt or "")
        assert "structured_output_model" not in created[0].options


class RecordedSpan:
    def __init__(self, name: str, context: Any = None) -> None:
        self.name = name
        self.context = context
        self.attributes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.ended = 0

    def is_recording(self) -> bool:
        return self.ended == 0

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append((name, attributes or {}))

    def set_status(self, *_args: Any) -> None:
        pass

    def record_exception(self, _error: BaseException) -> None:
        pass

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

    def named(self, prefix: str) -> list[RecordedSpan]:
        return [span for span in self.spans if span.name.startswith(prefix)]


class TestBlankTextBlocks:
    async def test_empty_input_sends_placeholder(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(BASE_CONFIG, "")

        assert agent.invoke_async.await_args.args[0] == "."

    async def test_whitespace_input_is_replaced(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(BASE_CONFIG, "   ")

        assert agent.invoke_async.await_args.args[0] == "."

    async def test_blank_message_content_renders_as_placeholder(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        config = {
            **BASE_CONFIG,
            "instructions": None,
            "messages": [{"role": "user", "content": ""}],
        }

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(config, "")

        assert agent.invoke_async.await_args.args[0] == [
            {"role": "user", "content": [{"text": "."}]}
        ]

    async def test_history_message_with_only_blank_blocks_sends_placeholder(
        self,
    ) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        history = [
            {"role": "user", "content": [{"type": "text", "text": "  "}]},
            {"role": "assistant", "content": "reply"},
        ]

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(BASE_CONFIG, "hello", {}, {}, history)

        assert agent.invoke_async.await_args.args[0] == [
            {"role": "user", "content": [{"text": "."}]},
            {"role": "assistant", "content": [{"text": "reply"}]},
            {"role": "user", "content": [{"text": "hello"}]},
        ]

    async def test_empty_input_after_assistant_sends_placeholder_turn(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(
                BASE_CONFIG, "", {}, {}, [{"role": "assistant", "content": "reply"}]
            )

        assert agent.invoke_async.await_args.args[0] == [
            {"role": "assistant", "content": [{"text": "reply"}]},
            {"role": "user", "content": [{"text": "."}]},
        ]


class TestConsecutiveUserTurns:
    async def test_user_input_following_user_turn_merges_into_one_turn(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(
                BASE_CONFIG, "later", {}, {}, [{"role": "user", "content": "earlier"}]
            )

        assert agent.invoke_async.await_args.args[0] == [
            {"role": "user", "content": [{"text": "earlier"}, {"text": "later"}]}
        ]

    async def test_user_input_following_assistant_turn_appends_a_turn(self) -> None:
        agent = MagicMock()
        agent.invoke_async = AsyncMock(return_value=agent_result())
        history = [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "reply"},
        ]

        with (
            patch("strands.models.BedrockModel"),
            patch("strands.Agent", return_value=agent),
        ):
            await create_bedrock_agents_handler()(BASE_CONFIG, "later", {}, {}, history)

        assert agent.invoke_async.await_args.args[0] == [
            {"role": "user", "content": [{"text": "earlier"}]},
            {"role": "assistant", "content": [{"text": "reply"}]},
            {"role": "user", "content": [{"text": "later"}]},
        ]


def _recording() -> Any:
    import launchdarkly_ai_bedrock_agents.spans as spans_mod

    recorder = SpanRecorder()
    return patch.object(spans_mod, "trace", recorder), recorder


class TestTelemetryContract:
    async def test_maps_cased_stop_reason_and_folds_cache_on_chat_span(self) -> None:
        class FakeModel:
            async def stream(self, *_args: Any, **_kwargs: Any):
                yield {
                    "contentBlockDelta": {"delta": {"text": "hi"}},
                }
                yield {
                    "metadata": {
                        "usage": {
                            "inputTokens": 3,
                            "outputTokens": 10,
                            "cacheReadInputTokens": 20,
                            "cacheWriteInputTokens": 2,
                        }
                    }
                }
                yield {"messageStop": {"stopReason": "End_Turn"}}

        class FakeAgent:
            def __init__(self, **kwargs: Any) -> None:
                self.model = kwargs["model"]

            async def invoke_async(self, prompt: Any) -> Any:
                async for _event in self.model.stream(
                    [{"role": "user", "content": [{"text": prompt}]}],
                    None,
                    "Help Ada.",
                ):
                    pass
                raise RuntimeError("provider failed after a billed turn")

        ctx, rec = _recording()
        with (
            ctx,
            patch("strands.models.BedrockModel", return_value=FakeModel()),
            patch("strands.Agent", FakeAgent),
        ):
            with pytest.raises(RuntimeError, match="billed turn"):
                await create_bedrock_agents_handler()(
                    BASE_CONFIG, "hello", {}, {"name": "Ada"}
                )

        root = rec.named("invoke_agent")[0]
        chat = rec.named("chat ")[0]
        assert chat.attributes["gen_ai.response.finish_reasons"] == ["stop"]
        assert chat.attributes["gen_ai.usage.input_tokens"] == 25
        assert root.attributes["gen_ai.usage.input_tokens"] == 25
        assert root.attributes["gen_ai.system"] == "aws.bedrock"
        assert chat.name == "chat us.anthropic.claude-sonnet-4-5"

    async def test_records_history_and_chat_content_when_capture_is_on(self) -> None:
        class FakeModel:
            async def stream(self, *_args: Any, **_kwargs: Any):
                yield {"contentBlockDelta": {"delta": {"text": "done"}}}
                yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1}}}
                yield {"messageStop": {"stopReason": "end_turn"}}

        class FakeAgent:
            def __init__(self, **kwargs: Any) -> None:
                self.model = kwargs["model"]

            async def invoke_async(self, prompt: Any) -> Any:
                async for _event in self.model.stream(prompt, None, "Be concise."):
                    pass
                return agent_result()

        config = {
            **BASE_CONFIG,
            "instructions": None,
            "messages": [
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "ok"},
            ],
        }
        ctx, rec = _recording()
        with (
            ctx,
            patch("strands.models.BedrockModel", return_value=FakeModel()),
            patch("strands.Agent", FakeAgent),
        ):
            await create_bedrock_agents_handler(capture_content=True)(config, "hello")

        root = rec.named("invoke_agent")[0]
        chat = rec.named("chat ")[0]
        assert "gen_ai.input.messages" in root.attributes
        assert "gen_ai.input.messages" in chat.attributes
        assert "gen_ai.output.messages" in chat.attributes
        assert "earlier" in root.attributes["gen_ai.input.messages"]


class _RecordingSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.ended = False

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append((name, attributes or {}))

    def set_status(self, *_args: Any) -> None:
        pass

    def record_exception(self, _error: BaseException) -> None:
        pass

    def end(self) -> None:
        self.ended = True

    def is_recording(self) -> bool:
        return not self.ended


def _new_span(spans: list[_RecordingSpan], name: str) -> _RecordingSpan:
    span = _RecordingSpan(name)
    spans.append(span)
    return span


class TestFailedToolSpans:
    """A tool the model called that ends in error is marked tool_error."""

    def test_after_hook_marks_a_failed_tool_call_tool_error(self) -> None:
        import launchdarkly_ai_bedrock_agents.spans as spans_mod

        recorder = SpanRecorder()
        with patch.object(spans_mod, "trace", recorder):
            run_spans = handler_module._RunSpans(None, False)
            tool_use = {"toolUseId": "t1", "name": "lookup", "input": {}}
            run_spans.before(SimpleNamespace(tool_use=tool_use))
            run_spans.after(
                SimpleNamespace(
                    tool_use=tool_use, exception=RuntimeError("boom"), result=None
                )
            )

        span = recorder.named("execute_tool ")[0]
        assert span.attributes["error.type"] == "tool_error"
        assert not span.is_recording()
