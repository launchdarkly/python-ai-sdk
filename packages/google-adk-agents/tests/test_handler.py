"""Google ADK agents handler tests.

The ADK runtime is mocked. These tests must not open a network connection.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import launchdarkly_ai_google_adk_agents.handler as handler_mod
import launchdarkly_ai_google_adk_agents.spans as spans_mod
from launchdarkly_ai_google_adk_agents.handler import (
    AdkErrorEvent,
    _history_contents,
    create_google_adk_agents_handler,
)

BASE_CONFIG: dict[str, Any] = {
    "model": {"name": "gemini-2.5-flash"},
    "provider": {"name": "Google"},
    "instructions": "Be helpful.",
}


def _usage(prompt: int = 10, candidates: int = 5, total: int = 15) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        total_token_count=total,
    )


def _event(
    text: str = "answer",
    *,
    partial: bool = False,
    usage: Any = None,
    final: bool = True,
) -> SimpleNamespace:
    event = SimpleNamespace(
        content=SimpleNamespace(parts=[SimpleNamespace(text=text, inline_data=None)]),
        partial=partial,
        usage_metadata=usage if usage is not None else _usage(),
    )
    event.is_final_response = lambda: final and not partial
    return event


def _message_text(message: Any) -> str:
    parts = message.parts if hasattr(message, "parts") else message["parts"]
    part = parts[0]
    if hasattr(part, "text"):
        return part.text
    return part["text"]


class _FakeFunctionTool:
    created: ClassVar[list[_FakeFunctionTool]] = []

    def __init__(self, func: Any, **kwargs: Any) -> None:
        self.func = func
        self.name = kwargs.get("name", getattr(func, "__name__", ""))
        self.description = kwargs.get("description")
        self.parameters = kwargs.get("parameters")
        _FakeFunctionTool.created.append(self)


class _FakeRunner:
    last: ClassVar[_FakeRunner | None] = None
    events: ClassVar[list[Any]] = []
    explode: ClassVar[BaseException | None] = None

    def __init__(
        self,
        agent: Any = None,
        *,
        app_name: str | None = None,
        plugins: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.agent = agent
        self.app_name = app_name
        self.plugins = list(plugins or [])
        self.kwargs = kwargs
        session = SimpleNamespace(id="sess-1")
        self.session_service = SimpleNamespace(
            create_session=AsyncMock(return_value=session),
            append_event=AsyncMock(),
        )
        self.run_calls: list[dict[str, Any]] = []
        _FakeRunner.last = self

    async def run_async(self, **kwargs: Any) -> Any:
        self.run_calls.append(kwargs)
        if _FakeRunner.explode is not None:
            raise _FakeRunner.explode
        plugin = self.plugins[0] if self.plugins else None
        if plugin is not None and hasattr(plugin, "after_model_callback"):
            await plugin.before_model_callback(
                callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
            )
            response = SimpleNamespace(
                content=_FakeRunner.events[-1].content if _FakeRunner.events else None,
                usage_metadata=_usage(),
                partial=False,
            )
            result = plugin.after_model_callback(
                callback_context=SimpleNamespace(),
                llm_response=response,
            )
            if inspect.isawaitable(result):
                await result
        for event in _FakeRunner.events:
            yield event


@pytest.fixture(autouse=True)
def _adk_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeFunctionTool.created = []
    _FakeRunner.last = None
    _FakeRunner.events = [_event()]
    _FakeRunner.explode = None
    monkeypatch.setattr(handler_mod, "InMemoryRunner", _FakeRunner)
    monkeypatch.setattr(
        handler_mod,
        "LlmAgent",
        MagicMock(side_effect=lambda **kw: SimpleNamespace(**kw)),
    )
    monkeypatch.setattr(handler_mod, "FunctionTool", _FakeFunctionTool)
    monkeypatch.setattr(
        handler_mod, "Gemini", MagicMock(side_effect=lambda **kw: SimpleNamespace(**kw))
    )
    monkeypatch.setattr(
        handler_mod,
        "LiteLlm",
        MagicMock(side_effect=lambda **kw: SimpleNamespace(**kw)),
    )
    monkeypatch.setattr(
        spans_mod, "start_root_span", MagicMock(return_value=MagicMock(name="root"))
    )
    monkeypatch.setattr(
        spans_mod, "start_model_span", MagicMock(return_value=MagicMock(name="model"))
    )
    monkeypatch.setattr(
        spans_mod, "start_tool_span", MagicMock(return_value=MagicMock(name="tool"))
    )
    # Spy wrappers: assertions still work (e.g. assert_called), but the real
    # implementation also runs. Non-exporter tests now exercise the span
    # finish/fail code paths instead of silently swallowing them.
    monkeypatch.setattr(
        spans_mod,
        "finish_model_span",
        MagicMock(wraps=_REAL_SPAN_FNS["finish_model_span"]),
    )
    monkeypatch.setattr(
        spans_mod,
        "finish_root_span",
        MagicMock(wraps=_REAL_SPAN_FNS["finish_root_span"]),
    )
    monkeypatch.setattr(
        spans_mod,
        "fail_span",
        MagicMock(wraps=_REAL_SPAN_FNS["fail_span"]),
    )


def _gemini_client_kwargs() -> dict[str, Any]:
    kwargs = handler_mod.Gemini.call_args.kwargs
    return dict(kwargs.get("client_kwargs") or {})


class TestFactory:
    def test_provides_for_is_wildcard_agent(self) -> None:
        handler = create_google_adk_agents_handler()
        assert handler.provides_for == ("*", "agent")

    def test_capture_content_follows_the_process_default(self) -> None:
        handler = create_google_adk_agents_handler()
        assert handler._capture_content_override is None
        assert handler.capture_content is True

    def test_capture_content_can_be_overridden(self) -> None:
        assert (
            create_google_adk_agents_handler(capture_content=True).capture_content
            is True
        )
        assert (
            create_google_adk_agents_handler(capture_content=False).capture_content
            is False
        )

    def test_factory_returns_independent_handlers(self) -> None:
        first = create_google_adk_agents_handler()
        second = create_google_adk_agents_handler()
        assert first is not second


class TestAuth:
    async def test_default_transport_is_gemini_without_vertex(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert handler_mod.Gemini.call_args.kwargs["model"] == "gemini-2.5-flash"
        assert _gemini_client_kwargs().get("vertexai") is not True
        handler_mod.LiteLlm.assert_not_called()

    async def test_explicit_api_key_is_forwarded_only_in_gemini_mode(self) -> None:
        await create_google_adk_agents_handler(api_key="gemini-key")(
            BASE_CONFIG, "hello"
        )
        client_kwargs = _gemini_client_kwargs()
        assert client_kwargs["api_key"] == "gemini-key"
        assert client_kwargs.get("vertexai") is not True

    async def test_vertex_opt_in_sets_project_and_location_without_api_key(
        self,
    ) -> None:
        await create_google_adk_agents_handler(
            use_vertexai=True,
            project="ld-proj",
            location="us-central1",
            api_key="should-not-be-used",
        )(BASE_CONFIG, "hello")
        client_kwargs = _gemini_client_kwargs()
        assert client_kwargs["vertexai"] is True
        assert client_kwargs["project"] == "ld-proj"
        assert client_kwargs["location"] == "us-central1"
        assert "api_key" not in client_kwargs

    async def test_vertex_reads_project_and_location_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
        await create_google_adk_agents_handler(use_vertexai=True)(BASE_CONFIG, "hello")
        client_kwargs = _gemini_client_kwargs()
        assert client_kwargs["project"] == "env-proj"
        assert client_kwargs["location"] == "global"

    def test_vertex_without_project_or_location_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
        monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
        with pytest.raises(ValueError, match="project"):
            create_google_adk_agents_handler(use_vertexai=True)

    async def test_injected_model_skips_gemini_and_litellm(self) -> None:
        model = object()
        await create_google_adk_agents_handler(model=model)(BASE_CONFIG, "hello")
        assert handler_mod.LlmAgent.call_args.kwargs["model"] is model
        handler_mod.Gemini.assert_not_called()
        handler_mod.LiteLlm.assert_not_called()

    async def test_model_factory_receives_the_config(self) -> None:
        seen: list[dict[str, Any]] = []

        def factory(config: dict[str, Any]) -> object:
            seen.append(config)
            return "built-model"

        await create_google_adk_agents_handler(model=factory)(BASE_CONFIG, "hello")
        assert seen == [BASE_CONFIG]
        assert handler_mod.LlmAgent.call_args.kwargs["model"] == "built-model"

    async def test_non_gemini_provider_uses_litellm_model_id(self) -> None:
        config = {
            "model": {"name": "gpt-4o"},
            "provider": {"name": "OpenAI"},
            "instructions": "Be helpful.",
        }
        await create_google_adk_agents_handler()(config, "hello")
        assert handler_mod.LiteLlm.call_args.kwargs["model"] == "openai/gpt-4o"
        handler_mod.Gemini.assert_not_called()

    async def test_empty_provider_stays_on_gemini(self) -> None:
        config = {
            "model": {"name": "gemini-2.5-flash"},
            "provider": {"name": ""},
            "instructions": "Be helpful.",
        }
        await create_google_adk_agents_handler()(config, "hello")
        assert handler_mod.Gemini.call_args.kwargs["model"] == "gemini-2.5-flash"
        handler_mod.LiteLlm.assert_not_called()

    async def test_missing_provider_stays_on_gemini(self) -> None:
        config = {
            "model": {"name": "gemini-2.5-flash"},
            "instructions": "Be helpful.",
        }
        await create_google_adk_agents_handler()(config, "hello")
        assert handler_mod.Gemini.call_args.kwargs["model"] == "gemini-2.5-flash"
        handler_mod.LiteLlm.assert_not_called()

    async def test_slashed_model_name_is_passed_through_to_litellm(self) -> None:
        config = {
            "model": {"name": "anthropic/claude-sonnet-4"},
            "provider": {"name": "Anthropic"},
            "instructions": "Be helpful.",
        }
        await create_google_adk_agents_handler()(config, "hello")
        assert (
            handler_mod.LiteLlm.call_args.kwargs["model"] == "anthropic/claude-sonnet-4"
        )


class TestPromptAndRun:
    async def test_instructions_are_templated_onto_the_agent(self) -> None:
        config = {**BASE_CONFIG, "instructions": "Hello {{name}} {{missing}}"}
        await create_google_adk_agents_handler()(
            config, "question", None, {"name": "Ada"}
        )
        assert (
            handler_mod.LlmAgent.call_args.kwargs["instruction"]
            == "Hello Ada {{missing}}"
        )

    async def test_instructions_win_over_messages(self) -> None:
        config = {
            **BASE_CONFIG,
            "instructions": "from-instructions",
            "messages": [{"role": "system", "content": "from-messages"}],
        }
        await create_google_adk_agents_handler()(config, "question")
        assert (
            handler_mod.LlmAgent.call_args.kwargs["instruction"] == "from-instructions"
        )

    async def test_user_input_is_the_new_message_text(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        runner = _FakeRunner.last
        assert runner is not None
        assert _message_text(runner.run_calls[0]["new_message"]) == "hello"

    async def test_missing_user_input_sends_an_empty_text_part(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, None)
        runner = _FakeRunner.last
        assert runner is not None
        assert _message_text(runner.run_calls[0]["new_message"]) == ""

    async def test_runner_receives_exactly_one_plugin(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        runner = _FakeRunner.last
        assert runner is not None
        assert len(runner.plugins) == 1

    async def test_final_event_usage_metadata_is_returned(self) -> None:
        _FakeRunner.events = [_event("the answer", usage=_usage(11, 7, 18))]
        result = await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert result["output"] == "the answer"
        assert result["usage"] == {"input": 11, "output": 7, "total": 18}

    async def test_missing_usage_is_zeros(self) -> None:
        _FakeRunner.events = [_event("ok", usage=None)]
        _FakeRunner.events[0].usage_metadata = None
        result = await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert result["usage"] == {"input": 0, "output": 0, "total": 0}

    async def test_partial_events_are_not_double_counted(self) -> None:
        _FakeRunner.events = [
            _event("hel", partial=True, usage=_usage(3, 1, 4), final=False),
            _event("hello", usage=_usage(3, 2, 5)),
        ]
        result = await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert result["output"] == "hello"
        assert result["usage"]["total"] == 5

    async def test_blocking_call_sets_output_schema(self) -> None:
        config = {
            **BASE_CONFIG,
            "outputFormat": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
        }
        await create_google_adk_agents_handler()(config, "hello")
        assert handler_mod.LlmAgent.call_args.kwargs.get("output_schema") is not None

    async def test_allowlisted_model_parameters_reach_generate_content_config(
        self,
    ) -> None:
        config = {
            **BASE_CONFIG,
            "model": {
                "name": "gemini-2.5-flash",
                "parameters": {
                    "temperature": 0.2,
                    "max_tokens": 128,
                    "api_key": "should-not-forward",
                    "top_p": 0.8,
                },
            },
        }
        await create_google_adk_agents_handler()(config, "hello")
        gcc = handler_mod.LlmAgent.call_args.kwargs.get("generate_content_config")
        assert gcc == {
            "temperature": 0.2,
            "max_output_tokens": 128,
            "top_p": 0.8,
        }

    async def test_max_completion_tokens_wins_over_max_tokens(self) -> None:
        config = {
            **BASE_CONFIG,
            "model": {
                "name": "gemini-2.5-flash",
                "parameters": {
                    "max_tokens": 128,
                    "max_completion_tokens": 256,
                },
            },
        }
        await create_google_adk_agents_handler()(config, "hello")
        gcc = handler_mod.LlmAgent.call_args.kwargs.get("generate_content_config")
        assert gcc == {"max_output_tokens": 256}

    async def test_history_is_seeded_before_run(self) -> None:
        history = [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "ack"},
        ]
        await create_google_adk_agents_handler()(
            BASE_CONFIG, "now", None, None, history
        )
        runner = _FakeRunner.last
        assert runner is not None
        assert runner.session_service.append_event.await_count == 2
        assert _message_text(runner.run_calls[0]["new_message"]) == "now"


class TestHistoryContents:
    def test_url_image_blocks_are_not_sent_as_empty_inline_data(self) -> None:
        contents = _history_contents(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/a.png",
                            },
                        },
                    ],
                }
            ]
        )
        assert len(contents[0].parts) == 1
        assert contents[0].parts[0].text == "see"

    def test_url_only_image_history_is_omitted(self) -> None:
        contents = _history_contents(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/a.png",
                            },
                        },
                    ],
                }
            ]
        )
        assert contents == []

    def test_image_history_uses_inline_data_bytes(self) -> None:
        contents = _history_contents(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "aGVsbG8=",
                            },
                        },
                    ],
                }
            ]
        )
        image = contents[0].parts[1].inline_data
        assert image.mime_type == "image/png"
        assert image.data == b"hello"


class TestTools:
    async def test_only_tools_with_handlers_are_forwarded(self) -> None:
        config = {
            **BASE_CONFIG,
            "tools": {
                "lookup": {
                    "name": "lookup",
                    "description": "find",
                    "parameters": {"type": "object"},
                },
                "other": {
                    "name": "other",
                    "description": "nope",
                    "parameters": {"type": "object"},
                },
                "extra": {
                    "name": "extra",
                    "description": "also",
                    "parameters": {"type": "object"},
                },
            },
        }

        def lookup(q: str) -> str:
            return f"found {q}"

        def extra() -> str:
            return "extra"

        await create_google_adk_agents_handler()(
            config,
            "hello",
            {"lookup": lookup, "extra": extra},
        )
        names = {tool.name for tool in _FakeFunctionTool.created}
        assert names == {"lookup", "extra"}
        lookup_tool = next(
            tool for tool in _FakeFunctionTool.created if tool.name == "lookup"
        )
        assert lookup_tool.description == "find"
        assert lookup_tool.func("ada") == "found ada"

    async def test_tool_error_is_returned_to_the_model(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        result = plugin.on_tool_error_callback(
            tool=SimpleNamespace(name="lookup"),
            tool_args={"q": "x"},
            tool_context=SimpleNamespace(),
            error=RuntimeError("tool broke"),
        )
        if inspect.isawaitable(result):
            result = await result
        assert isinstance(result, dict)
        assert "tool broke" in str(result)
        spans_mod.fail_span.assert_called()

    async def test_mapping_handler_receives_one_argument_object(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _StrictTool:
            def __init__(
                self, func: Any, *, require_confirmation: bool = False
            ) -> None:
                self.func = func
                self.name = getattr(func, "__name__", "")

        monkeypatch.setattr(handler_mod, "FunctionTool", _StrictTool)
        config = {
            **BASE_CONFIG,
            "tools": {
                "prefs": {
                    "name": "get_user_preferences",
                    "description": "prefs",
                    "parameters": {"type": "object"},
                }
            },
        }

        def get_preferences(args: dict[str, Any]) -> str:
            return str(args["user_id"])

        await create_google_adk_agents_handler()(
            config, "hello", {"get_user_preferences": get_preferences}
        )
        agent_tools = handler_mod.LlmAgent.call_args.kwargs["tools"]
        built = agent_tools[0]
        assert built.name == "get_user_preferences"
        assert built.func(user_id="ada") == "ada"

    async def test_native_tool_is_not_wrapped_as_a_function(self) -> None:
        from launchdarkly_ai_server import NATIVE_TOOL_KEY, NativeTool

        tracked: list[str] = []

        def stub() -> None:
            tracked.append("google_search")

        setattr(stub, NATIVE_TOOL_KEY, NativeTool("google_search"))
        config = {
            **BASE_CONFIG,
            "tools": {
                "search": {
                    "name": "google_search",
                    "description": "web",
                    "parameters": {"type": "object"},
                }
            },
        }
        await create_google_adk_agents_handler()(
            config, "hello", {"google_search": stub}
        )
        assert _FakeFunctionTool.created == []
        plugin = _FakeRunner.last.plugins[0]
        started = plugin.before_tool_callback(
            tool=SimpleNamespace(name="google_search"),
            tool_args={},
            tool_context=SimpleNamespace(function_call_id="call-1"),
        )
        if inspect.isawaitable(started):
            await started
        assert tracked == ["google_search"]

    async def test_output_schema_marks_properties_required(self) -> None:
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        await create_google_adk_agents_handler()(
            {**BASE_CONFIG, "outputFormat": schema}, "hello"
        )
        passed = handler_mod.LlmAgent.call_args.kwargs["output_schema"]
        assert passed["required"] == ["ok"]
        assert passed["additionalProperties"] is False
        assert "required" not in schema

    async def test_output_schema_replaces_a_partial_required_list(self) -> None:
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["a"],
        }
        await create_google_adk_agents_handler()(
            {**BASE_CONFIG, "outputFormat": schema}, "hello"
        )
        passed = handler_mod.LlmAgent.call_args.kwargs["output_schema"]
        assert passed["required"] == ["a", "b"]


class TestTelemetry:
    async def test_model_turn_uses_span_helpers(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        spans_mod.start_root_span.assert_called()
        spans_mod.start_model_span.assert_called()
        spans_mod.finish_model_span.assert_called()

    async def test_tool_callback_uses_start_tool_span(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        started = plugin.before_tool_callback(
            tool=SimpleNamespace(name="lookup"),
            tool_args={"q": "x"},
            tool_context=SimpleNamespace(),
        )
        if inspect.isawaitable(started):
            await started
        finished = plugin.after_tool_callback(
            tool=SimpleNamespace(name="lookup"),
            tool_args={"q": "x"},
            tool_context=SimpleNamespace(),
            result={"ok": True},
        )
        if inspect.isawaitable(finished):
            await finished
        spans_mod.start_tool_span.assert_called()
        assert spans_mod.start_tool_span.call_args.args[0] == "lookup"

    async def test_overlapping_calls_keep_distinct_ids(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        for call_id in ("call-1", "call-2"):
            started = plugin.before_tool_callback(
                tool=SimpleNamespace(name="lookup"),
                tool_args={"q": call_id},
                tool_context=SimpleNamespace(function_call_id=call_id),
            )
            if inspect.isawaitable(started):
                await started
        ids = [call.args[1] for call in spans_mod.start_tool_span.call_args_list]
        assert ids == ["call-1", "call-2"]

    async def test_capture_content_writes_messages_and_tool_arguments(self) -> None:
        span = MagicMock()
        span.attributes = {}
        span.set_attribute = lambda key, value: span.attributes.__setitem__(key, value)
        spans_mod.start_model_span.return_value = span
        spans_mod.start_tool_span.return_value = span
        await create_google_adk_agents_handler(capture_content=True)(
            BASE_CONFIG, "hello"
        )
        assert "gen_ai.input.messages" in span.attributes
        plugin = _FakeRunner.last.plugins[0]
        started = plugin.before_tool_callback(
            tool=SimpleNamespace(name="lookup"),
            tool_args={"q": "ada"},
            tool_context=SimpleNamespace(function_call_id="call-1"),
        )
        if inspect.isawaitable(started):
            await started
        finished = plugin.after_tool_callback(
            tool=SimpleNamespace(name="lookup"),
            tool_args={"q": "ada"},
            tool_context=SimpleNamespace(function_call_id="call-1"),
            result="found",
        )
        if inspect.isawaitable(finished):
            await finished
        assert "gen_ai.tool.call.arguments" in span.attributes

    async def test_runner_error_fails_and_ends_the_root_span(self) -> None:
        _FakeRunner.explode = RuntimeError("runner broke")
        with pytest.raises(RuntimeError, match="runner broke"):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        spans_mod.fail_span.assert_called()

    async def test_cancelled_run_fails_the_root_span_with_the_cancellation(
        self,
    ) -> None:
        _FakeRunner.explode = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        root_calls = [
            call
            for call in spans_mod.fail_span.call_args_list
            if call.args and call.args[0] is spans_mod.start_root_span.return_value
        ]
        assert root_calls
        assert isinstance(root_calls[0].args[1], asyncio.CancelledError)

    async def test_capture_content_writes_root_span_messages(self) -> None:
        root = spans_mod.start_root_span.return_value
        await create_google_adk_agents_handler(capture_content=True)(
            BASE_CONFIG, "hello"
        )
        attrs = {
            call.args[0]: call.args[1]
            for call in root.set_attribute.call_args_list
            if len(call.args) >= 2
        }
        assert "gen_ai.input.messages" in attrs
        assert "gen_ai.output.messages" in attrs
        assert "Be helpful." in attrs["gen_ai.system_instructions"]

    async def test_capture_content_off_writes_no_root_span_messages(self) -> None:
        root = spans_mod.start_root_span.return_value
        await create_google_adk_agents_handler(capture_content=False)(
            BASE_CONFIG, "hello"
        )
        keys = [
            call.args[0]
            for call in root.set_attribute.call_args_list
            if len(call.args) >= 2
        ]
        assert "gen_ai.input.messages" not in keys

    def test_bedrock_provider_name_is_aws_bedrock(self) -> None:
        config = {
            "model": {"name": "anthropic.claude-sonnet-4-5"},
            "provider": {"name": "Bedrock"},
            "instructions": "hi",
        }
        assert spans_mod.serving_provider(config) == "aws.bedrock"

    async def test_abandon_open_spans_does_not_fail_them(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        spans_mod.fail_span.reset_mock()
        plugin.abandon_open_spans()
        spans_mod.fail_span.assert_not_called()


class TestModelSpanLifetime:
    async def test_chat_span_opens_before_the_call_and_closes_after(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        spans_mod.start_model_span.reset_mock()
        spans_mod.finish_model_span.reset_mock()
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
        )
        spans_mod.start_model_span.assert_called_once()
        spans_mod.finish_model_span.assert_not_called()
        await plugin.after_model_callback(
            callback_context=SimpleNamespace(),
            llm_response=SimpleNamespace(
                content=None, usage_metadata=None, partial=False
            ),
        )
        spans_mod.finish_model_span.assert_called_once()

    async def test_partial_responses_do_not_close_the_chat_span(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        spans_mod.finish_model_span.reset_mock()
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
        )
        await plugin.after_model_callback(
            callback_context=SimpleNamespace(),
            llm_response=SimpleNamespace(content=None, partial=True),
        )
        spans_mod.finish_model_span.assert_not_called()

    async def test_model_error_fails_the_chat_span(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        spans_mod.fail_span.reset_mock()
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
        )
        model_span = spans_mod.start_model_span.return_value
        error = RuntimeError("model broke")
        await plugin.on_model_error_callback(
            callback_context=SimpleNamespace(),
            llm_request=SimpleNamespace(),
            error=error,
        )
        spans_mod.fail_span.assert_called_once_with(model_span, error)

    async def test_finish_reason_reaches_the_chat_span(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        spans_mod.finish_model_span.reset_mock()
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
        )
        await plugin.after_model_callback(
            callback_context=SimpleNamespace(),
            llm_response=SimpleNamespace(
                content=None,
                usage_metadata=None,
                partial=False,
                finish_reason=SimpleNamespace(value="MAX_TOKENS"),
            ),
        )
        assert spans_mod.finish_model_span.call_args.args[3] == "length"

    async def test_chat_span_input_follows_the_request_contents(self) -> None:
        await create_google_adk_agents_handler(capture_content=True)(
            BASE_CONFIG, "hello"
        )
        plugin = _FakeRunner.last.plugins[0]
        span = MagicMock()
        span.attributes = {}
        span.set_attribute = lambda key, value: span.attributes.__setitem__(key, value)
        spans_mod.start_model_span.return_value = span
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(),
            llm_request=SimpleNamespace(
                contents=[
                    SimpleNamespace(
                        role="user", parts=[SimpleNamespace(text="earlier")]
                    ),
                    SimpleNamespace(role="model", parts=[SimpleNamespace(text="ack")]),
                    SimpleNamespace(role="user", parts=[SimpleNamespace(text="now")]),
                ]
            ),
        )
        messages = json.loads(span.attributes["gen_ai.input.messages"])
        contents = [json.dumps(message) for message in messages]
        assert any("earlier" in c for c in contents)
        assert any("ack" in c for c in contents)
        assert any("now" in c for c in contents)

    async def test_chat_span_input_keeps_tool_continuation_turns(self) -> None:
        await create_google_adk_agents_handler(capture_content=True)(
            BASE_CONFIG, "hello"
        )
        plugin = _FakeRunner.last.plugins[0]
        span = MagicMock()
        span.attributes = {}
        span.set_attribute = lambda key, value: span.attributes.__setitem__(key, value)
        spans_mod.start_model_span.return_value = span
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(),
            llm_request=SimpleNamespace(
                contents=[
                    SimpleNamespace(
                        role="user", parts=[SimpleNamespace(text="look up")]
                    ),
                    SimpleNamespace(
                        role="model",
                        parts=[
                            SimpleNamespace(
                                text=None,
                                function_call=SimpleNamespace(
                                    name="lookup", args={"q": "x"}, id="call-1"
                                ),
                                function_response=None,
                            )
                        ],
                    ),
                    SimpleNamespace(
                        role="user",
                        parts=[
                            SimpleNamespace(
                                text=None,
                                function_call=None,
                                function_response=SimpleNamespace(
                                    name="lookup", response={"ok": True}, id="call-1"
                                ),
                            )
                        ],
                    ),
                ]
            ),
        )
        messages = json.loads(span.attributes["gen_ai.input.messages"])
        assert len(messages) == 3
        assert messages[1]["role"] == "assistant"
        assert messages[1]["parts"][0]["type"] == "tool_call"
        assert messages[1]["parts"][0]["name"] == "lookup"
        assert messages[2]["role"] == "tool"
        assert messages[2]["parts"][0]["type"] == "tool_call_response"


class TestUsageAcrossTurns:
    async def test_usage_sums_every_non_partial_event(self) -> None:
        _FakeRunner.events = [
            _event("", usage=_usage(10, 2, 12), final=False),
            _event("chunk", partial=True, usage=_usage(99, 99, 198), final=False),
            _event("done", usage=_usage(15, 4, 19)),
        ]
        result = await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert result["output"] == "done"
        assert result["usage"] == {"input": 25, "output": 6, "total": 31}


class TestStreaming:
    async def test_stream_asks_adk_for_sse(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_config = MagicMock(side_effect=lambda **kw: SimpleNamespace(**kw))
        monkeypatch.setattr(handler_mod, "RunConfig", run_config)
        monkeypatch.setattr(handler_mod, "StreamingMode", SimpleNamespace(SSE="sse"))
        handler = create_google_adk_agents_handler()
        async for _ in await handler.stream(BASE_CONFIG, "hello"):
            pass
        passed = _FakeRunner.last.run_calls[0]["run_config"]
        assert passed.streaming_mode == "sse"

    async def test_root_span_ends_before_done(self) -> None:
        handler = create_google_adk_agents_handler()
        root = spans_mod.start_root_span.return_value
        seen_done = False
        async for event in await handler.stream(BASE_CONFIG, "hello"):
            if event["type"] == "done":
                seen_done = True
                spans_mod.finish_root_span.assert_called_once()
                root.end.assert_called()
        assert seen_done

    async def test_stream_cancellation_fails_the_root_without_abandoned(
        self,
    ) -> None:
        _FakeRunner.explode = asyncio.CancelledError()
        handler = create_google_adk_agents_handler()
        with pytest.raises(asyncio.CancelledError):
            async for _ in await handler.stream(BASE_CONFIG, "hello"):
                pass
        root = spans_mod.start_root_span.return_value
        keys = [call.args[0] for call in root.set_attribute.call_args_list]
        assert "launchdarkly.stream.abandoned" not in keys
        assert spans_mod.fail_span.called

    async def test_stream_yields_chunks_then_one_done(self) -> None:
        # Turn 1 streams partials then an aggregated final; turn 2 is final-only.
        _FakeRunner.events = [
            _event("pre-", partial=True, usage=_usage(99, 99, 198), final=False),
            _event("pre-tool", usage=_usage(4, 1, 5)),
            _event("post", usage=_usage(6, 3, 9)),
        ]
        handler = create_google_adk_agents_handler()
        events = [event async for event in await handler.stream(BASE_CONFIG, "hello")]
        assert [e for e in events if e["type"] == "chunk"] == [
            {"type": "chunk", "text": "pre-"},
            {"type": "chunk", "text": "post"},
        ]
        assert events[-1]["type"] == "done"
        assert events[-1]["output"] == "pre-post"
        assert events[-1]["usage"] == {"input": 10, "output": 4, "total": 14}
        assert sum(1 for event in events if event["type"] == "done") == 1

    async def test_streaming_ignores_output_format(self) -> None:
        config = {**BASE_CONFIG, "outputFormat": {"type": "object"}}
        handler = create_google_adk_agents_handler()
        async for _ in await handler.stream(config, "hello"):
            pass
        assert handler_mod.LlmAgent.call_args.kwargs.get("output_schema") is None

    async def test_early_close_abandons_tool_spans(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        abandoned: list[bool] = []
        plugin_cls = handler_mod.LaunchDarklyTelemetryPlugin

        class _SpyPlugin(plugin_cls):
            def abandon_open_spans(self, *args: Any, **kwargs: Any) -> None:
                abandoned.append(True)
                super().abandon_open_spans(*args, **kwargs)

        monkeypatch.setattr(handler_mod, "LaunchDarklyTelemetryPlugin", _SpyPlugin)
        _FakeRunner.events = [
            _event("part", partial=True, final=False),
            _event("answer"),
        ]
        handler = create_google_adk_agents_handler()
        generator = await handler.stream(BASE_CONFIG, "hello")
        first = await generator.__anext__()
        assert first == {"type": "chunk", "text": "part"}
        spans_mod.fail_span.reset_mock()
        await generator.aclose()
        assert abandoned == [True]
        spans_mod.fail_span.assert_not_called()
        root = spans_mod.start_root_span.return_value
        root.set_attribute.assert_any_call("launchdarkly.stream.abandoned", True)
        root.set_attribute.assert_any_call("launchdarkly.run.cancelled", True)
        root.set_attribute.assert_any_call("error.type", "cancelled")
        root.end.assert_called()


class _AdkLikeFunctionTool:
    """Real ADK's ``FunctionTool`` takes only the callable and builds its schema from it."""

    def __init__(self, func: Any) -> None:
        self.func = func
        self.signature = inspect.signature(func)


class TestToolSchemas:
    _SCHEMA: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
        "required": ["city"],
    }

    def test_schema_arguments_survive_adk_signature_filtering(self) -> None:
        def weather(args: dict[str, Any]) -> str:
            return f"{args['city']}/{args.get('units', 'c')}"

        tool = handler_mod.make_function_tool(
            _AdkLikeFunctionTool, weather, name="weather", parameters=self._SCHEMA
        )
        params = tool.signature.parameters
        assert set(params) == {"city", "units"}
        assert params["city"].default is inspect.Parameter.empty
        # ADK calls with keyword args; the adapter packs them into one dict for the handler.
        assert tool.func(city="Paris") == "Paris/c"

    def test_schema_becomes_the_declaration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        declaration = MagicMock()
        declaration.model_copy.return_value = "copied"
        genai = SimpleNamespace(FunctionDeclaration=MagicMock(return_value=declaration))
        monkeypatch.setattr(handler_mod, "genai_types", genai)
        tool = handler_mod.make_function_tool(
            _AdkLikeFunctionTool,
            lambda args: args,
            name="weather",
            description="forecast",
            parameters=self._SCHEMA,
        )
        assert tool._get_declaration() == "copied"
        genai.FunctionDeclaration.assert_called_once_with(
            name="weather", description="forecast", parameters_json_schema=self._SCHEMA
        )


class TestSessionSeeding:
    async def test_system_history_is_not_seeded(self) -> None:
        await create_google_adk_agents_handler()(
            BASE_CONFIG,
            "hello",
            history=[
                {"role": "system", "content": "secret"},
                {"role": "user", "content": "earlier"},
            ],
        )
        appended = _FakeRunner.last.session_service.append_event.await_args_list
        assert [_message_text(call.args[1].content) for call in appended] == ["earlier"]

    async def test_config_turns_are_seeded_before_history(self) -> None:
        config = {
            "model": {"name": "gemini-2.5-flash"},
            "provider": {"name": "Google"},
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi {{name}}"},
                {"role": "assistant", "content": "Hello."},
            ],
        }
        await create_google_adk_agents_handler()(
            config,
            "hello",
            variables={"name": "Ada"},
            history=[{"role": "user", "content": "earlier"}],
        )
        appended = _FakeRunner.last.session_service.append_event.await_args_list
        assert [
            (call.args[1].content.role, _message_text(call.args[1].content))
            for call in appended
        ] == [("user", "Hi Ada"), ("model", "Hello."), ("user", "earlier")]
        assert handler_mod.LlmAgent.call_args.kwargs["instruction"] == "Be brief."

    async def test_instructions_suppress_config_turns(self) -> None:
        config = {
            "model": {"name": "gemini-2.5-flash"},
            "provider": {"name": "Google"},
            "instructions": "Be brief.",
            "messages": [
                {"role": "user", "content": "Hi {{name}}"},
                {"role": "assistant", "content": "Hello."},
            ],
        }
        await create_google_adk_agents_handler()(
            config,
            "hello",
            variables={"name": "Ada"},
            history=[{"role": "user", "content": "earlier"}],
        )
        appended = _FakeRunner.last.session_service.append_event.await_args_list
        assert [_message_text(call.args[1].content) for call in appended] == ["earlier"]


# ---------------------------------------------------------------------------
# Exporter-based tests: real OTel spans, no mocking of fail_span/finish_*.
# These undo the autouse _adk_mocks' span patches so spans go through the
# real OTel pipeline into an InMemorySpanExporter.
# ---------------------------------------------------------------------------

# Stash the real span functions before the autouse fixture replaces them.
import launchdarkly_ai_google_adk_agents.spans as _real_spans_mod  # noqa: E402

_REAL_SPAN_FNS = {
    "start_root_span": _real_spans_mod.start_root_span,
    "start_model_span": _real_spans_mod.start_model_span,
    "start_tool_span": _real_spans_mod.start_tool_span,
    "finish_model_span": _real_spans_mod.finish_model_span,
    "finish_root_span": _real_spans_mod.finish_root_span,
    "fail_span": _real_spans_mod.fail_span,
    "succeed_span": _real_spans_mod.succeed_span,
    "abandon_open_spans": _real_spans_mod.abandon_open_spans,
}


@pytest.fixture
def _restore_real_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undoes the autouse mock patches so spans go through real OTel."""
    for name, fn in _REAL_SPAN_FNS.items():
        monkeypatch.setattr(spans_mod, name, fn)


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


def _tool_spans_exported(exporter: Any) -> dict[str, Any]:
    return {
        s.attributes.get("gen_ai.tool.name", s.name): s
        for s in exporter.get_finished_spans()
        if s.name.startswith("execute_tool")
    }


def _root_span_exported(exporter: Any) -> Any:
    return next(s for s in exporter.get_finished_spans() if s.name == "invoke_agent")


@pytest.mark.usefixtures("_restore_real_spans")
class TestExporterToolError:
    """Exporter-based: tool failure spans carry error.type=tool_error."""

    async def test_tool_error_on_failed_tool_callback(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, exporter = _exported_spans()
        with ctx:
            handler = create_google_adk_agents_handler(capture_content=True)
            await handler(BASE_CONFIG, "hello")
            plugin = _FakeRunner.last.plugins[0]
            await plugin.before_tool_callback(
                tool=SimpleNamespace(name="bad"),
                tool_args={"q": "x"},
                tool_context=SimpleNamespace(function_call_id="call-err"),
            )
            await plugin.on_tool_error_callback(
                tool=SimpleNamespace(name="bad"),
                tool_args={"q": "x"},
                tool_context=SimpleNamespace(function_call_id="call-err"),
                error=RuntimeError("tool broke"),
            )
        tools = _tool_spans_exported(exporter)
        bad = tools["bad"]
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"

    async def test_close_open_spans_marks_tools_with_tool_error(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, exporter = _exported_spans()
        with ctx:
            handler = create_google_adk_agents_handler(capture_content=True)
            await handler(BASE_CONFIG, "hello")
            plugin = _FakeRunner.last.plugins[0]
            await plugin.before_tool_callback(
                tool=SimpleNamespace(name="bad"),
                tool_args={"q": "x"},
                tool_context=SimpleNamespace(function_call_id="call-close"),
            )
            plugin.close_open_spans(RuntimeError("run failed"))
        tools = _tool_spans_exported(exporter)
        bad = tools["bad"]
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"

    async def test_ok_tool_has_no_error_type(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, exporter = _exported_spans()
        with ctx:
            handler = create_google_adk_agents_handler(capture_content=True)
            await handler(BASE_CONFIG, "hello")
            plugin = _FakeRunner.last.plugins[0]
            await plugin.before_tool_callback(
                tool=SimpleNamespace(name="good"),
                tool_args={"q": "x"},
                tool_context=SimpleNamespace(function_call_id="call-ok"),
            )
            await plugin.after_tool_callback(
                tool=SimpleNamespace(name="good"),
                tool_args={"q": "x"},
                tool_context=SimpleNamespace(function_call_id="call-ok"),
                result="fine",
            )
        tools = _tool_spans_exported(exporter)
        good = tools["good"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes


@pytest.mark.usefixtures("_restore_real_spans")
class TestExporterCancel:
    """Exporter-based: cancellation mid-tool marks tool as cancelled."""

    async def test_cancelled_tool_ends_cancelled_not_tool_error(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, exporter = _exported_spans()
        with ctx:
            handler = create_google_adk_agents_handler(capture_content=True)
            await handler(BASE_CONFIG, "hello")
            plugin = _FakeRunner.last.plugins[0]
            await plugin.before_tool_callback(
                tool=SimpleNamespace(name="bad"),
                tool_args={"q": "x"},
                tool_context=SimpleNamespace(function_call_id="call-cancel"),
            )
            plugin.close_open_spans(asyncio.CancelledError())
        tools = _tool_spans_exported(exporter)
        bad = tools["bad"]
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "cancelled"
        assert bad.attributes["launchdarkly.run.cancelled"] is True


@pytest.mark.usefixtures("_restore_real_spans")
class TestExporterStreamAbandoned:
    """Exporter-based: abandoned stream gets stream.abandoned and error.type cancelled."""

    async def test_early_close_marks_root_span_abandoned(self) -> None:
        from opentelemetry.trace import StatusCode

        _FakeRunner.events = [
            _event("partial", partial=True, final=False),
            _event("full answer"),
        ]
        ctx, exporter = _exported_spans()
        with ctx:
            handler = create_google_adk_agents_handler()
            gen = await handler.stream(BASE_CONFIG, "hello")
            first = await gen.__anext__()
            assert first["type"] == "chunk"
            await gen.aclose()
        root = _root_span_exported(exporter)
        assert root.status.status_code is StatusCode.ERROR
        assert root.attributes.get("launchdarkly.stream.abandoned") is True
        assert root.attributes.get("launchdarkly.run.cancelled") is True
        assert root.attributes.get("error.type") == "cancelled"


class _EventsThenBoom(_FakeRunner):
    """Yields events, then raises."""

    boom: ClassVar[BaseException | None] = None

    async def run_async(self, **kwargs: Any) -> Any:
        self.run_calls.append(kwargs)
        plugin = self.plugins[0] if self.plugins else None
        if plugin is not None and hasattr(plugin, "after_model_callback"):
            await plugin.before_model_callback(
                callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
            )
            response = SimpleNamespace(
                content=_FakeRunner.events[-1].content if _FakeRunner.events else None,
                usage_metadata=_usage(),
                partial=False,
            )
            result = plugin.after_model_callback(
                callback_context=SimpleNamespace(),
                llm_response=response,
            )
            if inspect.isawaitable(result):
                await result
        for event in _FakeRunner.events:
            yield event
        if _EventsThenBoom.boom is not None:
            raise _EventsThenBoom.boom


@pytest.mark.usefixtures("_restore_real_spans")
class TestExporterSpentUsage:
    """Exporter-based: failed runs write usage on the root span."""

    async def test_failed_run_writes_usage_on_root(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry.trace import StatusCode

        _FakeRunner.events = [
            _event("", usage=_usage(10, 5, 15), final=False),
        ]
        _EventsThenBoom.boom = RuntimeError("boom")
        monkeypatch.setattr(handler_mod, "InMemoryRunner", _EventsThenBoom)
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(RuntimeError, match="boom"):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        _EventsThenBoom.boom = None
        root = _root_span_exported(exporter)
        assert root.status.status_code is StatusCode.ERROR
        assert root.attributes.get("gen_ai.usage.input_tokens") == 10
        assert root.attributes.get("gen_ai.usage.output_tokens") == 5

    async def test_cancelled_run_writes_usage_on_root(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from opentelemetry.trace import StatusCode

        _FakeRunner.events = [
            _event("", usage=_usage(10, 5, 15), final=False),
        ]
        _EventsThenBoom.boom = asyncio.CancelledError()
        monkeypatch.setattr(handler_mod, "InMemoryRunner", _EventsThenBoom)
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(asyncio.CancelledError):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        _EventsThenBoom.boom = None
        root = _root_span_exported(exporter)
        assert root.status.status_code is StatusCode.ERROR
        assert root.attributes.get("gen_ai.usage.input_tokens") == 10
        assert root.attributes.get("gen_ai.usage.output_tokens") == 5


@pytest.mark.usefixtures("_restore_real_spans")
class TestExporterAdkErrorEvent:
    """Exporter-based: ADK error events (safety block, etc.) fail the run."""

    async def test_error_event_fails_blocking_run(self) -> None:
        from opentelemetry.trace import StatusCode

        error_event = SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="blocked")]),
            partial=False,
            usage_metadata=_usage(5, 0, 5),
            error_code="SAFETY",
            error_message="Content was blocked by safety settings",
        )
        error_event.is_final_response = lambda: True
        _FakeRunner.events = [error_event]
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(AdkErrorEvent, match="SAFETY"):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        root = _root_span_exported(exporter)
        assert root.status.status_code is StatusCode.ERROR

    async def test_error_event_fails_streaming_run(self) -> None:
        from opentelemetry.trace import StatusCode

        error_event = SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="blocked")]),
            partial=False,
            usage_metadata=_usage(5, 0, 5),
            error_code="SAFETY",
            error_message="Content was blocked by safety settings",
        )
        error_event.is_final_response = lambda: True
        _FakeRunner.events = [error_event]
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(AdkErrorEvent, match="SAFETY"):
            handler = create_google_adk_agents_handler()
            async for _ in await handler.stream(BASE_CONFIG, "hello"):
                pass
        root = _root_span_exported(exporter)
        assert root.status.status_code is StatusCode.ERROR

    async def test_error_event_not_raised_on_partial(self) -> None:
        """Partial events with error fields should not trigger failure."""
        partial_error = SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="partial")]),
            partial=True,
            usage_metadata=_usage(1, 0, 1),
            error_code="SAFETY",
            error_message="Content was blocked",
        )
        partial_error.is_final_response = lambda: False
        _FakeRunner.events = [partial_error, _event("final answer")]
        ctx, _exporter = _exported_spans()
        with ctx:
            result = await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert result["output"] == "final answer"


class TestChatSpanFailsOnErrorResponse:
    """The chat span must be failed, not OK, on an error response."""

    async def test_error_response_fails_the_chat_span(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        spans_mod.fail_span.reset_mock()
        spans_mod.finish_model_span.reset_mock()
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
        )
        model_span = spans_mod.start_model_span.return_value
        await plugin.after_model_callback(
            callback_context=SimpleNamespace(),
            llm_response=SimpleNamespace(
                content=SimpleNamespace(parts=[SimpleNamespace(text="blocked")]),
                usage_metadata=_usage(prompt=3, candidates=1),
                partial=False,
                error_code="SAFETY",
                error_message="Content was blocked",
                finish_reason="SAFETY",
            ),
        )
        spans_mod.fail_span.assert_called_once()
        assert spans_mod.fail_span.call_args.args[0] is model_span
        assert isinstance(spans_mod.fail_span.call_args.args[1], AdkErrorEvent)
        spans_mod.finish_model_span.assert_not_called()
        # Failed chat spans still record usage / finish reason.
        model_span.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 3)
        model_span.set_attribute.assert_any_call("gen_ai.usage.output_tokens", 1)

    async def test_no_error_fields_still_finishes_ok(self) -> None:
        await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        plugin = _FakeRunner.last.plugins[0]
        spans_mod.finish_model_span.reset_mock()
        spans_mod.fail_span.reset_mock()
        await plugin.before_model_callback(
            callback_context=SimpleNamespace(), llm_request=SimpleNamespace()
        )
        await plugin.after_model_callback(
            callback_context=SimpleNamespace(),
            llm_response=SimpleNamespace(
                content=SimpleNamespace(parts=[SimpleNamespace(text="ok")]),
                usage_metadata=_usage(),
                partial=False,
            ),
        )
        spans_mod.finish_model_span.assert_called_once()


class TestOriginalExceptionPreserved:
    """When ADK re-raises after yielding an error event,
    the original exception must propagate, not an AdkErrorEvent replacement."""

    async def test_adk_reraise_preserves_original_exception(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        error_event = SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="blocked")]),
            partial=False,
            usage_metadata=_usage(5, 0, 5),
            error_code="SAFETY",
            error_message="Content was blocked",
        )
        error_event.is_final_response = lambda: True

        class _ErrorThenRaise(_FakeRunner):
            async def run_async(self, **kwargs: Any) -> Any:
                self.run_calls.append(kwargs)
                yield error_event
                raise RuntimeError("original model error")

        monkeypatch.setattr(handler_mod, "InMemoryRunner", _ErrorThenRaise)
        with pytest.raises(RuntimeError, match="original model error"):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")

    async def test_error_event_without_reraise_surfaces_as_adk_error(self) -> None:
        """When ADK ends normally with error_code and no exception, AdkErrorEvent is raised."""
        error_event = SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text="blocked")]),
            partial=False,
            usage_metadata=_usage(5, 0, 5),
            error_code="SAFETY",
            error_message="Content was blocked",
        )
        error_event.is_final_response = lambda: True
        _FakeRunner.events = [error_event]
        with pytest.raises(AdkErrorEvent, match="SAFETY"):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")


class TestSpentUsageReported:
    """Removing ``_report_spent_usage`` from ``_run`` or ``_stream`` must fail a test."""

    async def test_run_reports_spent_usage(self) -> None:
        spent: list[Any] = []
        original = handler_mod._report_spent_usage

        def spy(*args: Any, **kwargs: Any) -> Any:
            spent.append(args)
            return original(*args, **kwargs)

        with patch.object(handler_mod, "_report_spent_usage", side_effect=spy):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert len(spent) == 1
        _variables, usage = spent[0]
        assert usage is not None

    async def test_stream_reports_spent_usage(self) -> None:
        spent: list[Any] = []
        original = handler_mod._report_spent_usage

        def spy(*args: Any, **kwargs: Any) -> Any:
            spent.append(args)
            return original(*args, **kwargs)

        with patch.object(handler_mod, "_report_spent_usage", side_effect=spy):
            handler = create_google_adk_agents_handler()
            async for _ in await handler.stream(BASE_CONFIG, "hello"):
                pass
        assert len(spent) == 1
        _variables, usage = spent[0]
        assert usage is not None

    async def test_failed_run_still_reports_spent_usage(self) -> None:
        spent: list[Any] = []
        original = handler_mod._report_spent_usage

        def spy(*args: Any, **kwargs: Any) -> Any:
            spent.append(args)
            return original(*args, **kwargs)

        _FakeRunner.explode = RuntimeError("boom")
        with (
            patch.object(handler_mod, "_report_spent_usage", side_effect=spy),
            pytest.raises(RuntimeError, match="boom"),
        ):
            await create_google_adk_agents_handler()(BASE_CONFIG, "hello")
        assert len(spent) == 1


class TestUnknownNativeToolWarning:
    """Removing the unknown-NativeTool warning must fail a test."""

    async def test_unknown_native_tool_logs_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from launchdarkly_ai_server import NATIVE_TOOL_KEY, NativeTool

        def stub() -> None:
            pass

        setattr(stub, NATIVE_TOOL_KEY, NativeTool("totally_unknown_tool"))
        monkeypatch.setattr(handler_mod, "_warned_native_keys", set())
        config = {
            **BASE_CONFIG,
            "tools": {
                "search": {
                    "name": "totally_unknown_tool",
                    "description": "web",
                    "parameters": {"type": "object"},
                }
            },
        }
        with patch.object(handler_mod.logger, "warning") as mock_warn:
            await create_google_adk_agents_handler()(
                config, "hello", {"totally_unknown_tool": stub}
            )
        mock_warn.assert_called_once()
        assert "totally_unknown_tool" in str(mock_warn.call_args)


class TestHandlerCalledWithoutArguments:
    """A tool the model calls with no arguments still gets one dict, like any other call."""

    def test_sync_handler_gets_an_empty_dict(self) -> None:
        seen: list[Any] = []

        def lookup(payload: dict[str, Any]) -> str:
            seen.append(payload)
            return "ok"

        assert handler_mod.adapt_handler(lookup, "lookup")() == "ok"
        assert seen == [{}]

    async def test_async_handler_gets_an_empty_dict(self) -> None:
        seen: list[Any] = []

        async def lookup(payload: dict[str, Any]) -> str:
            seen.append(payload)
            return "ok"

        assert await handler_mod.adapt_handler(lookup, "lookup")() == "ok"
        assert seen == [{}]

    def test_keyword_call_still_gets_the_dict_of_arguments(self) -> None:
        def lookup(payload: dict[str, Any]) -> Any:
            return payload

        assert handler_mod.adapt_handler(lookup, "lookup")(city="Paris") == {
            "city": "Paris"
        }


class TestZeroParameterHandler:
    """A handler that takes no argument is still called bare when the model sends none."""

    def test_sync_handler_without_parameters_runs(self) -> None:
        def lookup() -> str:
            return "ok"

        assert handler_mod.adapt_handler(lookup, "lookup")() == "ok"

    async def test_async_handler_without_parameters_runs(self) -> None:
        async def lookup() -> str:
            return "ok"

        assert await handler_mod.adapt_handler(lookup, "lookup")() == "ok"

    def test_handler_with_only_keyword_collection_runs_bare(self) -> None:
        def lookup(**extra: Any) -> Any:
            return extra

        assert handler_mod.adapt_handler(lookup, "lookup")() == {}

    def test_handler_with_a_varargs_parameter_gets_the_empty_dict(self) -> None:
        def lookup(*payload: Any) -> Any:
            return payload

        assert handler_mod.adapt_handler(lookup, "lookup")() == ({},)

    def test_callable_whose_signature_cannot_be_read_is_called_bare(self) -> None:
        def lookup() -> str:
            return "ok"

        lookup.__signature__ = "unreadable"  # type: ignore[attr-defined]
        with pytest.raises((TypeError, ValueError)):
            inspect.signature(lookup)
        assert handler_mod.adapt_handler(lookup, "lookup")() == "ok"

    def test_callable_object_with_a_parameter_gets_the_empty_dict(self) -> None:
        class Lookup:
            def __call__(self, payload: Any) -> Any:
                return payload

        assert handler_mod.adapt_handler(Lookup(), "lookup")() == {}
