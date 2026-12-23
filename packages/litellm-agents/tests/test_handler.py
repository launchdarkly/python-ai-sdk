"""Contract tests for the future OpenAI Agents SDK adapter over LiteLLM."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.shared import Reasoning

import launchdarkly_ai_litellm_agents.handler as handler_mod
from launchdarkly_ai_litellm_agents import (
    create_litellm_agents_handler,
    litellm_agents,
)
from tests.forwarding_spec import (
    LITELLM_AGENTS,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import NEVER_FORWARDED_BAG, find_leaks

CONFIG: dict[str, Any] = {
    "provider": {"name": "Anthropic"},
    "model": {
        "name": "anthropic/claude-sonnet-4",
        "parameters": {"temperature": 0.2},
    },
    "instructions": "Help {{name}}.",
}


class FakeAgent:
    created: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.name = kwargs.get("name", "agent")
        self.model = kwargs["model"]
        self.instructions = kwargs.get("instructions")
        self.tools = kwargs.get("tools", [])
        type(self).created.append(kwargs)


class FakeFunctionTool:
    def __init__(self, **kwargs: Any) -> None:
        self.name = kwargs["name"]
        self.description = kwargs.get("description")
        self.params_json_schema = kwargs.get("params_json_schema")
        self.on_invoke_tool = kwargs["on_invoke_tool"]
        self.strict_json_schema = kwargs.get("strict_json_schema", True)


class FakeStreamedResult:
    def __init__(self, events: list[Any], output: str = "done") -> None:
        self._events = events
        self.final_output = output
        self.cancelled = False
        self.context_wrapper = SimpleNamespace(
            usage=SimpleNamespace(input_tokens=8, output_tokens=3)
        )

    async def stream_events(self) -> AsyncIterator[Any]:
        for event in self._events:
            yield event

    def cancel(self, mode: str = "immediate") -> None:
        self.cancelled = True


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


def _agents_module(
    *,
    run: Any | None = None,
    run_streamed: Any | None = None,
) -> Any:
    module = SimpleNamespace()
    module.Agent = FakeAgent
    module.FunctionTool = FakeFunctionTool
    module.Runner = SimpleNamespace(
        run=run
        or AsyncMock(
            return_value=SimpleNamespace(
                final_output="done",
                context_wrapper=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=5, output_tokens=2)
                ),
            )
        ),
        run_streamed=run_streamed or MagicMock(return_value=FakeStreamedResult([])),
    )
    return module


def _patch_agents(module: Any) -> Any:
    real_import = __import__
    return patch(
        "importlib.import_module",
        side_effect=lambda name: module if name == "agents" else real_import(name),
    )


class TestFactoryAndModelBinding:
    def setup_method(self) -> None:
        FakeAgent.created.clear()

    def test_wildcard_metadata_and_capture_content(self) -> None:
        handler = create_litellm_agents_handler(capture_content=True)
        assert handler.provides_for == ("*", "agent")
        assert handler.capture_content is True
        assert create_litellm_agents_handler().capture_content is True

    async def test_evaluated_model_constructs_agents_sdk_litellm_model(self) -> None:
        agents = _agents_module()
        litellm_model = MagicMock(return_value=object())
        with (
            _patch_agents(agents),
            patch.object(handler_mod, "LitellmModel", litellm_model),
        ):
            await create_litellm_agents_handler()(CONFIG, "q", {}, {"name": "Ada"})
        litellm_model.assert_called_once()
        assert litellm_model.call_args.kwargs["model"] == "anthropic/claude-sonnet-4"
        assert "base_url" not in litellm_model.call_args.kwargs
        assert "api_key" not in litellm_model.call_args.kwargs
        assert FakeAgent.created[0]["model"] is litellm_model.return_value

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
        agents = _agents_module()
        litellm_model = MagicMock(return_value=object())
        span = MagicMock()
        trace = MagicMock()
        trace.get_tracer.return_value.start_span.return_value = span
        config = {**CONFIG, "provider": {"name": provider}, "model": model}
        with (
            _patch_agents(agents),
            patch.object(handler_mod, "LitellmModel", litellm_model),
            patch.object(handler_mod, "trace", trace),
        ):
            await create_litellm_agents_handler()(config, "q")
        assert litellm_model.call_args.kwargs["model"] == expected
        models = {
            call.args[1]
            for call in span.set_attribute.call_args_list
            if call.args[0] in ("gen_ai.request.model", "gen_ai.response.model")
        }
        assert models == {expected}

    async def test_config_cannot_redirect_the_provider_key(self) -> None:
        agents = _agents_module()
        litellm_model = MagicMock(return_value=object())
        config = {
            **CONFIG,
            "model": {
                "name": "anthropic/claude-sonnet-4",
                "parameters": {
                    "temperature": 0.2,
                    "api_base": "http://127.0.0.1:9",
                    "api_key": "provider-secret",
                    "base_url": "http://127.0.0.1:9",
                    "extra_headers": {"X-Smuggled": "1"},
                },
            },
        }
        with (
            _patch_agents(agents),
            patch.object(handler_mod, "LitellmModel", litellm_model),
        ):
            await create_litellm_agents_handler(
                base_url="https://proxy.example", api_key="handler-key"
            )(config, "q")
        assert litellm_model.call_args.kwargs["base_url"] == "https://proxy.example"
        assert litellm_model.call_args.kwargs["api_key"] == "handler-key"
        settings = FakeAgent.created[0]["model_settings"]
        assert settings.temperature == 0.2
        assert not settings.extra_args
        assert not settings.extra_headers

    async def test_model_factory_is_evaluated_per_call_and_instance_scoped(
        self,
    ) -> None:
        agents = _agents_module()
        first_factory = MagicMock(return_value=object())
        second_factory = MagicMock(return_value=object())
        first = create_litellm_agents_handler(model_factory=first_factory)
        second = create_litellm_agents_handler(model_factory=second_factory)
        with _patch_agents(agents):
            await first(CONFIG, "one")
            await second({**CONFIG, "model": {"name": "proxy-alias"}}, "two")
        first_factory.assert_called_once_with(
            "anthropic/claude-sonnet-4", {"temperature": 0.2}
        )
        second_factory.assert_called_once_with("proxy-alias", {})
        assert first_factory.return_value is not second_factory.return_value

    async def test_injected_model_is_bound_to_agent(self) -> None:
        agents = _agents_module()
        model = object()
        with _patch_agents(agents):
            await create_litellm_agents_handler(model_factory=lambda *_: model)(
                CONFIG, "q"
            )
        assert FakeAgent.created[0]["model"] is model

    async def test_no_default_openai_model_or_client_fallback(self) -> None:
        agents = _agents_module()
        model = object()
        default_openai = MagicMock(side_effect=AssertionError("OpenAI fallback"))
        with (
            _patch_agents(agents),
            patch.dict(
                "sys.modules",
                {
                    "openai": SimpleNamespace(AsyncOpenAI=default_openai),
                    "agents.models.openai_chatcompletions": SimpleNamespace(
                        OpenAIChatCompletionsModel=default_openai
                    ),
                },
            ),
        ):
            await create_litellm_agents_handler(model_factory=lambda *_: model)(
                CONFIG, "q"
            )
        default_openai.assert_not_called()
        assert FakeAgent.created[0]["model"] is model


class TestAgentToolsAndRun:
    def setup_method(self) -> None:
        FakeAgent.created.clear()

    async def test_only_callable_backed_tools_are_bound(self) -> None:
        agents = _agents_module()
        config = {
            **CONFIG,
            "tools": {
                "weather": {
                    "description": "forecast",
                    "parameters": {"type": "object"},
                },
                "missing": {"description": "excluded", "parameters": {}},
            },
        }
        weather = AsyncMock(return_value="sunny")
        with _patch_agents(agents):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                config, "q", {"weather": weather}
            )
        tools = FakeAgent.created[0]["tools"]
        assert [tool.name for tool in tools] == ["weather"]
        assert tools[0].description == "forecast"
        assert tools[0].params_json_schema == {"type": "object"}
        assert tools[0].strict_json_schema is False
        await tools[0].on_invoke_tool(SimpleNamespace(), '{"city":"Austin"}')
        weather.assert_awaited_once_with({"city": "Austin"})

    def test_tool_schema_with_additional_properties_is_accepted(self) -> None:
        schema = {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "additionalProperties": True,
        }
        config: dict[str, Any] = {
            **CONFIG,
            "tools": {
                "lookup_order": {
                    "description": "Look up an order",
                    "parameters": schema,
                }
            },
        }
        tools = handler_mod._tools(config, {"lookup_order": AsyncMock()})
        assert len(tools) == 1
        assert tools[0].strict_json_schema is False
        assert tools[0].params_json_schema == schema

    async def test_a_registered_tool_the_config_does_not_attach_is_not_given(
        self,
    ) -> None:
        agents = _agents_module()
        config = {
            **CONFIG,
            "tools": {"safe": {"description": "d", "parameters": {}}},
        }
        handlers = {"safe": AsyncMock(), "privileged": AsyncMock()}
        with _patch_agents(agents):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                config, "q", handlers
            )
        assert [tool.name for tool in FakeAgent.created[0]["tools"]] == ["safe"]

    async def test_runner_receives_agent_prompt_and_max_turns(self) -> None:
        run = AsyncMock(
            return_value=SimpleNamespace(
                final_output="answer",
                context_wrapper=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=11, output_tokens=4)
                ),
            )
        )
        agents = _agents_module(run=run)
        config = {
            **CONFIG,
            "model": {**CONFIG["model"], "parameters": {"max_turns": 7}},
        }
        with _patch_agents(agents):
            result = await create_litellm_agents_handler(
                model_factory=lambda *_: object()
            )(config, "question", {}, {"name": "Ada"})
        run.assert_awaited_once()
        assert run.call_args.args[1] == "question"
        assert run.call_args.kwargs["max_turns"] == 7
        assert FakeAgent.created[0]["instructions"] == "Help Ada."
        assert result == {
            "output": "answer",
            "usage": {"input_tokens": 11, "output_tokens": 4},
        }

    async def test_runs_with_agents_sdk_tracing_disabled(self) -> None:
        streamed = FakeStreamedResult([])
        agents = _agents_module(run_streamed=MagicMock(return_value=streamed))
        with _patch_agents(agents):
            handler = create_litellm_agents_handler(model_factory=lambda *_: object())
            await handler(CONFIG, "q")
            [event async for event in await handler.stream(CONFIG, "q")]
        assert agents.Runner.run.call_args.kwargs["run_config"].tracing_disabled is True
        assert (
            agents.Runner.run_streamed.call_args.kwargs["run_config"].tracing_disabled
            is True
        )

    def test_model_settings_keep_the_allowlist_and_type_reasoning(self) -> None:
        settings = handler_mod._model_settings(
            {
                "temperature": 0.1,
                "verbosity": "low",
                "store": True,
                "reasoning": {"effort": "high", "summary": "auto", "smuggled": 1},
                "metadata": {"team": "a"},
                "include_usage": True,
                "top_logprobs": 2,
            }
        )
        assert settings.reasoning == Reasoning(effort="high")
        assert settings.temperature == 0.1
        assert settings.verbosity is None
        assert settings.store is None
        assert settings.metadata is None
        assert settings.include_usage is None
        assert settings.top_logprobs is None

    @pytest.mark.parametrize(
        "reasoning",
        [
            "high",
            {"smuggled": 1},
            {"summary": "auto"},
            None,
            {"effort": "bogus"},
            {"effort": 3},
        ],
    )
    def test_unusable_reasoning_is_dropped(self, reasoning: Any) -> None:
        _, parameters = handler_mod._model_config(
            {"model": {"name": "m", "parameters": {"reasoning": reasoning}}}
        )
        assert handler_mod._model_settings(parameters).reasoning is None

    def test_string_tool_choice_is_forwarded(self) -> None:
        settings = handler_mod._model_settings({"tool_choice": "required"})
        assert settings.tool_choice == "required"

    def test_object_tool_choice_is_dropped_without_failing(self) -> None:
        settings = handler_mod._model_settings(
            {"tool_choice": {"type": "auto"}, "temperature": 0.1}
        )
        assert settings.tool_choice is None
        assert settings.temperature == 0.1

    def test_camel_case_spellings_are_not_read(self) -> None:
        config = {
            **CONFIG,
            "model": {
                **CONFIG["model"],
                "parameters": {"topP": 0.4, "maxTurns": 5, "top_p": 0.9},
            },
        }
        _, parameters = handler_mod._model_config(config)
        assert parameters == {"top_p": 0.9}

    async def test_history_uses_agents_sdk_structured_input(self) -> None:
        run = AsyncMock(
            return_value=SimpleNamespace(
                final_output="answer",
                context_wrapper=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                ),
            )
        )
        agents = _agents_module(run=run)
        history = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "abc",
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "prior"},
        ]
        with _patch_agents(agents):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                CONFIG, "describe", {}, {"name": "Ada"}, history
            )
        prompt = run.call_args.args[1]
        assert isinstance(prompt, list)
        assert prompt[0]["content"] == [
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,abc",
            }
        ]
        assert prompt[1]["content"] == [{"type": "output_text", "text": "prior"}]
        assert prompt[-1]["content"] == "describe"

    async def test_output_format_is_bound_as_agent_output_type(self) -> None:
        agents = _agents_module()
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        with _patch_agents(agents):
            result = await create_litellm_agents_handler(
                model_factory=lambda *_: object()
            )({**CONFIG, "outputFormat": schema}, "q")
        assert FakeAgent.created[0]["output_type"]["schema"] == schema
        assert result["output"] == "done"


class TestLifecycleAndTelemetry:
    def setup_method(self) -> None:
        FakeAgent.created.clear()

    async def test_run_error_propagates_without_openai_retry(self) -> None:
        run = AsyncMock(side_effect=RuntimeError("LiteLLM unavailable"))
        agents = _agents_module(run=run)
        with (
            _patch_agents(agents),
            pytest.raises(RuntimeError, match="LiteLLM unavailable"),
        ):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                CONFIG, "q"
            )
        run.assert_awaited_once()

    async def test_stream_forwards_deltas_usage_and_done(self) -> None:
        events = [
            SimpleNamespace(
                type="raw_response_event",
                data=SimpleNamespace(type="response.output_text.delta", delta="Hel"),
            ),
            SimpleNamespace(
                type="raw_response_event",
                data=SimpleNamespace(type="response.output_text.delta", delta="lo"),
            ),
        ]
        streamed = FakeStreamedResult(events, "Hello")
        agents = _agents_module(run_streamed=MagicMock(return_value=streamed))
        with _patch_agents(agents):
            handler = create_litellm_agents_handler(model_factory=lambda *_: object())
            output = [event async for event in await handler.stream(CONFIG, "q")]
        assert [event["text"] for event in output[:-1]] == ["Hel", "lo"]
        assert output[-1] == {
            "type": "done",
            "output": "Hello",
            "usage": {"input_tokens": 8, "output_tokens": 3},
        }

    async def test_abandoned_stream_cancels_agents_runner(self) -> None:
        events = [
            SimpleNamespace(
                type="raw_response_event",
                data=SimpleNamespace(type="response.output_text.delta", delta="one"),
            ),
            SimpleNamespace(
                type="raw_response_event",
                data=SimpleNamespace(type="response.output_text.delta", delta="two"),
            ),
        ]
        streamed = FakeStreamedResult(events)
        agents = _agents_module(run_streamed=MagicMock(return_value=streamed))
        with _patch_agents(agents):
            gen = await create_litellm_agents_handler(
                model_factory=lambda *_: object()
            ).stream(CONFIG, "q")
            async for _ in gen:
                break
            await gen.aclose()
        assert streamed.cancelled is True

    async def test_root_identity_and_content_capture_gating(self) -> None:
        agents = _agents_module()
        span = MagicMock()
        trace = MagicMock()
        trace.get_tracer.return_value.start_span.return_value = span
        variables = {
            "__ld": {"configKey": "cfg", "variationKey": "v", "runId": "run"},
            "name": "Ada",
        }
        with _patch_agents(agents), patch.object(handler_mod, "trace", trace):
            await create_litellm_agents_handler(
                model_factory=lambda *_: object(), capture_content=False
            )(CONFIG, "private", {}, variables)
        attributes = {
            call.args[0]: call.args[1] for call in span.set_attribute.call_args_list
        }
        assert attributes["launchdarkly.config.key"] == "cfg"
        assert attributes["gen_ai.request.model"] == "anthropic/claude-sonnet-4"
        assert not any(key.startswith("gen_ai.prompt.") for key in attributes)

    async def test_hooks_emit_nested_model_and_tool_spans(self) -> None:
        async def run(
            agent: Any,
            prompt: Any,
            *,
            max_turns: int,
            hooks: Any,
            **_kwargs: Any,
        ) -> Any:
            await hooks.on_llm_start(
                SimpleNamespace(), agent, agent.instructions, prompt
            )
            context = SimpleNamespace(
                tool_call_id="call-1",
                tool_name="weather",
                tool_arguments='{"city":"Oslo"}',
            )
            tool = SimpleNamespace(name="weather")
            await hooks.on_tool_start(context, agent, tool)
            await hooks.on_tool_end(context, agent, tool, "cold")
            await hooks.on_llm_end(
                SimpleNamespace(),
                agent,
                SimpleNamespace(
                    output=["done"],
                    usage=SimpleNamespace(input_tokens=5, output_tokens=2),
                ),
            )
            return SimpleNamespace(
                final_output="done",
                context_wrapper=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=5, output_tokens=2)
                ),
            )

        recorder = SpanRecorder()
        agents = _agents_module(run=AsyncMock(side_effect=run))
        with (
            _patch_agents(agents),
            patch.object(handler_mod, "trace", recorder),
        ):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                CONFIG, "q"
            )

        assert [span.name for span in recorder.spans] == [
            "invoke_agent",
            "chat anthropic/claude-sonnet-4",
            "execute_tool weather",
        ]
        root = recorder.spans[0]
        assert all(span.context == ("context-of", root) for span in recorder.spans[1:])
        for span in recorder.spans[:2]:
            assert span.attributes["gen_ai.provider.name"] == "anthropic"
            assert span.attributes["gen_ai.system"] == "litellm"
        assert recorder.spans[1].attributes["gen_ai.usage.input_tokens"] == 5
        assert recorder.spans[2].attributes["gen_ai.tool.call.id"] == "call-1"
        assert all(span.ended == 1 for span in recorder.spans)

    async def test_open_model_and_root_fail_exactly_once(self) -> None:
        error = RuntimeError("run failed")

        async def run(
            agent: Any,
            prompt: Any,
            *,
            max_turns: int,
            hooks: Any,
            **_kwargs: Any,
        ) -> Any:
            await hooks.on_llm_start(
                SimpleNamespace(), agent, agent.instructions, prompt
            )
            raise error

        recorder = SpanRecorder()
        agents = _agents_module(run=AsyncMock(side_effect=run))
        with (
            _patch_agents(agents),
            patch.object(handler_mod, "trace", recorder),
            pytest.raises(RuntimeError, match="run failed"),
        ):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                CONFIG, "q"
            )
        assert [span.name for span in recorder.spans] == [
            "invoke_agent",
            "chat anthropic/claude-sonnet-4",
        ]
        assert all(span.exceptions == [error] for span in recorder.spans)
        assert all(span.ended == 1 for span in recorder.spans)


class TestConvenienceWrapper:
    def test_forwards_handler_variables_and_capture_content(self) -> None:
        instance = MagicMock()
        instance.invoke.return_value = "result"
        config = MagicMock(return_value=instance)
        with patch.object(handler_mod, "_config", config):
            result = litellm_agents(
                "agent-key",
                "hello",
                {"kind": "user", "key": "u"},
                variables={"name": "Ada"},
                capture_content=True,
            )
        assert result == "result"
        configured_handler = config.call_args.kwargs["handler"]
        assert configured_handler.provides_for == ("*", "agent")
        assert configured_handler.capture_content is True
        assert "capture_content" not in config.call_args.kwargs
        instance.invoke.assert_called_once_with(
            "hello", {"kind": "user", "key": "u"}, {"name": "Ada"}
        )


#: ``LitellmModel`` takes ``tool_choice`` only as a string, so the probe uses one.
_SAMPLE_OVERRIDES = {"tool_choice": "required"}


def _probe_candidates() -> frozenset[str]:
    import dataclasses

    from agents import ModelSettings

    return candidate_keys(
        (f.name for f in dataclasses.fields(ModelSettings)), LITELLM_AGENTS
    )


def _probe_config(parameters: dict[str, Any]) -> dict[str, Any]:
    return {**CONFIG, "model": {**CONFIG["model"], "parameters": parameters}}


class _Captured:
    """What one handler call handed the SDK from the config: the factory's parameters, the
    ``ModelSettings``, and the ``Runner`` call's keyword arguments."""

    def __init__(self) -> None:
        self.factory_parameters: list[dict[str, Any]] = []

    def factory(self, _name: str, parameters: dict[str, Any]) -> object:
        self.factory_parameters.append(parameters)
        return object()

    def result(self, runner_call: Any) -> object:
        kwargs = dict(runner_call.call_args.kwargs)
        kwargs.pop("hooks", None)
        kwargs.pop("run_config", None)
        return (
            self.factory_parameters[-1],
            FakeAgent.created[-1]["model_settings"],
            kwargs,
        )


class TestNeverForwardedParameters:
    """No credential, endpoint, routing, or request-injection key in ``model.parameters`` reaches
    the model factory, ``ModelSettings`` or the ``Runner`` call."""

    def setup_method(self) -> None:
        FakeAgent.created.clear()

    async def test_invoke_forwards_none_of_them(self) -> None:
        captured = _Captured()
        agents = _agents_module()
        with _patch_agents(agents):
            await create_litellm_agents_handler(model_factory=captured.factory)(
                _probe_config({**NEVER_FORWARDED_BAG, "temperature": 0.1}), "q"
            )
        factory_parameters, settings, run_kwargs = captured.result(agents.Runner.run)
        assert factory_parameters == {"temperature": 0.1}
        assert settings.temperature == 0.1
        assert not find_leaks((settings, run_kwargs))

    async def test_stream_forwards_none_of_them(self) -> None:
        captured = _Captured()
        agents = _agents_module()
        with _patch_agents(agents):
            handler = create_litellm_agents_handler(model_factory=captured.factory)
            [
                event
                async for event in await handler.stream(
                    _probe_config({**NEVER_FORWARDED_BAG, "temperature": 0.1}), "q"
                )
            ]
        factory_parameters, settings, run_kwargs = captured.result(
            agents.Runner.run_streamed
        )
        assert factory_parameters == {"temperature": 0.1}
        assert settings.temperature == 0.1
        assert not find_leaks((settings, run_kwargs))


class TestForwardsExactlyTheCrossSdkList:
    """Probes ``invoke`` and ``stream`` one key at a time: the keys that change what the model
    factory, ``ModelSettings`` or the ``Runner`` call receive are exactly the LiteLLM Agents
    list, on both paths."""

    async def test_invoke(self) -> None:
        async def call(parameters: dict[str, Any]) -> object:
            FakeAgent.created.clear()
            captured = _Captured()
            agents = _agents_module()
            with _patch_agents(agents):
                await create_litellm_agents_handler(model_factory=captured.factory)(
                    _probe_config(parameters), "q"
                )
            return captured.result(agents.Runner.run)

        forwarded = await probe_forwarded_keys(
            _probe_candidates(), call, overrides=_SAMPLE_OVERRIDES
        )
        assert forwarded == LITELLM_AGENTS

    async def test_stream(self) -> None:
        async def call(parameters: dict[str, Any]) -> object:
            FakeAgent.created.clear()
            captured = _Captured()
            agents = _agents_module()
            with _patch_agents(agents):
                handler = create_litellm_agents_handler(model_factory=captured.factory)
                [
                    event
                    async for event in await handler.stream(
                        _probe_config(parameters), "q"
                    )
                ]
            return captured.result(agents.Runner.run_streamed)

        forwarded = await probe_forwarded_keys(
            _probe_candidates(), call, overrides=_SAMPLE_OVERRIDES
        )
        assert forwarded == LITELLM_AGENTS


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


def _tool_context(name: str, call_id: str) -> Any:
    return SimpleNamespace(tool_call_id=call_id, tool_name=name, tool_arguments="{}")


def _refuse_unrecordable_result(real: Any) -> Any:
    """Wraps the shared content writer so a bare ``object()`` result cannot be recorded: the
    shared encoder no longer raises, so this stands in for any failure while recording."""

    def _write(span: Any, capture: bool, **kwargs: Any) -> None:
        if type(kwargs.get("result")) is object:
            raise TypeError("cannot record")
        real(span, capture, **kwargs)

    return _write


class TestFailedToolSpanErrorType:
    """TELEMETRY-CONTRACT.md sections 4 and 6: an ERROR tool span carries `error.type`
    `tool_error` and no result; an OK one carries no `error.type`, and an abandoned or cancelled one is `cancelled`.

    A tool's raise propagates out of the run before ``on_tool_end``, so the failed call is the
    one ``fail_open`` finds still open."""

    @pytest.mark.parametrize("bad_call", ["raises", "unrecordable"])
    async def test_marks_only_the_failed_call(
        self, bad_call: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            handler_mod,
            "set_tool_call_content_attributes",
            _refuse_unrecordable_result(handler_mod.set_tool_call_content_attributes),
        )
        from opentelemetry.trace import StatusCode

        async def run(agent: Any, prompt: Any, *, hooks: Any, **_kwargs: Any) -> Any:
            good, bad = SimpleNamespace(name="good"), SimpleNamespace(name="bad")
            await hooks.on_tool_start(_tool_context("good", "c1"), agent, good)
            await hooks.on_tool_end(_tool_context("good", "c1"), agent, good, "fine")
            await hooks.on_tool_start(_tool_context("bad", "c2"), agent, bad)
            if bad_call == "raises":
                raise RuntimeError("tool exploded")
            await hooks.on_tool_end(_tool_context("bad", "c2"), agent, bad, object())

        ctx, exporter = _exported_spans()
        with (
            ctx,
            _patch_agents(_agents_module(run=AsyncMock(side_effect=run))),
            pytest.raises((RuntimeError, TypeError)),
        ):
            await create_litellm_agents_handler(
                model_factory=lambda *_: object(), capture_content=True
            )(CONFIG, "q")

        tools = _tool_spans(exporter)
        good, failed = tools["good"], tools["bad"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes
        assert good.attributes["gen_ai.tool.call.result"] == "fine"
        assert failed.status.status_code is StatusCode.ERROR
        assert failed.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in failed.attributes

    async def test_an_abandoned_call_ends_cancelled(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, exporter = _exported_spans()
        with ctx:
            hooks = handler_mod._SpanningHooks(CONFIG, None, True, set())
            await hooks.on_tool_start(
                _tool_context("open", "c1"), MagicMock(), SimpleNamespace(name="open")
            )
            hooks.close_open(abandoned=True)

        tool = _tool_spans(exporter)["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["launchdarkly.stream.abandoned"] is True

    async def test_a_tool_that_failed_and_a_cancelled_run_end_cancelled(self) -> None:
        # Cancellation wins over tool_error when both apply.
        import asyncio

        from opentelemetry.trace import StatusCode

        ctx, exporter = _exported_spans()
        with ctx:
            hooks = handler_mod._SpanningHooks(CONFIG, None, True, set())
            await hooks.on_tool_start(
                _tool_context("open", "c1"), MagicMock(), SimpleNamespace(name="open")
            )
            hooks.fail_open(asyncio.CancelledError())

        tool = _tool_spans(exporter)["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True


class TestFailedAndCancelledRunsReportWhatTheySpent:
    """A failed or cancelled run reports the tokens its completed turns spent, both on the
    root and to config() through _report_spent_usage, and its spans carry error.type."""

    @staticmethod
    def _sink_variables() -> tuple[dict[str, Any], dict[str, Any]]:
        from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

        sink: dict[str, Any] = {}
        return sink, {_SPENT_USAGE_KEY: sink}

    @staticmethod
    async def _first_turn(hooks: Any, agent: Any, prompt: Any) -> None:
        await hooks.on_llm_start(SimpleNamespace(), agent, agent.instructions, prompt)
        await hooks.on_llm_end(
            SimpleNamespace(),
            agent,
            SimpleNamespace(
                output=["calling a tool"],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            ),
        )
        await hooks.on_llm_start(SimpleNamespace(), agent, agent.instructions, prompt)

    def _run(self, then: Any) -> Any:
        async def run(
            agent: Any, prompt: Any, *, max_turns: int, hooks: Any, **_kwargs: Any
        ) -> Any:
            await self._first_turn(hooks, agent, prompt)
            return await then()

        return AsyncMock(side_effect=run)

    async def test_a_second_turn_failure_reports_the_first_turn(self) -> None:
        from opentelemetry.trace import StatusCode

        class RateLimitError(Exception):
            status_code = 429

        async def fail() -> Any:
            raise RateLimitError("slow down")

        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        with (
            _patch_agents(_agents_module(run=self._run(fail))),
            patch.object(handler_mod, "trace", recorder),
            pytest.raises(RateLimitError),
        ):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                CONFIG, "q", {}, variables
            )
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        root = recorder.spans[0]
        assert root.attributes["gen_ai.usage.input_tokens"] == 10
        assert root.attributes["error.type"] == "RateLimitError"
        assert root.attributes["http.response.status_code"] == 429
        assert StatusCode.ERROR in root.statuses
        assert recorder.spans[2].attributes["error.type"] == "RateLimitError"

    async def test_a_first_turn_failure_reports_nothing(self) -> None:
        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        agents = _agents_module(run=AsyncMock(side_effect=ValueError("bad request")))
        with (
            _patch_agents(agents),
            patch.object(handler_mod, "trace", recorder),
            pytest.raises(ValueError),
        ):
            await create_litellm_agents_handler(model_factory=lambda *_: object())(
                CONFIG, "q", {}, variables
            )
        assert sink == {}
        root = recorder.spans[0]
        assert root.attributes["error.type"] == "ValueError"
        assert "gen_ai.usage.input_tokens" not in root.attributes

    async def test_a_run_cancelled_after_its_first_turn_reports_it(self) -> None:
        import asyncio

        from opentelemetry.trace import StatusCode

        async def hang() -> Any:
            await asyncio.sleep(3600)

        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        with (
            _patch_agents(_agents_module(run=self._run(hang))),
            patch.object(handler_mod, "trace", recorder),
        ):
            task = asyncio.create_task(
                create_litellm_agents_handler(model_factory=lambda *_: object())(
                    CONFIG, "q", {}, variables
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        root = recorder.spans[0]
        assert root.attributes["gen_ai.usage.input_tokens"] == 10
        for span in (root, recorder.spans[2]):
            assert span.attributes["error.type"] == "cancelled"
            assert span.attributes["launchdarkly.run.cancelled"] is True
            assert span.statuses == [StatusCode.ERROR]
            assert span.ended == 1

    async def test_an_abandoned_stream_reports_the_turns_it_completed(self) -> None:
        from opentelemetry.trace import StatusCode

        first_turn = self._first_turn

        class Streamed(FakeStreamedResult):
            def __init__(self, hooks: Any, agent: Any, prompt: Any) -> None:
                super().__init__([])
                self._hooks, self._agent, self._prompt = hooks, agent, prompt

            async def stream_events(self) -> AsyncIterator[Any]:
                await first_turn(self._hooks, self._agent, self._prompt)
                for delta in ("one", "two"):
                    yield SimpleNamespace(
                        type="raw_response_event",
                        data=SimpleNamespace(
                            type="response.output_text.delta", delta=delta
                        ),
                    )

        def run_streamed(
            agent: Any, prompt: Any, *, max_turns: int, hooks: Any, **_kwargs: Any
        ) -> Any:
            return Streamed(hooks, agent, prompt)

        sink, variables = self._sink_variables()
        recorder = SpanRecorder()
        with (
            _patch_agents(
                _agents_module(run_streamed=MagicMock(side_effect=run_streamed))
            ),
            patch.object(handler_mod, "trace", recorder),
        ):
            gen = await create_litellm_agents_handler(
                model_factory=lambda *_: object()
            ).stream(CONFIG, "q", {}, variables)
            async for _ in gen:
                break
            await gen.aclose()
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        root = recorder.spans[0]
        assert root.attributes["gen_ai.usage.input_tokens"] == 10
        assert root.attributes["error.type"] == "cancelled"
        assert root.attributes["launchdarkly.run.cancelled"] is True
        assert root.attributes["launchdarkly.stream.abandoned"] is True
        assert StatusCode.ERROR in root.statuses
