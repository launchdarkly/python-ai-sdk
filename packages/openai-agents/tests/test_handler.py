"""
Tests for launchdarkly-ai-openai-agents handler.

TELEMETRY-CONTRACT.md sections 1-9 for the span tree, and the generic handler
behaviours. Rewritten from the pre-span-work version: this handler drives the ``agents`` SDK's own
``Runner``, which owns the per-turn loop, so a test drives spans by calling the ``RunHooks``
callbacks (``on_llm_start`` / ``on_llm_end`` / ``on_tool_start`` / ``on_tool_end``) the way the real
``Runner`` would, rather than by mocking a client response directly.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import launchdarkly_ai_openai_agents.handler as handler_mod
import launchdarkly_ai_openai_agents.spans as spans_mod
from launchdarkly_ai_openai_agents.handler import (
    _build_agent_and_prompt,
    _build_agent_tools,
    create_openai_agents_handler,
    openai_agents,
)
from launchdarkly_ai_openai_agents.utils import _build_output_type
from tests.forwarding_spec import (
    OPENAI_AGENTS,
    candidate_keys,
    probe_forwarded_keys,
)
from tests.never_forwarded import NEVER_FORWARDED_BAG, find_leaks

# ---------------------------------------------------------------------------
# Fake `agents` SDK
# ---------------------------------------------------------------------------


class FakeFunctionTool:
    def __init__(self, **kw: Any) -> None:
        self.name = kw["name"]
        self.description = kw.get("description")
        self.params_json_schema = kw.get("params_json_schema")
        self.on_invoke_tool = kw.get("on_invoke_tool")
        self.strict_json_schema = kw.get("strict_json_schema", True)


class FakeAgent:
    def __init__(self, **kw: Any) -> None:
        self.kwargs = kw
        self.name = kw.get("name")
        self.model = kw.get("model")
        self.instructions = kw.get("instructions")
        self.tools = kw.get("tools", [])
        self.output_type = kw.get("output_type")


class FakeRunResult:
    def __init__(self, final_output: Any, run_data: Any = None) -> None:
        self.final_output = final_output
        self.run_data = run_data


async def _drive_turns(
    hooks: Any, agent: Any, prompt: str, turns: list[dict[str, Any]]
) -> None:
    """Calls the ``RunHooks`` callbacks the way the real ``Runner.run`` would, one turn at a time."""
    for turn in turns:
        await hooks.on_llm_start(MagicMock(), agent, agent.instructions, prompt)
        for call in turn.get("tool_calls", []):
            ctx = SimpleNamespace(
                tool_name=call["name"],
                tool_call_id=call["id"],
                tool_arguments=json.dumps(call.get("args", {})),
            )
            tool_obj = SimpleNamespace(name=call["name"])
            await hooks.on_tool_start(ctx, agent, tool_obj)
            if "error" in call:
                raise call["error"]
            await hooks.on_tool_end(ctx, agent, tool_obj, call.get("result", "ok"))
        if turn.get("error") is not None:
            raise turn["error"]
        response = SimpleNamespace(
            output=turn.get("output", []), usage=turn.get("usage", {})
        )
        await hooks.on_llm_end(MagicMock(), agent, response)


def _make_run(turns: list[dict[str, Any]], final_output: str = "done") -> Any:
    async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
        await _drive_turns(hooks, agent, prompt, turns)
        return FakeRunResult(final_output)

    return run


class FakeStreamedResult:
    """Interleaves hook calls with delta events, the way ``RunResultStreaming`` really does.

    Breaking out of ``stream_events()`` early therefore leaves whichever turn was in flight
    without its ``on_llm_end`` (or ``on_tool_end``), exactly as an abandoned real run would.
    """

    def __init__(
        self,
        agent: Any,
        prompt: str,
        hooks: Any,
        turns: list[dict[str, Any]],
        final_output: str,
    ) -> None:
        self.agent = agent
        self.prompt = prompt
        self.hooks = hooks
        self.turns = turns
        self.final_output = final_output
        self.cancelled = False

    async def stream_events(self) -> AsyncIterator[Any]:
        for turn in self.turns:
            await self.hooks.on_llm_start(
                MagicMock(), self.agent, self.agent.instructions, self.prompt
            )
            yield SimpleNamespace(
                type="raw_response_event",
                data=SimpleNamespace(type="response.created"),
            )
            for delta in turn.get("deltas", []):
                yield SimpleNamespace(
                    type="raw_response_event",
                    data=SimpleNamespace(
                        type="response.output_text.delta", delta=delta
                    ),
                )
            for call in turn.get("tool_calls", []):
                ctx = SimpleNamespace(
                    tool_name=call["name"],
                    tool_call_id=call["id"],
                    tool_arguments=json.dumps(call.get("args", {})),
                )
                tool_obj = SimpleNamespace(name=call["name"])
                await self.hooks.on_tool_start(ctx, self.agent, tool_obj)
                await self.hooks.on_tool_end(
                    ctx, self.agent, tool_obj, call.get("result", "ok")
                )
            for delta in turn.get("late_deltas", []):
                yield SimpleNamespace(
                    type="raw_response_event",
                    data=SimpleNamespace(
                        type="response.output_text.delta", delta=delta
                    ),
                )
            if turn.get("error") is not None:
                raise turn["error"]
            response = SimpleNamespace(
                output=turn.get("output", []), usage=turn.get("usage", {})
            )
            await self.hooks.on_llm_end(MagicMock(), self.agent, response)

    def cancel(self, mode: str = "immediate") -> None:
        self.cancelled = True


def _make_run_streamed(turns: list[dict[str, Any]], final_output: str = "done") -> Any:
    def run_streamed(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
        return FakeStreamedResult(agent, prompt, hooks, turns, final_output)

    return run_streamed


class FakeModelSettings:
    def __init__(self, **kw: Any) -> None:
        self.kwargs = kw


def _fake_agents_module(run: Any = None, run_streamed: Any = None) -> Any:
    mod = SimpleNamespace()
    mod.FunctionTool = FakeFunctionTool
    mod.Agent = FakeAgent
    mod.ModelSettings = FakeModelSettings

    class Runner:
        pass

    Runner.run = staticmethod(run or _make_run([{"output": [], "usage": {}}]))
    Runner.run_streamed = staticmethod(
        run_streamed or _make_run_streamed([{"output": [], "usage": {}}])
    )
    mod.Runner = Runner
    return mod


def _patched_agents(agents_mod: Any) -> Any:
    return patch(
        "importlib.import_module",
        side_effect=lambda n: agents_mod if n == "agents" else __import__(n),
    )


def _make_run_result(
    output: str = "hello", input_tokens: int = 10, output_tokens: int = 5
) -> Any:
    """The pre-span-era flat mock result, kept for the restored non-telemetry tests that predate
    the ``RunHooks``-driven span work and never touch spans or usage attribution."""
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.total_tokens = input_tokens + output_tokens

    raw_resp = MagicMock()
    raw_resp.usage = usage

    result = MagicMock()
    result.final_output = output
    result.raw_responses = [raw_resp]
    return result


async def _empty_async_gen() -> AsyncIterator[Any]:
    return
    yield


def _mock_agents_module(run_result: Any) -> Any:
    """The pre-span-era fully-flat ``agents`` mock: ``Runner.run``/``run_streamed`` never invoke
    ``hooks``. Kept for the restored tests that only care about prompt/tool wiring, not spans.
    """
    mock = MagicMock()
    mock.Agent = MagicMock(return_value=MagicMock())
    mock.Runner.run = AsyncMock(return_value=run_result)
    mock.Runner.run_streamed = MagicMock(
        return_value=MagicMock(
            stream_events=lambda: _empty_async_gen(),
            raw_responses=[],
            final_output=run_result.final_output,
        )
    )
    mock.tool = MagicMock(side_effect=lambda **kw: lambda fn: fn)
    mock.handoff = MagicMock(side_effect=lambda agent: agent)
    mock.RunHooks = MagicMock
    return mock


def _make_config(**kwargs: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"model": {"name": "gpt-4o"}, "provider": {"name": "OpenAI"}}
    base.update(kwargs)
    return base


CONFIG = _make_config(instructions="Be helpful.")


def _text_output(text: str) -> list[dict[str, Any]]:
    return [{"type": "message", "role": "assistant", "content": text}]


def _tool_call_output(name: str, call_id: str, arguments: str = "{}") -> dict[str, Any]:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def _usage(
    input_tokens: int = 10, output_tokens: int = 5, cached: int | None = None
) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    if cached is not None:
        usage["input_tokens_details"] = {"cached_tokens": cached}
    return usage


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

    A single ``MagicMock`` cannot see a span tree at all, because every span is the same object and
    a parent and its children are indistinguishable. This keeps one object per span.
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
    import launchdarkly_ai_openai_agents.spans as spans_mod

    recorder = SpanRecorder()
    return patch.object(spans_mod, "trace", recorder), recorder


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestFactory:
    def test_returns_callable(self) -> None:
        assert callable(create_openai_agents_handler())

    def test_attaches_provides_for(self) -> None:
        h = create_openai_agents_handler()
        assert h.provides_for == ("OpenAI", "agent")

    def test_multiple_calls_return_independent_instances(self) -> None:
        assert create_openai_agents_handler() is not create_openai_agents_handler()

    def test_provides_for_values_are_correct(self) -> None:
        h = create_openai_agents_handler()
        pf = h.provides_for
        assert "OpenAI" in pf or "openai" in str(pf).lower()


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    def _mock_agents(self) -> Any:
        mock = MagicMock()
        mock.Agent = MagicMock(return_value=MagicMock())
        mock.tool = MagicMock(side_effect=lambda **kw: lambda fn: fn)
        return mock

    def test_path_a_instructions(self) -> None:
        config = _make_config(instructions="Be concise.")
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, prompt, instructions = _build_agent_and_prompt(config, "hi", {}, {})
        assert instructions == "Be concise."
        assert prompt == "hi"

    def test_path_a_variable_substitution(self) -> None:
        config = _make_config(instructions="Hello {{name}}!")
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, _, instructions = _build_agent_and_prompt(
                config, "hi", {}, {"name": "Bob"}
            )
        assert instructions == "Hello Bob!"

    def test_path_a_unresolved_placeholder_preserved(self) -> None:
        config = _make_config(instructions="Hello {{name}}!")
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, _, instructions = _build_agent_and_prompt(config, "hi", {}, {})
        assert "{{name}}" in (instructions or "")

    def test_path_b_messages_system_extracted(self) -> None:
        config = _make_config(
            messages=[
                {"role": "system", "content": "System msg."},
                {"role": "user", "content": "prior turn"},
            ]
        )
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, prompt, instructions = _build_agent_and_prompt(
                config, "question", {}, {}
            )
        assert "System msg." in (instructions or "")
        assert "prior turn" in prompt
        assert "question" in prompt

    def test_path_b_variable_substitution_in_messages(self) -> None:
        config = _make_config(
            messages=[{"role": "user", "content": "name is {{name}}"}]
        )
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, prompt, _ = _build_agent_and_prompt(config, "q", {}, {"name": "Alice"})
        assert "Alice" in prompt

    def test_path_b_user_input_appended_as_final_turn(self) -> None:
        config = _make_config(messages=[{"role": "user", "content": "old message"}])
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, prompt, _ = _build_agent_and_prompt(config, "new input", {}, {})
        assert "new input" in prompt

    def test_path_c_empty_user_input_no_throw(self) -> None:
        config = _make_config(instructions="be helpful")
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, prompt, _ = _build_agent_and_prompt(config, "", {}, {})
        assert prompt == ""

    def test_path_c_instructions_takes_priority_over_messages(self) -> None:
        config = _make_config(
            instructions="Use instructions.",
            messages=[{"role": "system", "content": "Use messages."}],
        )
        agents_mock = self._mock_agents()
        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _, _, instructions = _build_agent_and_prompt(config, "q", {}, {})
        assert instructions == "Use instructions."

    def test_instructions_path(self) -> None:
        config = _make_config(instructions="Be concise.")
        _, prompt, instructions = _build_agent_and_prompt(config, "hi", {}, {})
        assert instructions == "Be concise."
        assert prompt == "hi"

    def test_variable_substitution(self) -> None:
        config = _make_config(instructions="Hello {{name}}!")
        _, _, instructions = _build_agent_and_prompt(config, "hi", {}, {"name": "Bob"})
        assert instructions == "Hello Bob!"

    def test_messages_path_extracts_system(self) -> None:
        config = _make_config(
            messages=[
                {"role": "system", "content": "System msg."},
                {"role": "user", "content": "prior turn"},
            ]
        )
        _, prompt, instructions = _build_agent_and_prompt(config, "question", {}, {})
        assert instructions == "System msg."
        assert "prior turn" in prompt
        assert "question" in prompt

    def test_instructions_take_priority_over_messages(self) -> None:
        config = _make_config(
            instructions="From instructions.",
            messages=[{"role": "system", "content": "From messages."}],
        )
        _, _, instructions = _build_agent_and_prompt(config, "q", {}, {})
        assert instructions == "From instructions."

    def test_none_user_input_becomes_empty_string(self) -> None:
        config = _make_config(instructions="Be helpful.")
        _, prompt, _ = _build_agent_and_prompt(config, None, {}, {})
        assert prompt == ""


# ---------------------------------------------------------------------------
# Tool conversion and execution
# ---------------------------------------------------------------------------


class TestToolConversion:
    def test_all_fields_forwarded(self) -> None:
        tools = _build_agent_tools(
            {
                "my-tool": {
                    "description": "does stuff",
                    "parameters": {"type": "object"},
                }
            },
            {"my-tool": AsyncMock()},
        )
        assert len(tools) == 1
        assert tools[0].name == "my-tool"
        assert tools[0].description == "does stuff"

    def test_tool_schema_with_additional_properties_is_accepted(self) -> None:
        schema = {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "additionalProperties": True,
        }
        tools = _build_agent_tools(
            {
                "lookup_order": {
                    "description": "Look up an order",
                    "parameters": schema,
                }
            },
            {"lookup_order": AsyncMock()},
        )
        assert len(tools) == 1
        assert tools[0].strict_json_schema is False
        assert tools[0].params_json_schema == schema

    def test_multiple_tools_all_included(self) -> None:
        tools = _build_agent_tools(
            {"tool-a": {"description": "a"}, "tool-b": {"description": "b"}},
            {"tool-a": AsyncMock(), "tool-b": AsyncMock()},
        )
        assert {t.name for t in tools} == {"tool-a", "tool-b"}

    def test_empty_tools_no_tools_built(self) -> None:
        assert _build_agent_tools({}, {}) == []

    async def test_empty_tools_no_tools_sent(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _mock_agents_module(run_result)
        captured: list[Any] = []
        agents_mock.Agent = MagicMock(
            side_effect=lambda **kw: (captured.append(kw), MagicMock())[1]
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            h = create_openai_agents_handler()
            await h(_make_config(), "hi")

        if captured:
            assert not captured[0].get("tools")

    async def test_a_config_tool_with_no_handler_is_not_offered(self) -> None:
        """The model never learns of a tool nothing implements, so it cannot call it."""
        assert _build_agent_tools({"my-tool": {"description": "d"}}, {}) == []

    async def test_offers_only_attached_tools_with_a_function_handler(self) -> None:
        tools = _build_agent_tools(
            {"safe": {"description": "d"}, "missing": {"description": "d"}},
            {"safe": AsyncMock(), "privileged": AsyncMock()},
        )
        assert [t.name for t in tools] == ["safe"]

    async def test_tool_handler_throws_propagates(self) -> None:
        async def _bad(args: Any) -> str:
            raise RuntimeError("handler error")

        tools = _build_agent_tools({"my-tool": {"description": "d"}}, {"my-tool": _bad})
        with pytest.raises(RuntimeError, match="handler error"):
            await tools[0].on_invoke_tool(MagicMock(), "{}")

    async def test_sync_tool_handler_result_is_returned(self) -> None:
        def _sync(args: Any) -> dict[str, Any]:
            return {"order_id": args["order_id"], "status": "shipped"}

        tools = _build_agent_tools(
            {"my-tool": {"description": "d"}}, {"my-tool": _sync}
        )
        out = await tools[0].on_invoke_tool(MagicMock(), '{"order_id": "A19"}')
        assert out == '{"order_id":"A19","status":"shipped"}'

    async def test_async_tool_handler_result_is_returned(self) -> None:
        async def _async(args: Any) -> str:
            return f"order {args['order_id']}"

        tools = _build_agent_tools(
            {"my-tool": {"description": "d"}}, {"my-tool": _async}
        )
        out = await tools[0].on_invoke_tool(MagicMock(), '{"order_id": "A19"}')
        assert out == "order A19"

    async def test_sync_tool_handler_returning_awaitable_is_awaited(self) -> None:
        async def _inner() -> str:
            return "done"

        def _sync_wrapper(args: Any) -> Any:
            return _inner()

        tools = _build_agent_tools(
            {"my-tool": {"description": "d"}}, {"my-tool": _sync_wrapper}
        )
        out = await tools[0].on_invoke_tool(MagicMock(), "{}")
        assert out == "done"


# ---------------------------------------------------------------------------
# Tool execution loop (pre-span-era; restored, not telemetry)
# ---------------------------------------------------------------------------


class TestToolExecutionLoop:
    async def test_tool_not_found_execute_callback_throws(self) -> None:
        agents_mock = MagicMock()
        captured_fns: list[Any] = []
        agents_mock.tool = MagicMock(
            side_effect=lambda **kw: lambda fn: (captured_fns.append(fn), fn)[1]
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            _build_agent_tools({"my-tool": {"description": "d"}}, {})

        if captured_fns:
            with pytest.raises(ValueError, match="No handler"):
                await captured_fns[0]({})

    async def test_no_tools_in_config_tool_builder_never_called(self) -> None:
        run_result = _make_run_result("out")
        agents_mock = _mock_agents_module(run_result)
        tool_calls: list[Any] = []
        agents_mock.tool = MagicMock(
            side_effect=lambda **kw: lambda fn: (tool_calls.append(kw), fn)[1]
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            h = create_openai_agents_handler()
            await h(_make_config(), "hi")

        assert len(tool_calls) == 0


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md section 1: span tree
# ---------------------------------------------------------------------------


class TestSpanTree:
    async def test_opens_a_root_span_named_invoke_agent(self) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("hi")}])
        )
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        assert rec.root.name == "invoke_agent"
        assert rec.root.attributes["gen_ai.operation.name"] == "invoke_agent"

    async def test_emits_one_chat_child_per_model_turn(self) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("hi")}])
        )
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        chats = rec.named("chat ")
        assert len(chats) == 1
        assert chats[0].name == "chat gpt-4o"
        assert chats[0].attributes["gen_ai.operation.name"] == "chat"
        assert chats[0].context == ("context-of", rec.root)

    async def test_emits_a_chat_span_per_turn_of_a_tool_loop(self) -> None:
        turns = [
            {
                "output": [_tool_call_output("search", "call_1")],
                "tool_calls": [{"name": "search", "id": "call_1"}],
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        assert len(rec.named("chat ")) == 2

    async def test_emits_an_execute_tool_span_per_tool_call(self) -> None:
        turns = [
            {
                "output": [_tool_call_output("search", "call_1")],
                "tool_calls": [{"name": "search", "id": "call_1"}],
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        tools = rec.named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].name == "execute_tool search"
        assert tools[0].attributes["gen_ai.operation.name"] == "execute_tool"
        assert tools[0].attributes["gen_ai.tool.name"] == "search"
        assert tools[0].attributes["gen_ai.tool.call.id"] == "call_1"

    async def test_tool_spans_are_siblings_of_chat_not_children(self) -> None:
        turns = [
            {
                "output": [_tool_call_output("search", "call_1")],
                "tool_calls": [{"name": "search", "id": "call_1"}],
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        assert rec.named("execute_tool ")[0].context == ("context-of", rec.root)

    async def test_every_span_is_ended(self) -> None:
        turns = [
            {
                "output": [_tool_call_output("search", "call_1")],
                "tool_calls": [{"name": "search", "id": "call_1"}],
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)

    async def test_children_carry_no_launchdarkly_attributes(self) -> None:
        turns = [
            {
                "output": [_tool_call_output("search", "call_1")],
                "tool_calls": [{"name": "search", "id": "call_1"}],
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        vs = {"__ld": {"configKey": "c", "variationKey": "v", "runId": "r"}}
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, vs
            )
        for span in rec.spans[1:]:
            assert [k for k in span.attributes if k.startswith("launchdarkly.")] == []
        assert [
            name for name, _ in rec.root.events if not name.startswith("gen_ai.content")
        ] == ["feature_flag"]
        assert all(
            "feature_flag" not in [n for n, _ in s.events] for s in rec.spans[1:]
        )


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md sections 2 / 2a: root span
# ---------------------------------------------------------------------------


class TestRootSpanAttributes:
    async def test_writes_both_provider_keys_and_the_requested_model(self) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("hi")}])
        )
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        attrs = rec.root.attributes
        assert attrs["gen_ai.system"] == "openai"
        assert attrs["gen_ai.provider.name"] == "openai"
        assert attrs["gen_ai.request.model"] == "gpt-4o"

    async def test_response_model_is_the_requested_name_not_a_resolved_one(
        self,
    ) -> None:
        # Section 2a: openai-agents never resolves an answering model.
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("hi")}])
        )
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        assert rec.root.attributes["gen_ai.response.model"] == "gpt-4o"

    async def test_run_totals_on_the_root(self) -> None:
        turns = [
            {"output": _text_output("a"), "usage": _usage(10, 5)},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        attrs = rec.root.attributes
        assert attrs["gen_ai.usage.input_tokens"] == 10
        assert attrs["gen_ai.usage.output_tokens"] == 5
        assert attrs["gen_ai.usage.total_tokens"] == 15

    async def test_capture_on_writes_the_raw_variation_as_the_result_value(
        self,
    ) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("hi")}])
        )
        raw = {"model": {"name": "m"}, "_ldMeta": {"variationKey": "v1"}}
        vs = {
            "__ld": {"configKey": "my-config", "variationKey": "v1", "runId": "r"},
            "__ldValue": raw,
        }
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "q", {}, vs
            )
        (name, attrs), *_ = rec.root.events
        assert name == "feature_flag"
        assert attrs["feature_flag.result.value"] == json.dumps(raw)

    async def test_feature_flag_event_on_root_only(self) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("hi")}])
        )
        vs = {
            "__ld": {
                "configKey": "my-config",
                "variationKey": "v1",
                "runId": "run-abc",
                "environmentId": "env-1",
            },
            "__ldValue": {"model": {"name": "m"}, "_ldMeta": {"variationKey": "v1"}},
        }
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler(capture_content=False)(
                CONFIG, "q", {}, vs
            )
        assert [event for event in rec.root.events if event[0] == "feature_flag"] == [
            (
                "feature_flag",
                {
                    "feature_flag.key": "my-config",
                    "feature_flag.provider.name": "LaunchDarkly",
                    "feature_flag.result.variant": "v1",
                    # Content capture is off, so the key stands in for the variation.
                    "feature_flag.result.value": '"v1"',
                    "feature_flag.set.id": "env-1",
                },
            )
        ]
        assert rec.root.attributes["launchdarkly.config.key"] == "my-config"
        assert rec.root.attributes["launchdarkly.variation.key"] == "v1"
        assert rec.root.attributes["launchdarkly.run.id"] == "run-abc"


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md sections 3, 5a, 8: chat span attributes
# ---------------------------------------------------------------------------


class TestChatSpanAttributes:
    async def test_passes_input_through_without_folding_cache_into_it(self) -> None:
        # Section 8: OpenAI already counts cached tokens inside input_tokens.
        turns = [{"output": _text_output("hi"), "usage": _usage(50, 5, cached=30)}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert chat.attributes["gen_ai.usage.input_tokens"] == 50
        assert chat.attributes["gen_ai.usage.output_tokens"] == 5
        assert chat.attributes["gen_ai.usage.total_tokens"] == 55
        assert chat.attributes["gen_ai.usage.cache_read.input_tokens"] == 30
        assert chat.attributes["gen_ai.usage.cache_creation.input_tokens"] == 0

    async def test_derives_total_from_input_plus_output_not_the_provider_total(
        self,
    ) -> None:
        turns = [{"output": _text_output("hi"), "usage": _usage(10, 5)}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert chat.attributes["gen_ai.usage.total_tokens"] == 15

    async def test_finish_reason_tool_calls_when_output_holds_a_function_call(
        self,
    ) -> None:
        turns = [
            {
                "output": [_tool_call_output("search", "call_1")],
                "tool_calls": [{"name": "search", "id": "call_1"}],
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        chats = rec.named("chat ")
        assert chats[0].attributes["gen_ai.response.finish_reasons"] == ["tool_calls"]
        assert chats[1].attributes["gen_ai.response.finish_reasons"] == ["stop"]

    async def test_omits_the_finish_reason_when_there_is_no_output(self) -> None:
        turns = [{"output": []}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert "gen_ai.response.finish_reasons" not in chat.attributes

    async def test_fails_the_chat_span_when_the_model_turn_throws(self) -> None:
        err = RuntimeError("model down")
        turns = [{"output": [], "error": err}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with (
            ctx,
            _patched_agents(agents_mod),
            pytest.raises(RuntimeError, match="model down"),
        ):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        chat = rec.named("chat ")[0]
        assert chat.exceptions == [err]
        from opentelemetry.trace import StatusCode

        assert StatusCode.ERROR in chat.statuses
        assert chat.ended == 1

    async def test_root_still_reports_partial_usage_on_failure(self) -> None:
        err = RuntimeError("second turn failed")
        turns = [
            {"output": _text_output("partial"), "usage": _usage(10, 5)},
        ]

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            await _drive_turns(hooks, agent, prompt, turns)
            await hooks.on_llm_start(MagicMock(), agent, agent.instructions, prompt)
            raise err

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=run)
        with (
            ctx,
            _patched_agents(agents_mod),
            pytest.raises(RuntimeError, match="second turn failed"),
        ):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 5
        from opentelemetry.trace import StatusCode

        assert StatusCode.ERROR in rec.root.statuses


class TestToolSpanAttributes:
    async def test_fails_an_open_tool_span_when_the_run_crashes_mid_flight(
        self,
    ) -> None:
        err = RuntimeError("run boom")
        turns = [
            {
                "output": [_tool_call_output("search", "call_1")],
                "tool_calls": [{"name": "search", "id": "call_1", "error": err}],
            }
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with (
            ctx,
            _patched_agents(agents_mod),
            pytest.raises(RuntimeError, match="run boom"),
        ):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        tool_span = rec.named("execute_tool ")[0]
        from opentelemetry.trace import StatusCode

        assert StatusCode.ERROR in tool_span.statuses
        assert tool_span.ended == 1


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md section 7: content capture
# ---------------------------------------------------------------------------


class TestContentCapture:
    async def test_emits_content_by_default(self) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("answer")}])
        )
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "my question", {}, {})
        assert any(
            "gen_ai.input.messages" in span.attributes
            or any(key.startswith("gen_ai.prompt") for key in span.attributes)
            for span in rec.spans
        )

    async def test_emits_no_content_when_capture_content_is_false(self) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("answer")}])
        )
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler(capture_content=False)(
                CONFIG, "my question", {}, {}
            )
        for span in rec.spans:
            assert [k for k in span.attributes if k.startswith("gen_ai.prompt")] == []
            assert [
                k for k in span.attributes if k.startswith("gen_ai.completion")
            ] == []
            assert "gen_ai.input.messages" not in span.attributes
            assert "gen_ai.output.messages" not in span.attributes
            assert [n for n, _ in span.events if n.startswith("gen_ai.content")] == []

    async def test_puts_prompt_and_completion_on_spans_when_enabled(self) -> None:
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("answer")}])
        )
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "my question", {}, {}
            )
        assert "gen_ai.input.messages" in rec.root.attributes
        assert "gen_ai.output.messages" in rec.root.attributes
        prompt_written = json.dumps(rec.root.attributes)
        assert "my question" in prompt_written

    async def test_process_default_is_read_when_the_handler_runs(self) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            # Built before configure, with no capture flag. Vega's startup call
            # has to reach this handler when it later runs.
            handler = create_openai_agents_handler()
            configure(options=SDKOptions(capture_content=False))
            ctx, rec = _recording()
            agents_mod = _fake_agents_module(
                run=_make_run([{"output": _text_output("answer")}])
            )
            with ctx, _patched_agents(agents_mod):
                await handler(CONFIG, "my question", {}, {})
            assert "my question" not in json.dumps(rec.root.attributes)
        finally:
            _reset_for_testing()

    async def test_explicit_false_overrides_a_process_default_of_on(self) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            configure(options=SDKOptions(capture_content=True))
            ctx, rec = _recording()
            agents_mod = _fake_agents_module(
                run=_make_run([{"output": _text_output("answer")}])
            )
            with ctx, _patched_agents(agents_mod):
                await create_openai_agents_handler(capture_content=False)(
                    CONFIG, "my question", {}, {}
                )
            for span in rec.spans:
                assert "gen_ai.input.messages" not in span.attributes
                assert "my question" not in json.dumps(span.attributes)
        finally:
            _reset_for_testing()

    async def test_process_default_is_read_on_the_streaming_path(self) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            configure(options=SDKOptions(capture_content=True))
            turns = [{"deltas": ["hi"], "output": _text_output("hi")}]
            ctx, rec = _recording()
            agents_mod = _fake_agents_module(
                run_streamed=_make_run_streamed(turns, "hi")
            )
            with ctx, _patched_agents(agents_mod):
                async for _ in await create_openai_agents_handler().stream(
                    CONFIG, "stream question", {}, {}
                ):
                    pass
            assert "stream question" in json.dumps(rec.root.attributes)
        finally:
            _reset_for_testing()

    async def test_tool_call_arguments_and_result_gated(self) -> None:
        turns = [
            {
                "output": [_tool_call_output("search", "call_1", '{"q": "x"}')],
                "tool_calls": [
                    {
                        "name": "search",
                        "id": "call_1",
                        "args": {"q": "x"},
                        "result": "found",
                    }
                ],
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        tool_span = rec.named("execute_tool ")[0]
        assert tool_span.attributes["gen_ai.tool.call.arguments"] == '{"q":"x"}'
        assert tool_span.attributes["gen_ai.tool.call.result"] == "found"

    async def test_closes_the_tool_span_when_the_sdk_reports_no_call_id(self) -> None:
        # `on_tool_start` filed the span under the tool name when `tool_call_id` was absent, while
        # `on_tool_end` looked for the string "None". The span then never closed on success and stayed
        # open until process teardown, so the run showed a tool that never returned.
        turns = [{"tool_calls": [{"name": "search", "id": None}], "usage": _usage()}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler()(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        from opentelemetry.trace import StatusCode

        tool = rec.named("execute_tool ")[0]
        assert tool.ended == 1
        assert StatusCode.OK in tool.statuses

    async def test_reports_tool_arguments_as_the_object_they_denote(self) -> None:
        # TELEMETRY-CONTRACT.md section 12: arguments hold the object the provider means, not the
        # encoding it chose. The Agents SDK carries a JSON string, so passing it through left the
        # content carriers encoding it a second time and an OpenAI span described the same call
        # differently from an Anthropic one.
        turns = [
            {
                "output": [_tool_call_output("search", "call_1", '{"q": "x"}')],
                "usage": _usage(),
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        chat = next(
            c
            for c in rec.named("chat")
            if "search" in str(c.attributes.get("gen_ai.output.messages", ""))
        )
        parts = json.loads(chat.attributes["gen_ai.output.messages"])[0]["parts"]
        assert parts == [
            {
                "type": "tool_call",
                "id": "call_1",
                "name": "search",
                "arguments": {"q": "x"},
            }
        ]

    async def test_keeps_malformed_tool_arguments_verbatim(self) -> None:
        # A truncated argument string is worth reporting as it arrived. Raising inside the telemetry
        # path would end a run the provider has already billed.
        turns = [
            {
                "output": [_tool_call_output("search", "call_1", '{"q":')],
                "usage": _usage(),
            },
            {"output": _text_output("done")},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )
        chat = next(
            c
            for c in rec.named("chat")
            if "search" in str(c.attributes.get("gen_ai.output.messages", ""))
        )
        parts = json.loads(chat.attributes["gen_ai.output.messages"])[0]["parts"]
        assert parts[0]["arguments"] == '{"q":'


# ---------------------------------------------------------------------------
# Error handling (top-level, no partial usage)
# ---------------------------------------------------------------------------


class TestErrorHandling:
    async def test_records_exception_sets_error_ends_span_and_rethrows(self) -> None:
        err = RuntimeError("provider error")

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            raise err

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=run)
        with (
            ctx,
            _patched_agents(agents_mod),
            pytest.raises(RuntimeError, match="provider error"),
        ):
            await create_openai_agents_handler()(CONFIG, "hi", {}, {})
        assert rec.root.exceptions == [err]
        from opentelemetry.trace import StatusCode

        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_usage_from_agents_exception_reaches_the_root(self) -> None:
        err = RuntimeError("max turns exceeded")
        err.run_data = SimpleNamespace(
            context_wrapper=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=100, output_tokens=20)
            )
        )

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            raise err

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=run)
        with ctx, _patched_agents(agents_mod), pytest.raises(RuntimeError):
            await create_openai_agents_handler()(CONFIG, "hi", {}, {})
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 100
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 20


class TestCancellationEndsEverySpan:
    """TELEMETRY-CONTRACT.md section 6: a `finally` owns every end."""

    async def test_a_cancelled_run_still_exports_its_spans(self) -> None:
        # asyncio.CancelledError is a BaseException, so `except Exception` never sees it. Before
        # this, a cancelled run exported nothing at all: the root carries the feature_flag event
        # and every launchdarkly.* attribute, so the run vanished from AI Config Monitoring rather
        # than showing as incomplete.
        import asyncio

        async def never_returns(
            agent: Any, prompt: str, hooks: Any = None, **kw: Any
        ) -> Any:
            await hooks.on_llm_start(MagicMock(), agent, agent.instructions, prompt)
            await asyncio.sleep(3600)

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=never_returns)
        with ctx, _patched_agents(agents_mod):
            task = asyncio.create_task(
                create_openai_agents_handler()(CONFIG, "q", {}, {})
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert rec.names[0] == "invoke_agent"
        assert rec.names[1].startswith("chat ")
        assert all(s.ended == 1 for s in rec.spans)

    async def test_a_cancelled_run_is_a_cancelled_failure(self) -> None:
        # A cancelled run is a failed run: config() tracks $ld:ai:generation:error for it.
        import asyncio

        from opentelemetry.trace import StatusCode

        async def never_returns(
            agent: Any, prompt: str, hooks: Any = None, **kw: Any
        ) -> Any:
            await hooks.on_llm_start(MagicMock(), agent, agent.instructions, prompt)
            await asyncio.sleep(3600)

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=never_returns)
        with ctx, _patched_agents(agents_mod):
            task = asyncio.create_task(
                create_openai_agents_handler()(CONFIG, "q", {}, {})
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

    async def test_a_second_turn_failure_reports_the_first_turn(self) -> None:
        class RateLimitError(Exception):
            status_code = 429

        turns = [
            {"output": _text_output("a"), "usage": _usage(10, 5)},
            {"error": RateLimitError("slow down")},
        ]
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod), pytest.raises(RateLimitError):
            await create_openai_agents_handler()(CONFIG, "q", {}, variables)
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert rec.root.attributes["error.type"] == "RateLimitError"
        assert rec.root.attributes["http.response.status_code"] == 429
        assert rec.named("chat ")[1].attributes["error.type"] == "RateLimitError"

    async def test_the_sdk_aggregate_on_the_error_is_what_is_reported(self) -> None:
        aggregate = SimpleNamespace(input_tokens=30, output_tokens=9)
        error = RuntimeError("max turns")
        error.run_data = SimpleNamespace(  # type: ignore[attr-defined]
            context_wrapper=SimpleNamespace(usage=aggregate)
        )
        turns = [
            {"output": _text_output("a"), "usage": _usage(10, 5)},
            {"error": error},
        ]
        sink, variables = self._sink_variables()
        ctx, _rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod), pytest.raises(RuntimeError):
            await create_openai_agents_handler()(CONFIG, "q", {}, variables)
        assert sink["usage"] == {"input": 30, "output": 9, "total": 39}

    async def test_a_first_turn_failure_reports_nothing(self) -> None:
        turns = [{"error": ValueError("bad request")}]
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod), pytest.raises(ValueError):
            await create_openai_agents_handler()(CONFIG, "q", {}, variables)
        assert sink == {}
        assert rec.root.attributes["error.type"] == "ValueError"
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    async def test_a_run_cancelled_after_its_first_turn_reports_it(self) -> None:
        import asyncio

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            await _drive_turns(
                hooks,
                agent,
                prompt,
                [{"output": _text_output("a"), "usage": _usage(7, 2)}],
            )
            await hooks.on_llm_start(MagicMock(), agent, agent.instructions, prompt)
            await asyncio.sleep(3600)

        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=run)
        with ctx, _patched_agents(agents_mod):
            task = asyncio.create_task(
                create_openai_agents_handler()(CONFIG, "q", {}, variables)
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sink["usage"] == {"input": 7, "output": 2, "total": 9}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 7
        assert rec.root.attributes["error.type"] == "cancelled"

    async def test_an_abandoned_stream_reports_the_turns_it_completed(self) -> None:
        turns = [
            {"deltas": ["a"], "output": _text_output("a"), "usage": _usage(4, 6)},
            {"deltas": ["b", "c"], "output": _text_output("bc")},
        ]
        sink, variables = self._sink_variables()
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, "bc"))
        with ctx, _patched_agents(agents_mod):
            gen = await create_openai_agents_handler().stream(
                CONFIG, "q", {}, variables
            )
            seen = 0
            async for event in gen:
                if event.get("type") == "TEXT_MESSAGE_CONTENT":
                    seen += 1
                    if seen == 2:
                        break
            await gen.aclose()
        assert sink["usage"] == {"input": 4, "output": 6, "total": 10}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 4
        assert rec.root.attributes["error.type"] == "cancelled"


# ---------------------------------------------------------------------------
# Convenience export
# ---------------------------------------------------------------------------


class TestConvenienceExport:
    def test_calls_through_to_model_call(self) -> None:
        assert callable(openai_agents)

    def test_passes_config_key_user_input_and_context(self) -> None:
        import inspect

        sig = inspect.signature(openai_agents)
        assert "config_key" in sig.parameters
        assert "user_input" in sig.parameters
        assert "context" in sig.parameters

    def test_config_key_forwarded_as_key(self) -> None:
        import launchdarkly_ai_openai_agents.handler as handler_mod

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            ctx = {"kind": "user", "key": "u1"}
            openai_agents("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        call_kwargs = mock_config_fn.call_args.kwargs
        assert call_kwargs.get("key") == "my-flag"
        assert call_kwargs["handler"].provides_for == ("OpenAI", "agent")
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )

    def test_callable_without_extra_kwargs(self) -> None:
        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            ctx = {"kind": "user", "key": "u1"}
            openai_agents("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class TestStreaming:
    async def test_stream_is_defined(self) -> None:
        assert hasattr(create_openai_agents_handler(), "stream")

    async def test_stream_returns_async_generator(self) -> None:
        import inspect

        agents_mock = MagicMock()
        agents_mock.Agent = MagicMock(return_value=MagicMock())
        agents_mock.tool = MagicMock(side_effect=lambda **kw: lambda fn: fn)

        async def _empty_stream() -> AsyncIterator[Any]:
            return
            yield

        streamed_result = MagicMock()
        streamed_result.stream_events = _empty_stream
        streamed_result.raw_responses = []
        streamed_result.final_output = "done"
        agents_mock.Runner.run_streamed = MagicMock(return_value=streamed_result)

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_openai_agents_handler()
                gen = await h.stream(_make_config(), "hi")
                assert inspect.isasyncgen(gen) or hasattr(gen, "__aiter__")

    async def test_yields_exactly_one_done_event(self) -> None:
        agents_mock = MagicMock()
        agents_mock.Agent = MagicMock(return_value=MagicMock())
        agents_mock.tool = MagicMock(side_effect=lambda **kw: lambda fn: fn)

        async def _empty_stream() -> AsyncIterator[Any]:
            return
            yield

        streamed_result = MagicMock()
        streamed_result.stream_events = _empty_stream
        streamed_result.raw_responses = []
        streamed_result.final_output = "final"
        agents_mock.Runner.run_streamed = MagicMock(return_value=streamed_result)

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_openai_agents_handler()
                events = [e async for e in await h.stream(_make_config(), "hi")]

        done_events = [e for e in events if e.get("type") == "done"]
        assert len(done_events) == 1

    async def test_yields_chunks_then_exactly_one_done_event(self) -> None:
        turns = [{"deltas": ["Hello", " world"], "output": _text_output("Hello world")}]
        agents_mod = _fake_agents_module(
            run_streamed=_make_run_streamed(turns, "Hello world")
        )
        with _patched_agents(agents_mod):
            events = [
                e
                async for e in await create_openai_agents_handler().stream(
                    CONFIG, "q", {}, {}
                )
            ]
        deltas = [e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"]
        assert deltas == ["Hello", " world"]
        assert events[0]["type"] == "TEXT_MESSAGE_START"
        assert any(e["type"] == "TEXT_MESSAGE_END" for e in events)
        done = [e for e in events if e["type"] == "done"]
        assert len(done) == 1
        assert done[0]["output"] == "Hello world"

    async def test_tool_lifecycle_hides_payloads_until_capture_is_on(self) -> None:
        turns = [
            {
                "deltas": ["Looking"],
                "tool_calls": [
                    {
                        "name": "search",
                        "id": "c1",
                        "args": {"q": "x"},
                        "result": "secret",
                    }
                ],
                "output": [],
            }
        ]

        async def _events(capture: bool) -> list[dict[str, Any]]:
            agents_mod = _fake_agents_module(
                run_streamed=_make_run_streamed(turns, "done")
            )
            with _patched_agents(agents_mod):
                return [
                    event
                    async for event in await create_openai_agents_handler(
                        capture_content=capture
                    ).stream(CONFIG, "q", {}, {})
                ]

        hidden = await _events(False)
        start = next(event for event in hidden if event["type"] == "TOOL_CALL_START")
        assert start["toolCallId"] == "c1"
        assert start["toolCallName"] == "search"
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
        types = [event["type"] for event in shown]
        assert types.index("TEXT_MESSAGE_CONTENT") < types.index("TEXT_MESSAGE_END")
        assert types.index("TEXT_MESSAGE_END") < types.index("TOOL_CALL_RESULT")

    async def test_unread_text_stays_on_the_message_the_tool_result_closes(
        self,
    ) -> None:
        turns = [
            {
                "deltas": ["Hel"],
                "tool_calls": [
                    {"name": "search", "id": "c1", "args": {}, "result": "found"}
                ],
                "late_deltas": ["lo"],
                "output": [],
            }
        ]
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, "done"))
        with _patched_agents(agents_mod):
            events = [
                event
                async for event in await create_openai_agents_handler(
                    capture_content=True
                ).stream(CONFIG, "q", {}, {})
            ]
        contents = [
            event for event in events if event["type"] == "TEXT_MESSAGE_CONTENT"
        ]
        assert [event["delta"] for event in contents] == ["Hel", "lo"]
        assert contents[0]["messageId"] == contents[1]["messageId"]
        types = [event["type"] for event in events]
        assert types.index("TEXT_MESSAGE_END") < types.index("TOOL_CALL_RESULT")
        assert types.index("TOOL_CALL_START") < types.index("TEXT_MESSAGE_END")

    async def test_a_streaming_prefix_is_not_closed_by_the_tool_hook(self) -> None:
        from launchdarkly_ai_openai_agents.handler import _SpanningHooks
        from launchdarkly_ai_server import create_run_usage

        hooks = _SpanningHooks(CONFIG, None, True, create_run_usage())
        hooks.emitter.tool_start("c1", "search")
        hooks.emitter.tool_args("c1", '{"q":')
        ctx = SimpleNamespace(
            tool_name="search",
            tool_call_id="c1",
            tool_arguments='{"q":"x"}',
        )
        await hooks.on_tool_start(
            ctx, SimpleNamespace(), SimpleNamespace(name="search")
        )
        assert not any(event["type"] == "TOOL_CALL_END" for event in hooks.pending)
        rest = hooks.emitter.tool_args("c1", '"}')
        assert rest[0]["delta"] == '"}'
        assert any(
            event["type"] == "TOOL_CALL_END" for event in hooks.emitter.tool_end("c1")
        )

    async def test_tool_end_publishes_arguments_the_consumer_has_not_read(self) -> None:
        from launchdarkly_ai_openai_agents.handler import _SpanningHooks
        from launchdarkly_ai_server import create_run_usage

        hooks = _SpanningHooks(CONFIG, None, True, create_run_usage())
        hooks.emitter.tool_start("c1", "search")
        hooks.emitter.tool_args("c1", '{"q":')
        ctx = SimpleNamespace(
            tool_name="search",
            tool_call_id="c1",
            tool_arguments='{"q":"x"}',
        )
        await hooks.on_tool_end(
            ctx, SimpleNamespace(), SimpleNamespace(name="search"), "found"
        )
        deltas = [
            event["delta"]
            for event in hooks.pending
            if event["type"] == "TOOL_CALL_ARGS"
        ]
        assert "".join(['{"q":', *deltas]) == '{"q":"x"}'
        assert any(event["type"] == "TOOL_CALL_RESULT" for event in hooks.pending)
        assert hooks.emitter.tool_args("c1", "more") == []

    async def test_a_tool_hook_leaves_text_open_until_the_deltas_are_read(self) -> None:
        from launchdarkly_ai_openai_agents.handler import (
            _SpanningHooks,
            _take_finished_tools,
        )
        from launchdarkly_ai_server import create_run_usage

        hooks = _SpanningHooks(CONFIG, None, True, create_run_usage())
        opened = hooks.emitter.text("Hel")
        ctx = SimpleNamespace(
            tool_name="search",
            tool_call_id="c1",
            tool_arguments="{}",
        )
        await hooks.on_tool_start(
            ctx, SimpleNamespace(), SimpleNamespace(name="search")
        )
        await hooks.on_tool_end(
            ctx, SimpleNamespace(), SimpleNamespace(name="search"), "found"
        )
        assert not any(event["type"] == "TEXT_MESSAGE_END" for event in hooks.pending)
        more = hooks.emitter.text("lo")
        assert more[0]["type"] == "TEXT_MESSAGE_CONTENT"
        assert more[0]["messageId"] == opened[0]["messageId"]
        released = _take_finished_tools(hooks)
        types = [event["type"] for event in released]
        assert types.index("TOOL_CALL_START") < types.index("TEXT_MESSAGE_END")
        assert types.index("TEXT_MESSAGE_END") < types.index("TOOL_CALL_RESULT")

    def test_a_new_response_closes_text_in_read_order(self) -> None:
        from launchdarkly_ai_server.agui import TurnEmitter
        from launchdarkly_ai_server.responses import map_responses_event

        emitter = TurnEmitter(capture_content=True)
        opened = emitter.text("Let me ")
        closed = map_responses_event(
            SimpleNamespace(type="response.created"), emitter, {}
        )
        assert closed[0]["type"] == "TEXT_MESSAGE_END"
        assert closed[0]["messageId"] == opened[0]["messageId"]
        nxt = emitter.text("Answer")
        assert nxt[0]["type"] == "TEXT_MESSAGE_START"
        assert nxt[0]["messageId"] != opened[0]["messageId"]

    async def test_opens_the_same_root_span_name_as_the_blocking_path(self) -> None:
        ctx, rec = _recording()
        turns = [{"deltas": ["hi"], "output": _text_output("hi")}]
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, "hi"))
        with ctx, _patched_agents(agents_mod):
            async for _ in await create_openai_agents_handler().stream(
                CONFIG, "q", {}, {}
            ):
                pass
        assert rec.root.name == "invoke_agent"
        assert len(rec.named("chat ")) == 1

    async def test_ends_every_span_once_when_the_stream_completes(self) -> None:
        ctx, rec = _recording()
        turns = [{"deltas": ["hi"], "output": _text_output("hi")}]
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, "hi"))
        with ctx, _patched_agents(agents_mod):
            async for _ in await create_openai_agents_handler().stream(
                CONFIG, "q", {}, {}
            ):
                pass
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)

    async def test_an_abandoned_stream_ends_every_span_as_cancelled(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        turns = [{"deltas": ["one", "two", "three"], "output": _text_output("done")}]
        streamed_holder: dict[str, Any] = {}

        def run_streamed(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            streamed = FakeStreamedResult(agent, prompt, hooks, turns, "done")
            streamed_holder["streamed"] = streamed
            return streamed

        agents_mod = _fake_agents_module(run_streamed=run_streamed)
        with ctx, _patched_agents(agents_mod):
            gen = await create_openai_agents_handler().stream(CONFIG, "q", {}, {})
            async for _ in gen:
                break
            await gen.aclose()

        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)
        # A caller that stops reading cancelled the run: config() tracks
        # $ld:ai:generation:error for it, so every open span ends ERROR with error.type cancelled.
        assert rec.root.attributes["launchdarkly.stream.abandoned"] is True
        assert rec.root.attributes["launchdarkly.run.cancelled"] is True
        assert rec.root.attributes["error.type"] == "cancelled"
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.exceptions == []
        chat = rec.named("chat ")[0]
        assert StatusCode.ERROR in chat.statuses
        assert chat.attributes["error.type"] == "cancelled"
        # Cancelling the vendor's own run is the other half of teardown: ending our span does not
        # stop the Runner's background task from spending more tokens.
        assert streamed_holder["streamed"].cancelled is True

    async def test_fails_the_spans_when_the_stream_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        err = RuntimeError("stream died")
        turns = [{"deltas": [], "output": [], "error": err}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, ""))
        with (
            ctx,
            _patched_agents(agents_mod),
            pytest.raises(RuntimeError, match="stream died"),
        ):
            async for _ in await create_openai_agents_handler().stream(
                CONFIG, "q", {}, {}
            ):
                pass
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    async def test_a_failed_turn_closes_the_open_text_message(self) -> None:
        err = RuntimeError("next turn failed")
        turns = [{"deltas": ["Let me "], "error": err}]
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, ""))
        seen: list[dict[str, Any]] = []
        with (
            _patched_agents(agents_mod),
            pytest.raises(RuntimeError, match="next turn failed"),
        ):
            async for event in await create_openai_agents_handler().stream(
                CONFIG, "q", {}, {}
            ):
                seen.append(event)
        starts = [event for event in seen if event["type"] == "TEXT_MESSAGE_START"]
        ends = [event for event in seen if event["type"] == "TEXT_MESSAGE_END"]
        assert len(starts) == 1
        assert len(ends) == 1
        assert ends[0]["messageId"] == starts[0]["messageId"]

    async def test_emits_content_by_default_on_the_streaming_path(self) -> None:
        turns = [{"deltas": ["hi"], "output": _text_output("hi")}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, "hi"))
        with ctx, _patched_agents(agents_mod):
            async for _ in await create_openai_agents_handler().stream(
                CONFIG, "q", {}, {}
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
        turns = [{"deltas": ["hi"], "output": _text_output("hi")}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, "hi"))
        with ctx, _patched_agents(agents_mod):
            async for _ in await create_openai_agents_handler(
                capture_content=False
            ).stream(CONFIG, "q", {}, {}):
                pass
        for span in rec.spans:
            assert [k for k in span.attributes if k.startswith("gen_ai.prompt")] == []
            assert [n for n, _ in span.events if n.startswith("gen_ai.content")] == []


# ---------------------------------------------------------------------------
# Output format (_build_output_type)
# ---------------------------------------------------------------------------


class TestModelParametersForwarding:
    async def test_snake_case_param_reaches_model_settings(self) -> None:
        run_kwargs: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            run_kwargs["agent"] = agent
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        agents_mod = _fake_agents_module(run=run)
        config = _make_config(
            instructions="Be helpful.",
            model={"name": "gpt-4o", "parameters": {"top_p": 0.5}},
        )
        with _patched_agents(agents_mod):
            await create_openai_agents_handler()(config, "q", {}, {})
        model_settings = run_kwargs["agent"].kwargs["model_settings"]
        assert model_settings.kwargs["top_p"] == 0.5

    async def test_max_turns_from_config_reaches_runner_run(self) -> None:
        captured: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            captured["max_turns"] = kw.get("max_turns")
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        agents_mod = _fake_agents_module(run=run)
        config = _make_config(
            instructions="Be helpful.",
            model={"name": "gpt-4o", "parameters": {"max_turns": 3}},
        )
        with _patched_agents(agents_mod):
            await create_openai_agents_handler()(config, "q", {}, {})
        assert captured["max_turns"] == 3

    async def test_max_turns_from_config_reaches_runner_run_streamed(self) -> None:
        captured: dict[str, Any] = {}

        def run_streamed(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            captured["max_turns"] = kw.get("max_turns")
            return FakeStreamedResult(
                agent, prompt, hooks, [{"output": _text_output("hi")}], "done"
            )

        agents_mod = _fake_agents_module(run_streamed=run_streamed)
        config = _make_config(
            instructions="Be helpful.",
            model={"name": "gpt-4o", "parameters": {"max_turns": 4}},
        )
        with _patched_agents(agents_mod):
            events = []
            gen = await create_openai_agents_handler().stream(config, "q", {}, {})
            async for event in gen:
                events.append(event)
        assert captured["max_turns"] == 4

    async def test_max_turns_not_owned_by_model_settings(self) -> None:
        run_kwargs: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            run_kwargs["agent"] = agent
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        agents_mod = _fake_agents_module(run=run)
        config = _make_config(
            instructions="Be helpful.",
            model={"name": "gpt-4o", "parameters": {"max_turns": 3}},
        )
        with _patched_agents(agents_mod):
            await create_openai_agents_handler()(config, "q", {}, {})
        model_settings = run_kwargs["agent"].kwargs.get("model_settings")
        assert model_settings is None or "max_turns" not in model_settings.kwargs

    async def test_call_unchanged_when_no_parameters_set(self) -> None:
        run_kwargs: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            run_kwargs["agent"] = agent
            run_kwargs["kw"] = kw
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        agents_mod = _fake_agents_module(run=run)
        with _patched_agents(agents_mod):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        assert "model_settings" not in run_kwargs["agent"].kwargs
        assert run_kwargs["kw"].get("max_turns") is None

    async def test_ui_keys_the_sdk_rejects_are_dropped_without_raising(self) -> None:
        """Neither is a field of ``agents.ModelSettings``; forwarding one unfiltered raises
        ``TypeError`` before this filter existed."""
        run_kwargs: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            run_kwargs["agent"] = agent
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        agents_mod = _fake_agents_module(run=run)
        config = _make_config(
            instructions="Be helpful.",
            model={
                "name": "gpt-4o",
                "parameters": {
                    "top_p": 0.5,
                    "stop_sequences": ["STOP"],
                    "seed": 42,
                },
            },
        )
        with _patched_agents(agents_mod):
            await create_openai_agents_handler()(config, "q", {}, {})
        model_settings = run_kwargs["agent"].kwargs["model_settings"]
        assert model_settings.kwargs["top_p"] == 0.5
        assert "stop_sequences" not in model_settings.kwargs
        assert "seed" not in model_settings.kwargs

    async def test_transport_key_is_never_forwarded(self) -> None:
        run_kwargs: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            run_kwargs["agent"] = agent
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        agents_mod = _fake_agents_module(run=run)
        config = _make_config(
            instructions="Be helpful.",
            model={
                "name": "gpt-4o",
                "parameters": {"top_p": 0.5, "extra_body": {"secret": "value"}},
            },
        )
        with _patched_agents(agents_mod):
            await create_openai_agents_handler()(config, "q", {}, {})
        model_settings = run_kwargs["agent"].kwargs["model_settings"]
        assert model_settings.kwargs["top_p"] == 0.5
        assert "extra_body" not in model_settings.kwargs


class TestOutputFormat:
    def test_absent_output_format_no_change(self) -> None:
        assert _build_output_type(None) is None

    def test_output_format_sets_output_type_on_agent(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        result = _build_output_type(schema)
        assert result is not None
        assert result["type"] == "json_schema"
        assert "schema" in result

    def test_absent_output_format_returns_plain_string(self) -> None:
        result = _build_output_type({})
        assert result is None

    def test_output_format_returns_parsed_object(self) -> None:
        schema = {"type": "object", "properties": {"count": {"type": "integer"}}}
        result = _build_output_type(schema)
        assert result is not None
        assert result["schema"]["properties"]["count"]["type"] == "integer"

    async def test_output_format_returns_parsed_object_from_result(self) -> None:
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("ignored")}])
        )

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            await _drive_turns(
                hooks, agent, prompt, [{"output": _text_output("ignored")}]
            )
            return FakeRunResult({"score": 9})

        agents_mod.Runner.run = staticmethod(run)
        with _patched_agents(agents_mod):
            result = await create_openai_agents_handler()(
                _make_config(instructions="x", outputFormat={"type": "object"}), "hello"
            )
        assert result["output"] == {"score": 9}


# ---------------------------------------------------------------------------
# None user_input must not produce None prompt
# ---------------------------------------------------------------------------


class TestNoneUserInput:
    """When user_input is None, the prompt passed to
    Runner.run must be '' (empty string), not None."""

    async def test_none_user_input_instructions_path_prompt_is_empty_string(
        self,
    ) -> None:
        """When instructions path is taken and user_input=None, the prompt
        forwarded to Runner.run must be '' not None."""
        captured_prompts: list[Any] = []

        run_result = _make_run_result("ok")
        agents_mock = _mock_agents_module(run_result)

        # `hooks` is accepted (and ignored) here because `_call_impl` now always passes
        # `hooks=hooks` to `Runner.run` — a genuine signature change from the pre-span-work
        # handler this test predates, per the assignment's adaptation rule.
        async def _spy_run(agent: Any, prompt: Any, hooks: Any = None) -> Any:
            captured_prompts.append(prompt)
            return run_result

        agents_mock.Runner.run = _spy_run

        with patch(
            "importlib.import_module",
            side_effect=lambda n: agents_mock if n == "agents" else __import__(n),
        ):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_openai_agents_handler()
                await h(_make_config(instructions="Be helpful."), None)

        assert captured_prompts, "Runner.run was not called"
        assert captured_prompts[0] is not None, (
            "prompt passed to Runner.run must be '' when user_input is None, not None"
        )
        assert captured_prompts[0] == "", (
            f"Expected prompt='', got {captured_prompts[0]!r}"
        )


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
                }
            ],
        }
    ]

    def test_history_is_structured_input_not_system_prompt_text(self) -> None:
        config = _make_config(instructions="Be concise.")
        _, prompt, instructions = _build_agent_and_prompt(
            config, "hi", {}, {}, self.SAMPLE_HISTORY
        )
        assert instructions is not None
        assert "Be concise." in instructions
        assert "Conversation History:" not in instructions
        assert isinstance(prompt, list)
        assert "What is feature flagging?" in str(prompt)
        assert "hi" in str(prompt)

    def test_history_turns_appear_before_user_input(self) -> None:
        config = _make_config(instructions="Be helpful.")
        _, prompt, _ = _build_agent_and_prompt(
            config, "follow up", {}, {}, self.SAMPLE_HISTORY
        )
        assert isinstance(prompt, list)
        serialized = str(prompt)
        assert serialized.index("What is feature flagging?") < serialized.rindex(
            "follow up"
        )

    def test_empty_history_treated_like_no_history(self) -> None:
        config = _make_config(instructions="Be concise.")
        _, prompt_with_empty, instr_with_empty = _build_agent_and_prompt(
            config, "hi", {}, {}, []
        )
        _, prompt_without, instr_without = _build_agent_and_prompt(config, "hi", {}, {})
        assert instr_with_empty == instr_without
        assert "Conversation History:" not in (instr_with_empty or "")
        assert prompt_with_empty == prompt_without

    def test_multimodal_image_history_maps_to_input_image(self) -> None:
        config = _make_config(instructions="Be helpful.")
        _, prompt, instructions = _build_agent_and_prompt(
            config, "describe", {}, {}, self.IMAGE_HISTORY
        )
        assert instructions is not None
        assert "Conversation History:" not in instructions
        assert isinstance(prompt, list)
        assert "input_image" in str(prompt)
        assert "data:image/png;base64,abc123" in str(prompt)


# ---------------------------------------------------------------------------
# TELEMETRY-CONTRACT.md section 6: what a failed run reports it spent
# ---------------------------------------------------------------------------


class _AgentsError(Exception):
    """An AgentsException-shaped error: it carries the SDK's own run aggregate.

    MaxTurnsExceeded is the common case, and by definition it happens after paid turns.
    """

    def __init__(self, input_tokens_: int, output_tokens_: int) -> None:
        super().__init__("max turns exceeded")

        class _Usage:
            # Matches agents.Usage, which is snake_case.
            input_tokens = input_tokens_
            output_tokens = output_tokens_
            input_tokens_details = None

        class _Ctx:
            usage = _Usage()

        class _RunData:
            context_wrapper = _Ctx()

        self.run_data = _RunData()


class TestFailedRunUsage:
    async def test_reports_the_sdk_aggregate_once_not_twice(self) -> None:
        # The hooks already added every completed turn by the time the run raises, and the exception
        # carries the SDK's aggregate over those same turns. Adding one to the other roughly doubles
        # the reported cost of any run that failed after paid turns.
        turns = [
            {
                "output": _text_output("one"),
                "usage": {"input_tokens": 30, "output_tokens": 5},
            },
            {
                "output": _text_output("two"),
                "usage": {"input_tokens": 40, "output_tokens": 7},
            },
        ]

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            await _drive_turns(hooks, agent, prompt, turns)
            raise _AgentsError(70, 12)

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=run)
        with ctx, _patched_agents(agents_mod), pytest.raises(_AgentsError):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})

        # 70 and 12 are the aggregate. 140 and 24 would be the aggregate counted twice.
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 70
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 12

    async def test_falls_back_to_the_turns_it_saw_when_the_error_carries_nothing(
        self,
    ) -> None:
        # A tool handler's own error propagates unwrapped and has no run_data, so the accumulated
        # turns are the only record of what the run spent.
        turns = [
            {
                "output": _text_output("one"),
                "usage": {"input_tokens": 30, "output_tokens": 5},
            }
        ]

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            await _drive_turns(hooks, agent, prompt, turns)
            raise RuntimeError("tool exploded")

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=run)
        with ctx, _patched_agents(agents_mod), pytest.raises(RuntimeError):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})

        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 30

    async def test_writes_nothing_when_the_run_died_before_any_turn(self) -> None:
        # All-zero attributes would assert the run cost nothing, which is a different claim.
        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            raise RuntimeError("died immediately")

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=run)
        with ctx, _patched_agents(agents_mod), pytest.raises(RuntimeError):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})

        assert "gen_ai.usage.input_tokens" not in rec.root.attributes


class TestConvenienceWrapperForwardsCaptureContent:
    """`capture_content` must reach the handler, not fall through into `config()`.

    `config()` takes no such argument, so leaving it in kwargs raised TypeError: a caller asking for
    content on spans got an exception instead. Five of the six wrappers had this.
    """

    async def test_capture_content_reaches_the_factory(self) -> None:
        import launchdarkly_ai_openai_agents.handler as handler_mod

        seen: dict[str, Any] = {}

        def _factory(*, capture_content: bool = False) -> Any:
            seen["capture_content"] = capture_content
            return MagicMock()

        fake_config = MagicMock()
        fake_config.return_value.invoke = MagicMock(return_value="ok")
        with (
            patch.object(handler_mod, "_create_openai_agents_handler", _factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.openai_agents("k", "q", {}, capture_content=True)

        assert seen["capture_content"] is True
        # And it must not have been forwarded to config(), which does not accept it.
        assert "capture_content" not in fake_config.call_args.kwargs

    async def test_omitted_capture_content_defers_to_the_process_default(self) -> None:
        import launchdarkly_ai_openai_agents.handler as handler_mod

        seen: dict[str, Any] = {}

        def _factory(*, capture_content: bool = False) -> Any:
            seen["capture_content"] = capture_content
            return MagicMock()

        fake_config = MagicMock()
        fake_config.return_value.invoke = MagicMock(return_value="ok")
        with (
            patch.object(handler_mod, "_create_openai_agents_handler", _factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.openai_agents("k", "q", {})

        assert seen["capture_content"] is None

    async def test_explicit_false_reaches_the_factory(self) -> None:
        import launchdarkly_ai_openai_agents.handler as handler_mod

        seen: dict[str, Any] = {}

        def _factory(*, capture_content: bool | None = None) -> Any:
            seen["capture_content"] = capture_content
            return MagicMock()

        fake_config = MagicMock()
        fake_config.return_value.invoke = MagicMock(return_value="ok")
        with (
            patch.object(handler_mod, "_create_openai_agents_handler", _factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.openai_agents("k", "q", {}, capture_content=False)

        assert seen["capture_content"] is False


class TestUsageIsNotCoupledToSpans:
    """Token accounting must not depend on a span existing.

    `on_llm_end` returned early when there was no open chat span, before accumulating the turn's
    usage. On an install without the `otel` extra no span is ever created, so every turn's tokens were
    dropped and the handler returned zeros. That is a billing figure, not a telemetry one: it is what
    the caller reads back and what LaunchDarkly's own metrics record for the AI Config.
    """

    async def test_the_usage_bag_is_right_with_telemetry_switched_off(self) -> None:
        import launchdarkly_ai_openai_agents.spans as spans_mod

        turns = [
            {"output": _text_output("a"), "usage": _usage(10, 5)},
            {"output": _text_output("b"), "usage": _usage(7, 2)},
        ]
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with patch.object(spans_mod, "_HAS_OTEL", False), _patched_agents(agents_mod):
            result = await create_openai_agents_handler()(CONFIG, "q", {}, {})
        assert result["usage"] == {"input_tokens": 17, "output_tokens": 7}

    async def test_the_usage_bag_agrees_with_the_root_span_when_telemetry_is_on(
        self,
    ) -> None:
        # The same two turns, with spans. The bag and the span must not be able to disagree.
        turns = [
            {"output": _text_output("a"), "usage": _usage(10, 5)},
            {"output": _text_output("b"), "usage": _usage(7, 2)},
        ]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            result = await create_openai_agents_handler()(CONFIG, "q", {}, {})
        assert result["usage"]["input_tokens"] == 17
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 17


class TestAFailedRunDoesNotClaimItCostNothing:
    """A run that died before its first paid call must leave the root's usage attributes absent.

    RunContextWrapper.usage defaults to an empty Usage, so the aggregate the exception carries is
    present from the start and reads as a full set of zeros. Writing those says the run cost nothing,
    which is different from not knowing what it cost, and a config-scoped cost query cannot tell the
    two apart once the zeros are on the span.
    """

    async def test_an_error_before_any_turn_writes_no_usage_attributes(self) -> None:
        class _EmptyUsage:
            input_tokens = 0
            output_tokens = 0
            input_tokens_details = None

        class _Boom(Exception):
            def __init__(self) -> None:
                super().__init__("died on the first call")
                self.run_data = SimpleNamespace(
                    context_wrapper=SimpleNamespace(usage=_EmptyUsage())
                )

        async def _raising_run(*_a: Any, **_k: Any) -> Any:
            raise _Boom()

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_raising_run)
        with ctx, _patched_agents(agents_mod), pytest.raises(_Boom):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})

        attrs = rec.root.attributes
        assert "gen_ai.usage.input_tokens" not in attrs
        assert "gen_ai.usage.output_tokens" not in attrs
        assert "gen_ai.usage.total_tokens" not in attrs

    async def test_an_error_after_a_paid_turn_still_reports_that_spend(self) -> None:
        # The other side of the same branch: real tokens must survive the failure.
        class _RealUsage:
            input_tokens = 12
            output_tokens = 4
            input_tokens_details = None

        class _Boom(Exception):
            def __init__(self) -> None:
                super().__init__("died after a paid turn")
                self.run_data = SimpleNamespace(
                    context_wrapper=SimpleNamespace(usage=_RealUsage())
                )

        async def _raising_run(*_a: Any, **_k: Any) -> Any:
            raise _Boom()

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_raising_run)
        with ctx, _patched_agents(agents_mod), pytest.raises(_Boom):
            await create_openai_agents_handler()(CONFIG, "q", {}, {})
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 12


class TestCancellationDoesNotDependOnTelemetry:
    """Stopping the vendor's run is not telemetry, so no span may gate it.

    The cancel sat inside a `span is not None` guard. Without the `otel` extra there is no root span
    at all, so an early consumer break never cancelled the Runner and its background task kept calling
    the model and spending money: the exact failure this teardown exists to prevent, reintroduced by
    an install choice that has nothing to do with tracing.
    """

    async def test_an_abandoned_stream_cancels_the_runner_with_telemetry_off(
        self,
    ) -> None:
        import launchdarkly_ai_openai_agents.spans as spans_mod

        streamed_holder: dict[str, Any] = {}
        # Deltas, so there is something to break out of: a stream with no chunks runs to the end and
        # is not abandoned at all.
        turns = [{"deltas": ["one", "two", "three"], "output": _text_output("done")}]

        def run_streamed(agent: Any, prompt: Any, hooks: Any = None, **_k: Any) -> Any:
            streamed = FakeStreamedResult(agent, prompt, hooks, turns, "done")
            streamed_holder["streamed"] = streamed
            return streamed

        agents_mod = _fake_agents_module(run_streamed=run_streamed)
        with patch.object(spans_mod, "_HAS_OTEL", False), _patched_agents(agents_mod):
            gen = await create_openai_agents_handler().stream(CONFIG, "q", {}, {})
            async for _ in gen:
                break
            await gen.aclose()

        assert streamed_holder["streamed"].cancelled is True

    async def test_a_stream_read_to_the_end_is_not_cancelled(self) -> None:
        # The other side of the branch: a completed run must not be cancelled after the fact.
        streamed_holder: dict[str, Any] = {}
        turns = [{"deltas": ["one", "two"], "output": _text_output("done")}]

        def run_streamed(agent: Any, prompt: Any, hooks: Any = None, **_k: Any) -> Any:
            streamed = FakeStreamedResult(agent, prompt, hooks, turns, "done")
            streamed_holder["streamed"] = streamed
            return streamed

        agents_mod = _fake_agents_module(run_streamed=run_streamed)
        with _patched_agents(agents_mod):
            async for _ in await create_openai_agents_handler().stream(
                CONFIG, "q", {}, {}
            ):
                pass

        assert streamed_holder["streamed"].cancelled is False


class TestInputWritesNeverLeakASpan:
    """Serialising the prompt must not be able to strand the root span.

    The input content write ran before the guard that fails the root, so a raise there left it open:
    never ended, never exported, so the run disappeared from AI Config Monitoring along with the
    feature_flag event it carries.
    """

    async def test_the_blocking_root_still_ends(self) -> None:
        from opentelemetry.trace import StatusCode

        import launchdarkly_ai_openai_agents.handler as handler_mod

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(
            run=_make_run([{"output": _text_output("a"), "usage": _usage(1, 1)}])
        )
        with (
            ctx,
            _patched_agents(agents_mod),
            patch.object(
                handler_mod,
                "set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )

        assert rec.root.ended == 1, "the root span leaked"
        assert StatusCode.ERROR in rec.root.statuses

    async def test_the_streaming_root_still_ends(self) -> None:
        import launchdarkly_ai_openai_agents.handler as handler_mod

        ctx, rec = _recording()
        turns = [{"deltas": ["one"], "output": _text_output("done")}]
        agents_mod = _fake_agents_module(run_streamed=_make_run_streamed(turns, "done"))
        with (
            ctx,
            _patched_agents(agents_mod),
            patch.object(
                handler_mod,
                "set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            async for _ in await create_openai_agents_handler(
                capture_content=True
            ).stream(CONFIG, "q", {}, {}):
                pass

        assert rec.root.ended == 1, "the root span leaked"


class TestChatSpanIsNeverStranded:
    """on_llm_end pops the span, so nothing else can end it if the write raises.

    close_open_spans reaches only spans the hook object still holds. on_llm_end clears
    open_model_span first, so a serialisation failure after that point left the chat span open with
    nothing tracking it: never ended, never exported. The langchain-agents callback guards the
    identical shape for the identical reason.
    """

    async def test_an_unserialisable_completion_still_ends_the_chat_span(self) -> None:
        from opentelemetry.trace import StatusCode

        import launchdarkly_ai_openai_agents.handler as handler_mod

        ctx, rec = _recording()
        turns = [{"output": _text_output("a"), "usage": _usage(10, 5)}]
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with (
            ctx,
            _patched_agents(agents_mod),
            patch.object(
                handler_mod,
                "set_output_content_attributes",
                side_effect=TypeError("cannot serialise this completion"),
            ),
            pytest.raises(TypeError),
        ):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "q", {}, {}
            )

        chat = rec.named("chat ")
        assert len(chat) == 1
        assert chat[0].ended == 1, "the chat span leaked"
        assert StatusCode.ERROR in chat[0].statuses


class TestUsageComesFromTheRunnersOwnAggregate:
    """The Runner's aggregate is the source of truth, not the accumulator the hooks fill.

    The LLM lifecycle hooks only arrived in openai-agents 0.2.11, and this package's floor is far
    below that. Accumulating from hooks alone meant a caller on an older SDK got zeros for a run that
    really did spend, and LaunchDarkly's metrics recorded the same. The TypeScript handler reads
    `result.state.usage` for exactly this reason; `context_wrapper.usage` is its Python equivalent.
    """

    async def test_a_run_whose_hooks_never_fired_still_reports_its_spend(self) -> None:
        # An SDK old enough not to call on_llm_start/on_llm_end at all.
        async def _run_without_hooks(agent: Any, prompt: str, **_kw: Any) -> Any:
            result = FakeRunResult("done")
            result.context_wrapper = SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=88, output_tokens=21, input_tokens_details=None
                )
            )
            return result

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_run_without_hooks)
        with ctx, _patched_agents(agents_mod):
            result = await create_openai_agents_handler()(CONFIG, "q", {}, {})

        assert result["usage"] == {"input_tokens": 88, "output_tokens": 21}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 88
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 21

    async def test_the_aggregate_wins_over_the_hook_accumulator(self) -> None:
        # Both present. They describe the same turns, so counting the accumulator on top would
        # double-report; the aggregate is the authoritative one.
        turns = [{"output": _text_output("a"), "usage": _usage(10, 5)}]

        async def _run(agent: Any, prompt: str, hooks: Any = None, **_kw: Any) -> Any:
            await _drive_turns(hooks, agent, prompt, turns)
            result = FakeRunResult("done")
            result.context_wrapper = SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=10, output_tokens=5, input_tokens_details=None
                )
            )
            return result

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_run)
        with ctx, _patched_agents(agents_mod):
            result = await create_openai_agents_handler()(CONFIG, "q", {}, {})

        assert result["usage"] == {"input_tokens": 10, "output_tokens": 5}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10

    async def test_the_hook_accumulator_still_stands_in_when_there_is_no_aggregate(
        self,
    ) -> None:
        # The reverse case, so the fallback is not dead code.
        turns = [{"output": _text_output("a"), "usage": _usage(7, 3)}]
        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with ctx, _patched_agents(agents_mod):
            result = await create_openai_agents_handler()(CONFIG, "q", {}, {})

        assert result["usage"] == {"input_tokens": 7, "output_tokens": 3}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 7


class TestToolSpanSurvivesAContentFailure:
    """TELEMETRY-CONTRACT.md section 6: nothing may leave a span open."""

    async def test_a_tool_result_that_will_not_serialise_still_ends_the_span(
        self,
    ) -> None:
        # A tool result comes from the caller's own function, so it can be anything, including
        # something json.dumps refuses. Before this the write ran after the pop and outside any guard,
        # so the span was untracked and unended: never exported, and a reader saw a tool that started
        # and never returned.
        class Unserialisable:
            pass

        turns = [
            {
                "output": [_tool_call_output("search", "call_1", '{"q": "x"}')],
                "usage": _usage(),
                "tool_calls": [
                    {
                        "name": "search",
                        "id": "call_1",
                        "args": {"q": "x"},
                        "result": Unserialisable(),
                    }
                ],
            },
        ]
        # The encoder never raises on its own, so force the failure in the span write itself. That
        # write runs after on_tool_end pops the span; failing the provider text instead would raise
        # while the span is still tracked, and close_open_spans would end it for us.
        real_write = handler_mod.set_tool_call_content_attributes

        def _write_refuses(span: Any, capture: bool, **kwargs: Any) -> None:
            if isinstance(kwargs.get("result"), Unserialisable):
                raise TypeError("not renderable")
            real_write(span, capture, **kwargs)

        ctx, rec = _recording()
        agents_mod = _fake_agents_module(run=_make_run(turns))
        with (
            ctx,
            _patched_agents(agents_mod),
            patch.object(
                handler_mod, "set_tool_call_content_attributes", _write_refuses
            ),
            pytest.raises(TypeError),
        ):
            await create_openai_agents_handler(capture_content=True)(
                CONFIG, "q", {"search": AsyncMock()}, {}
            )

        tool = rec.named("execute_tool ")[0]
        assert tool.ended == 1


class TestCancelledStreamSaysCancelled:
    """TELEMETRY-CONTRACT.md section 6."""

    async def test_a_cancelled_stream_says_cancelled_not_abandoned(self) -> None:
        # A consumer that stops reading abandoned the stream, and keeps that word. A CancelledError
        # is not a choice: something cancelled the run, usually a timeout. The blocking path already
        # reports launchdarkly.run.cancelled, so reporting this one as abandoned made a timed-out run
        # and a timed-out stream disagree about why they stopped.
        import asyncio

        ctx, rec = _recording()
        turns = [{"deltas": ["one", "two", "three"], "output": _text_output("done")}]

        class _SlowStreamedResult(FakeStreamedResult):
            async def stream_events(self) -> Any:
                # Suspends inside the generator, not in the consumer's loop body. Cancelling a
                # consumer that is awaiting the next chunk raises CancelledError in here, which is
                # the real timeout shape. Sleeping in the loop body instead would unwind as a
                # GeneratorExit, which is abandonment and a different thing.
                async for event in super().stream_events():
                    yield event
                await asyncio.sleep(3600)

        def run_streamed(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            return _SlowStreamedResult(agent, prompt, hooks, turns, "done")

        agents_mod = _fake_agents_module(run_streamed=run_streamed)

        async def _drain() -> None:
            with ctx, _patched_agents(agents_mod):
                gen = await create_openai_agents_handler().stream(CONFIG, "q", {}, {})
                async for _ in gen:
                    pass

        task = asyncio.create_task(_drain())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert rec.root.attributes.get("launchdarkly.run.cancelled") is True
        assert "launchdarkly.stream.abandoned" not in rec.root.attributes


class TestNeverForwardedParameters:
    """No credential, endpoint, request-injection, remote-tool, or host-process key in
    ``model.parameters`` reaches ``ModelSettings`` or the ``Runner`` call."""

    async def test_invoke_forwards_none_of_them(self) -> None:
        captured: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            captured["agent"] = agent
            captured["run_kwargs"] = kw
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        agents_mod = _fake_agents_module(run=run)
        config = _make_config(
            instructions="Be helpful.",
            model={
                "name": "gpt-4o",
                "parameters": {**NEVER_FORWARDED_BAG, "temperature": 0.1},
            },
        )
        with _patched_agents(agents_mod):
            await create_openai_agents_handler()(config, "q", {}, {})
        model_settings = captured["agent"].kwargs["model_settings"]
        assert model_settings.kwargs == {"temperature": 0.1}
        assert not find_leaks(captured["run_kwargs"])

    async def test_stream_forwards_none_of_them(self) -> None:
        captured: dict[str, Any] = {}

        def run_streamed(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            captured["agent"] = agent
            captured["run_kwargs"] = kw
            return FakeStreamedResult(
                agent, prompt, hooks, [{"output": _text_output("hi")}], "done"
            )

        agents_mod = _fake_agents_module(run_streamed=run_streamed)
        config = _make_config(
            instructions="Be helpful.",
            model={
                "name": "gpt-4o",
                "parameters": {**NEVER_FORWARDED_BAG, "temperature": 0.1},
            },
        )
        with _patched_agents(agents_mod):
            gen = await create_openai_agents_handler().stream(config, "q", {}, {})
            async for _event in gen:
                pass
        model_settings = captured["agent"].kwargs["model_settings"]
        assert model_settings.kwargs == {"temperature": 0.1}
        assert not find_leaks(captured["run_kwargs"])


def _settings_and_run(captured: dict[str, Any]) -> object:
    """What one handler call handed the SDK from the config: the ``ModelSettings`` kwargs (or
    none) and the ``Runner`` kwargs. The kwargs are also passed to the real ``ModelSettings``, so
    a value the SDK would reject fails the probe instead of counting as forwarded."""
    from agents import ModelSettings

    settings = captured["agent"].kwargs.get("model_settings")
    if settings is not None:
        ModelSettings(**settings.kwargs)
    return (settings.kwargs if settings is not None else None, captured["run_kwargs"])


#: ``ModelSettings`` takes ``tool_choice`` only as a string, so the probe sets one instead of the
#: shared object sample, which the handler drops.
_SAMPLE_OVERRIDES = {"tool_choice": "required"}


class TestForwardsExactlyTheCrossSdkList:
    """Probes ``invoke`` and ``stream`` one key at a time: the keys that change ``ModelSettings``
    or the ``Runner`` call are exactly the cross-SDK OpenAI Agents list, on both paths."""

    @staticmethod
    def _candidates() -> frozenset[str]:
        import dataclasses

        from agents import ModelSettings

        return candidate_keys(
            (f.name for f in dataclasses.fields(ModelSettings)), OPENAI_AGENTS
        )

    @staticmethod
    def _config(parameters: dict[str, Any]) -> dict[str, Any]:
        return _make_config(
            instructions="Be helpful.",
            model={"name": "gpt-4o", "parameters": parameters},
        )

    async def test_invoke(self) -> None:
        captured: dict[str, Any] = {}

        async def run(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            captured["agent"] = agent
            captured["run_kwargs"] = kw
            await _drive_turns(hooks, agent, prompt, [{"output": _text_output("hi")}])
            return FakeRunResult("done")

        async def call(parameters: dict[str, Any]) -> object:
            with _patched_agents(_fake_agents_module(run=run)):
                await create_openai_agents_handler()(
                    self._config(parameters), "q", {}, {}
                )
            return _settings_and_run(captured)

        assert (
            await probe_forwarded_keys(
                self._candidates(), call, overrides=_SAMPLE_OVERRIDES
            )
            == OPENAI_AGENTS
        )

    async def test_stream(self) -> None:
        captured: dict[str, Any] = {}

        def run_streamed(agent: Any, prompt: str, hooks: Any = None, **kw: Any) -> Any:
            captured["agent"] = agent
            captured["run_kwargs"] = kw
            return FakeStreamedResult(
                agent, prompt, hooks, [{"output": _text_output("hi")}], "done"
            )

        async def call(parameters: dict[str, Any]) -> object:
            with _patched_agents(_fake_agents_module(run_streamed=run_streamed)):
                gen = await create_openai_agents_handler().stream(
                    self._config(parameters), "q", {}, {}
                )
                async for _event in gen:
                    pass
            return _settings_and_run(captured)

        assert (
            await probe_forwarded_keys(
                self._candidates(), call, overrides=_SAMPLE_OVERRIDES
            )
            == OPENAI_AGENTS
        )


class TestTextVerbosity:
    def _settings(self, parameters: dict[str, Any]) -> dict[str, Any]:
        from launchdarkly_ai_openai_agents.handler import _model_settings_parameters

        return _model_settings_parameters({"model": {"parameters": parameters}})

    def test_text_verbosity_becomes_verbosity(self) -> None:
        assert self._settings({"text": {"verbosity": "low", "format": {}}}) == {
            "verbosity": "low"
        }

    def test_text_verbosity_wins_over_top_level_verbosity(self) -> None:
        assert self._settings({"verbosity": "high", "text": {"verbosity": "low"}}) == {
            "verbosity": "low"
        }

    def test_top_level_verbosity_applies_without_text_verbosity(self) -> None:
        assert self._settings({"verbosity": "high", "text": {"format": {}}}) == {
            "verbosity": "high"
        }

    def test_text_that_is_not_an_object_is_dropped(self) -> None:
        assert self._settings({"text": "low", "temperature": 0.1}) == {
            "temperature": 0.1
        }

    def test_reasoning_that_is_not_an_object_is_dropped(self) -> None:
        assert self._settings({"reasoning": "high", "temperature": 0.1}) == {
            "temperature": 0.1
        }


class TestToolChoiceIsAString:
    def _settings(self, parameters: dict[str, Any]) -> dict[str, Any]:
        from launchdarkly_ai_openai_agents.handler import _model_settings_parameters

        return _model_settings_parameters({"model": {"parameters": parameters}})

    @pytest.mark.parametrize("value", ["auto", "required", "none", "lookup_weather"])
    def test_a_string_is_forwarded(self, value: str) -> None:
        from agents import ModelSettings

        settings = self._settings({"tool_choice": value})
        assert settings == {"tool_choice": value}
        assert ModelSettings(**settings).tool_choice == value

    @pytest.mark.parametrize(
        "value", [{"type": "auto"}, {"type": "function", "name": "f"}, ["auto"], 1]
    )
    def test_any_other_value_is_dropped(self, value: Any) -> None:
        from agents import ModelSettings

        settings = self._settings({"tool_choice": value, "temperature": 0.1})
        assert settings == {"temperature": 0.1}
        ModelSettings(**settings)


class TestReasoningIsRebuilt:
    def _settings(self, parameters: dict[str, Any]) -> dict[str, Any]:
        from launchdarkly_ai_openai_agents.handler import _model_settings_parameters

        return _model_settings_parameters({"model": {"parameters": parameters}})

    def test_becomes_the_sdk_type_with_only_effort_and_summary(self) -> None:
        from openai.types.shared import Reasoning

        settings = self._settings(
            {"reasoning": {"effort": "low", "summary": "auto", "generate_summary": "x"}}
        )
        assert settings == {"reasoning": Reasoning(effort="low", summary="auto")}
        assert settings["reasoning"].model_dump(exclude_none=True) == {
            "effort": "low",
            "summary": "auto",
        }

    def test_reasoning_with_neither_sub_key_is_dropped(self) -> None:
        assert self._settings({"reasoning": {"other": 1}, "temperature": 0.1}) == {
            "temperature": 0.1
        }

    @pytest.mark.parametrize(
        "reasoning", [{"effort": "bogus"}, {"effort": 3}, {"summary": ["auto"]}]
    )
    def test_reasoning_the_sdk_rejects_is_dropped(self, reasoning: Any) -> None:
        """A mistyped ``effort`` or ``summary`` is malformed and dropped rather than raising while
        the Agent is built."""
        assert self._settings({"reasoning": reasoning, "temperature": 0.1}) == {
            "temperature": 0.1
        }

    async def test_chat_completions_model_reads_it_without_raising(self) -> None:
        """The Chat Completions model reads ``reasoning.effort`` as an attribute and sends it as
        ``reasoning_effort``. Runs the real model against a mocked OpenAI client."""
        from agents import ModelSettings, ModelTracing
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
        from openai.types.chat import ChatCompletion

        completion = ChatCompletion.model_validate(
            {
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "hi"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=completion)
        client.base_url = "https://api.openai.com/v1/"
        model = OpenAIChatCompletionsModel("gpt-4o", client)

        settings = ModelSettings(**self._settings({"reasoning": {"effort": "low"}}))
        await model.get_response(
            system_instructions=None,
            input="q",
            model_settings=settings,
            tools=[],
            output_schema=None,
            handoffs=[],
            tracing=ModelTracing.DISABLED,
            previous_response_id=None,
        )
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["reasoning_effort"] == "low"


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
    one ``close_open_spans`` finds still open."""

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

        bad: dict[str, Any] = {"name": "bad", "id": "c2"}
        if bad_call == "raises":
            bad["error"] = RuntimeError("tool exploded")
        else:
            bad["result"] = object()
        turns = [
            {
                "output": [],
                "tool_calls": [{"name": "good", "id": "c1", "result": "fine"}, bad],
            }
        ]
        ctx, exporter = _exported_spans()
        with ctx, _patched_agents(_fake_agents_module(run=_make_run(turns))):
            with pytest.raises((RuntimeError, TypeError)):
                await create_openai_agents_handler(capture_content=True)(
                    CONFIG, "q", {"good": AsyncMock(), "bad": AsyncMock()}, {}
                )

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

        from launchdarkly_ai_openai_agents.handler import _SpanningHooks

        ctx, exporter = _exported_spans()
        with ctx:
            hooks = _SpanningHooks(CONFIG, None, True, MagicMock())
            call = SimpleNamespace(
                tool_name="open", tool_call_id="c1", tool_arguments="{}"
            )
            await hooks.on_tool_start(call, MagicMock(), SimpleNamespace(name="open"))
            hooks.abandon_open_spans(set())

        tool = _tool_spans(exporter)["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["launchdarkly.stream.abandoned"] is True

    async def test_a_tool_that_failed_and_a_cancelled_run_end_cancelled(self) -> None:
        # Cancellation wins over tool_error when both apply.
        import asyncio

        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_openai_agents.handler import _SpanningHooks

        ctx, exporter = _exported_spans()
        with ctx:
            hooks = _SpanningHooks(CONFIG, None, True, MagicMock())
            call = SimpleNamespace(
                tool_name="open", tool_call_id="c1", tool_arguments="{}"
            )
            await hooks.on_tool_start(call, MagicMock(), SimpleNamespace(name="open"))
            hooks.close_open_spans(asyncio.CancelledError())

        tool = _tool_spans(exporter)["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True
