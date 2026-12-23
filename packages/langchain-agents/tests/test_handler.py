"""
Tests for launchdarkly-ai-langchain-agents handler.
Covers the generic handler tests and the LangChain span name.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pydantic
import pytest
from langchain_anthropic import ChatAnthropic as _REAL_CHAT_ANTHROPIC
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI as _REAL_CHAT_OPENAI

import launchdarkly_ai_langchain_agents.handler as handler_mod
import launchdarkly_ai_langchain_agents.spans as spans_mod
from launchdarkly_ai_langchain_agents.handler import (
    _build_initial_messages,
    _extract_system_prompt,
    create_langchain_agents_handler,
)

# ``langchain_aws`` is not a dependency of this package's test environment, so a mocked
# ``ChatBedrockConverse`` gets a minimal hand-built ``model_fields`` shape (field name -> a
# duck-typed stand-in exposing ``.alias``/``.validation_alias``, just like a real pydantic
# ``FieldInfo``) covering the parameters these tests actually forward.
_FAKE_BEDROCK_FIELDS = {
    "temperature": SimpleNamespace(alias=None, validation_alias=None),
    "top_p": SimpleNamespace(alias=None, validation_alias=None),
    "max_tokens": SimpleNamespace(alias=None, validation_alias=None),
}

# ---------------------------------------------------------------------------
# Helpers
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


def _make_config(**kwargs: Any) -> dict[str, Any]:
    base = {"model": {"name": "gpt-4o"}, "provider": {"name": "LangChain"}}
    base.update(kwargs)
    return base


def _make_ai_msg(
    content: Any = "answer", input_tokens: int = 10, output_tokens: int = 5
) -> Any:
    msg = MagicMock()
    msg.content = content
    msg.type = "ai"
    msg.usage_metadata = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    return msg


def _make_langchain_mock(response: str = "answer") -> Any:
    """Returns a mock LangChain-like module."""
    ai_msg = _make_ai_msg(response)
    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=ai_msg)
    mock_llm.astream = AsyncMock(return_value=_empty_astream())

    lc_msgs = MagicMock()
    lc_msgs.HumanMessage = MagicMock(
        side_effect=lambda c: MagicMock(content=c, type="human")
    )
    lc_msgs.AIMessage = MagicMock(side_effect=lambda c: MagicMock(content=c, type="ai"))
    lc_msgs.SystemMessage = MagicMock(
        side_effect=lambda c: MagicMock(content=c, type="system")
    )

    mock_agent = AsyncMock()
    mock_agent.ainvoke = AsyncMock(return_value={"messages": [ai_msg]})

    mock_langchain_agents = MagicMock()
    mock_langchain_agents.create_agent = MagicMock(return_value=mock_agent)

    lc_tools = MagicMock()
    lc_tools.tool = MagicMock(side_effect=lambda name, fn=None, **kw: fn)

    return {
        "langchain.agents": mock_langchain_agents,
        "langchain_core.messages": lc_msgs,
        "langchain_core.tools": lc_tools,
        "langchain_openai": MagicMock(ChatOpenAI=MagicMock(return_value=mock_llm)),
        "_agent": mock_agent,
        "_llm": mock_llm,
        "_ai_msg": ai_msg,
    }


async def _empty_astream() -> AsyncIterator[Any]:
    return
    yield


def _patch_lc(mocks: dict[str, Any]) -> Any:
    _skip = {"_agent", "_llm", "_ai_msg"}

    def _side_effect(name: str) -> Any:
        if name in mocks and name not in _skip:
            return mocks[name]
        # Stub out packages that aren't installed in the test environment
        if name in ("langchain", "langchain_openai"):
            return MagicMock()
        return __import__(name)

    return patch("importlib.import_module", side_effect=_side_effect)


# ---------------------------------------------------------------------------
# Agent creation API (Python: create_agent from langchain.agents)
# ---------------------------------------------------------------------------


class TestAgentCreationAPI:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_calls_create_agent_not_create_react_agent(
        self, streaming: bool
    ) -> None:
        """Both paths call create_agent from langchain.agents with system_prompt=,
        never LangGraph's deprecated create_react_agent."""
        mocks = _make_langchain_mock("answer")
        mocks["_agent"].astream = MagicMock(return_value=_empty_astream())
        create_agent = mocks["langchain.agents"].create_agent
        prebuilt = MagicMock()
        prebuilt.create_react_agent = MagicMock(
            side_effect=AssertionError("deprecated create_react_agent was called")
        )
        mocks["langgraph.prebuilt"] = prebuilt

        with _patch_lc(mocks), patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_langchain_agents_handler(llm=MagicMock())
            if streaming:
                assert h.stream is not None
                async for _ in await h.stream(
                    _make_config(instructions="Be helpful."), "hi"
                ):
                    pass
            else:
                await h(_make_config(instructions="Be helpful."), "hi")

        create_agent.assert_called_once()
        assert create_agent.call_args.kwargs.get("system_prompt") == "Be helpful."
        assert "prompt" not in create_agent.call_args.kwargs
        prebuilt.create_react_agent.assert_not_called()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestFactory:
    def test_returns_callable(self) -> None:
        h = create_langchain_agents_handler()
        assert callable(h)

    def test_attaches_provides_for(self) -> None:
        h = create_langchain_agents_handler()
        assert hasattr(h, "provides_for")

    def test_provides_for_values_are_correct(self) -> None:
        h = create_langchain_agents_handler()
        assert h.provides_for == ("*", "agent")

    def test_providers_is_unset_by_default(self) -> None:
        h = create_langchain_agents_handler()
        assert h.providers is None

    def test_providers_scopes_the_wildcard(self) -> None:
        h = create_langchain_agents_handler(providers=["Bedrock"])
        assert h.provides_for == ("*", "agent")
        assert h.providers == ("Bedrock",)

    def test_empty_providers_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="providers"):
            create_langchain_agents_handler(providers=[])

    def test_multiple_calls_return_independent_instances(self) -> None:
        h1 = create_langchain_agents_handler()
        h2 = create_langchain_agents_handler()
        assert h1 is not h2

    @pytest.mark.asyncio
    async def test_returns_text_from_mixed_thinking_and_text_blocks(self) -> None:
        mocks = _make_langchain_mock()
        mocks["_ai_msg"].content = [
            {"type": "thinking", "thinking": "internal reasoning"},
            {"type": "text", "text": "visible answer"},
        ]
        with _patch_lc(mocks), patch.object(spans_mod, "_HAS_OTEL", False):
            result = await create_langchain_agents_handler(llm=MagicMock())(
                _make_config(), "q"
            )
        assert result["output"] == "visible answer"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    def test_path_a_instructions(self) -> None:
        config = _make_config(instructions="Be helpful.")
        system = _extract_system_prompt(config, {})
        assert system == "Be helpful."

    def test_path_a_variable_substitution(self) -> None:
        config = _make_config(instructions="Hello {{name}}!")
        system = _extract_system_prompt(config, {"name": "Alice"})
        assert system == "Hello Alice!"

    def test_path_a_unresolved_placeholder_preserved(self) -> None:
        config = _make_config(instructions="Hello {{name}}!")
        system = _extract_system_prompt(config, {})
        assert "{{name}}" in (system or "")

    def test_path_b_messages_system_extracted(self) -> None:
        config = _make_config(
            messages=[
                {"role": "system", "content": "System msg."},
                {"role": "user", "content": "hello"},
            ]
        )
        system = _extract_system_prompt(config, {})
        assert "System msg." in (system or "")

    def test_path_b_variable_substitution_in_messages(self) -> None:
        config = _make_config(messages=[{"role": "user", "content": "I am {{name}}"}])
        _mocks = _make_langchain_mock()

        lc_msgs = MagicMock()
        lc_msgs.HumanMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="human")
        )
        lc_msgs.AIMessage = MagicMock()
        lc_msgs.SystemMessage = MagicMock()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: (
                lc_msgs if n == "langchain_core.messages" else __import__(n)
            ),
        ):
            msgs = _build_initial_messages(config, "q", {"name": "Bob"})
        # Verify the variable was substituted
        all_content = " ".join(m.content for m in msgs)
        assert "Bob" in all_content

    def test_path_b_user_input_not_duplicated_when_last_msg_is_user(self) -> None:
        config = _make_config(messages=[{"role": "user", "content": "old"}])
        lc_msgs = MagicMock()
        lc_msgs.HumanMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="human")
        )
        lc_msgs.AIMessage = MagicMock()

        with patch(
            "importlib.import_module",
            side_effect=lambda n: (
                lc_msgs if n == "langchain_core.messages" else __import__(n)
            ),
        ):
            msgs = _build_initial_messages(config, "new input", {})
        assert len(msgs) == 1
        assert msgs[0].content == "old"

    def test_path_b_user_input_appended_when_last_msg_is_assistant(self) -> None:
        config = _make_config(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        )
        lc_msgs = MagicMock()
        lc_msgs.HumanMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="human")
        )
        lc_msgs.AIMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="ai")
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: (
                lc_msgs if n == "langchain_core.messages" else __import__(n)
            ),
        ):
            msgs = _build_initial_messages(config, "new input", {})
        all_content = " ".join(m.content for m in msgs)
        assert "new input" in all_content

    def test_path_c_empty_user_input_no_throw(self) -> None:
        config = _make_config(instructions="help")
        lc_msgs = MagicMock()
        lc_msgs.HumanMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="human")
        )
        with patch(
            "importlib.import_module",
            side_effect=lambda n: (
                lc_msgs if n == "langchain_core.messages" else __import__(n)
            ),
        ):
            msgs = _build_initial_messages(config, "", {})
        assert any(m.content == "" for m in msgs)

    def test_path_c_instructions_takes_priority_over_messages(self) -> None:
        config = _make_config(
            instructions="Use instructions.",
            messages=[{"role": "system", "content": "Use messages."}],
        )
        system = _extract_system_prompt(config, {})
        assert system == "Use instructions."


# ---------------------------------------------------------------------------
# Tool conversion
# ---------------------------------------------------------------------------


class TestToolConversion:
    @pytest.mark.asyncio
    async def test_all_fields_forwarded(self) -> None:
        mocks = _make_langchain_mock()
        captured: list[dict[str, Any]] = []

        def _capture_tool(
            name: Any, fn: Any = None, description: str = "", args_schema: Any = None
        ) -> Any:
            captured.append({"name": name, "description": description})
            return fn

        mocks["langchain_core.tools"].tool = MagicMock(side_effect=_capture_tool)

        with _patch_lc(mocks):
            h = create_langchain_agents_handler(
                llm=MagicMock(ainvoke=AsyncMock(return_value=mocks["_ai_msg"]))
            )
            config = _make_config(
                tools={"my-tool": {"description": "does stuff", "parameters": {}}}
            )
            await h(config, "hi", {"my-tool": AsyncMock(return_value="ok")})

        names = [c["name"] for c in captured]
        assert "my-tool" in names

    @pytest.mark.asyncio
    async def test_multiple_tools_all_included(self) -> None:
        mocks = _make_langchain_mock()
        captured: list[str] = []

        def _capture_tool(name: Any, fn: Any = None, **kw: Any) -> Any:
            captured.append(name)
            return fn

        mocks["langchain_core.tools"].tool = MagicMock(side_effect=_capture_tool)

        with _patch_lc(mocks):
            h = create_langchain_agents_handler(
                llm=MagicMock(ainvoke=AsyncMock(return_value=mocks["_ai_msg"]))
            )
            config = _make_config(
                tools={
                    "tool-a": {"description": "a", "parameters": {}},
                    "tool-b": {"description": "b", "parameters": {}},
                }
            )
            await h(config, "hi", {"tool-a": AsyncMock(), "tool-b": AsyncMock()})

        assert "tool-a" in captured
        assert "tool-b" in captured

    @pytest.mark.asyncio
    async def test_empty_tools_no_tools_sent(self) -> None:
        mocks = _make_langchain_mock()
        captured_tools: list[Any] = []

        def _capture_tool(fn: Any, **kw: Any) -> Any:
            captured_tools.append(kw)
            return fn

        mocks["langchain_core.tools"].tool = MagicMock(side_effect=_capture_tool)

        with _patch_lc(mocks):
            h = create_langchain_agents_handler(
                llm=MagicMock(ainvoke=AsyncMock(return_value=mocks["_ai_msg"]))
            )
            await h(_make_config(), "hi")

        assert len(captured_tools) == 0


# ---------------------------------------------------------------------------
# Tool execution loop
# ---------------------------------------------------------------------------


def _built_tool(config_tools: dict[str, Any], handlers: dict[str, Any]) -> Any:
    """The LangChain tool callable ``_build_agent_tools`` registers for the first tool."""
    mocks = _make_langchain_mock()
    captured: list[Any] = []

    def _capture_tool(_name: Any, fn: Any = None, **_kw: Any) -> Any:
        captured.append(fn)
        return fn

    mocks["langchain_core.tools"].tool = MagicMock(side_effect=_capture_tool)
    with _patch_lc(mocks):
        from launchdarkly_ai_langchain_agents.handler import _build_agent_tools

        _build_agent_tools(config_tools, handlers)
    assert captured, "tool was not registered"
    return captured[0]


class TestToolExecutionLoop:
    @pytest.mark.asyncio
    async def test_a_config_tool_with_no_handler_is_not_offered(self) -> None:
        mocks = _make_langchain_mock()
        captured_fns: list[Any] = []

        def _capture_tool(name: Any, fn: Any = None, **kw: Any) -> Any:
            captured_fns.append(fn)
            return fn

        mocks["langchain_core.tools"].tool = MagicMock(side_effect=_capture_tool)

        with _patch_lc(mocks):
            config = _make_config(
                tools={"my-tool": {"description": "d", "parameters": {}}}
            )
            from launchdarkly_ai_langchain_agents.handler import _build_agent_tools

            built = _build_agent_tools(config["tools"], {})  # no handler registered

        # The model never learns of a tool nothing implements, so it cannot call it.
        assert built == []
        assert captured_fns == []

    @pytest.mark.asyncio
    async def test_native_tool_is_not_registered(self) -> None:
        # Offline evaluations pass a NativeTool through unwrapped; it is never a function tool.
        from launchdarkly_ai_server import NativeTool

        mocks = _make_langchain_mock()
        mocks["langchain_core.tools"].tool = MagicMock()
        with _patch_lc(mocks):
            from launchdarkly_ai_langchain_agents.handler import _build_agent_tools

            tools = _build_agent_tools(
                {"web-search": {"description": "d", "parameters": {}}},
                {"web-search": NativeTool("WebSearch")},
            )
        assert tools == []
        mocks["langchain_core.tools"].tool.assert_not_called()

    @pytest.mark.asyncio
    async def test_tool_handler_throws_propagates(self) -> None:
        mocks = _make_langchain_mock()
        captured_fns: list[Any] = []

        def _capture_tool(name: Any, fn: Any = None, **kw: Any) -> Any:
            captured_fns.append(fn)
            return fn

        mocks["langchain_core.tools"].tool = MagicMock(side_effect=_capture_tool)

        async def _bad_handler(args: Any) -> str:
            raise RuntimeError("tool error")

        with _patch_lc(mocks):
            from launchdarkly_ai_langchain_agents.handler import _build_agent_tools

            _build_agent_tools(
                {"my-tool": {"description": "d", "parameters": {}}},
                {"my-tool": _bad_handler},
            )

        if captured_fns:
            with pytest.raises(RuntimeError, match="tool error"):
                await captured_fns[0](key="val")

    @pytest.mark.asyncio
    async def test_sync_handler_returns_string(self) -> None:
        """Direct ``_build_agent_tools`` call (skips ``wrap_tool_handlers``).

        On the normal invoke/stream path, user handlers are wrapped async before
        they reach here, so the production failure was primarily ``__handoff_*``
        tools (and native-graph handlers that also bypass wrapping).
        """

        def sync_handler(args: dict[str, Any]) -> str:
            assert args == {"city": "Paris"}
            return "sunny"

        tool = _built_tool(
            {"weather": {"description": "d", "parameters": {}}},
            {"weather": sync_handler},
        )
        assert await tool(city="Paris") == "sunny"

    @pytest.mark.asyncio
    async def test_async_handler_is_awaited(self) -> None:
        seen: dict[str, Any] = {}

        async def async_handler(args: dict[str, Any]) -> str:
            seen["args"] = args
            return "awaited"

        tool = _built_tool(
            {"lookup": {"description": "d", "parameters": {}}},
            {"lookup": async_handler},
        )
        assert await tool(q="hi") == "awaited"
        assert seen["args"] == {"q": "hi"}

    @pytest.mark.asyncio
    async def test_handoff_handler_records_destination(self) -> None:
        chosen: list[str] = []

        def handoff(_args: dict[str, Any]) -> str:
            if not chosen:
                chosen.append("billing")
            return (
                "Handoff to billing recorded. billing takes over when your turn ends. "
                "Finish your own part, then end your turn. Do not answer for billing."
            )

        tool = _built_tool(
            {"__handoff_billing": {"description": "transfer", "parameters": {}}},
            {"__handoff_billing": handoff},
        )
        assert await tool() == (
            "Handoff to billing recorded. billing takes over when your turn ends. "
            "Finish your own part, then end your turn. Do not answer for billing."
        )
        assert chosen == ["billing"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sync", [True, False])
    async def test_handler_exception_propagates(self, sync: bool) -> None:
        def sync_handler(_args: dict[str, Any]) -> str:
            raise RuntimeError("sync tool error")

        async def async_handler(_args: dict[str, Any]) -> str:
            raise RuntimeError("async tool error")

        handler = sync_handler if sync else async_handler
        tool = _built_tool(
            {"my-tool": {"description": "d", "parameters": {}}},
            {"my-tool": handler},
        )
        match = "sync tool error" if sync else "async tool error"
        with pytest.raises(RuntimeError, match=match):
            await tool(key="val")

    @pytest.mark.asyncio
    async def test_invoke_and_stream_run_sync_handoff(self) -> None:
        """Invoke and stream both install tools from ``_build_agent_tools``."""
        recorded: list[str] = []

        def handoff(_args: dict[str, Any]) -> str:
            recorded.append("billing")
            return "Handoff to billing recorded."

        config = _make_config(
            instructions="route",
            tools={"__handoff_billing": {"description": "transfer", "parameters": {}}},
        )
        handlers = {"__handoff_billing": handoff}

        async def _drive(stream: bool) -> None:
            mocks = _make_langchain_mock()
            built: dict[str, Any] = {}

            def _create(_model: Any, tools: list[Any], **_kwargs: Any) -> Any:
                built["tools"] = tools
                return mocks["_agent"]

            mocks["langchain.agents"].create_agent = MagicMock(side_effect=_create)

            async def _call_handoff() -> str:
                assert built.get("tools"), "route did not receive built tools"
                return await built["tools"][0]()

            async def _ainvoke(*_a: Any, **_kw: Any) -> dict[str, Any]:
                built["text"] = await _call_handoff()
                return {"messages": [mocks["_ai_msg"]]}

            async def _astream(*_a: Any, **_kw: Any) -> AsyncIterator[Any]:
                built["text"] = await _call_handoff()
                yield {"agent": {"messages": [mocks["_ai_msg"]]}}

            mocks["_agent"].ainvoke = _ainvoke
            mocks["_agent"].astream = _astream

            with _patch_lc(mocks), patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_langchain_agents_handler(llm=MagicMock())
                if stream:
                    async for _event in await h.stream(config, "hi", handlers):
                        pass
                else:
                    await h(config, "hi", handlers)

            assert built["text"] == "Handoff to billing recorded."

        with patch.object(
            handler_mod, "_build_agent_tools", wraps=handler_mod._build_agent_tools
        ) as build_tools:
            await _drive(False)
            await _drive(True)
            assert build_tools.call_count == 2

        assert recorded == ["billing", "billing"]

    @pytest.mark.asyncio
    async def test_no_tools_in_config_handler_never_invoked(self) -> None:
        mocks = _make_langchain_mock()
        handler_fn = AsyncMock(return_value="ok")

        with _patch_lc(mocks):
            h = create_langchain_agents_handler(
                llm=MagicMock(ainvoke=AsyncMock(return_value=mocks["_ai_msg"]))
            )
            await h(_make_config(), "hi", {"my-tool": handler_fn})

        handler_fn.assert_not_called()


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


class _FakeToolModel(BaseChatModel):
    """A real ``BaseChatModel`` (so ``create_agent`` accepts it) that returns canned replies
    in sequence and never touches the network. ``bind_tools`` is required by the agent graph and
    the base class raises ``NotImplementedError`` for it.
    """

    replies: list[Any] = pydantic.Field(default_factory=list)
    fail_after: int | None = None
    fail_with: Exception | None = None
    hang: bool = False
    calls: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        raise NotImplementedError

    async def _agenerate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        import asyncio

        from langchain_core.outputs import ChatGeneration, ChatResult

        if self.hang:
            await asyncio.sleep(3600)
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise self.fail_with or RuntimeError("model down")
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @property
    def _llm_type(self) -> str:
        return "fake-tool-model"


class _BindingModel(_FakeToolModel):
    bound_names: dict[str, str] = pydantic.Field(default_factory=dict)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bound_names = {tool.description: tool.name for tool in tools}
        return self


async def _bound_tool_names(
    provider: str,
    model: str,
    keys: tuple[str, ...],
    offered: tuple[str, ...] | None = None,
) -> dict[str, str]:
    config = _make_config(
        provider={"name": provider},
        model={"name": model},
        tools={
            key: {
                "description": f"Tool for {key!r}",
                "parameters": {"type": "object"},
            }
            for key in keys
        },
    )
    llm = _BindingModel(replies=[_ai_message("done")])
    shown = keys if offered is None else offered
    await create_langchain_agents_handler(llm)(
        config, "q", dict.fromkeys(shown, AsyncMock())
    )
    return {key: llm.bound_names[f"Tool for {key!r}"] for key in shown}


class TestNovaToolBinding:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "expected",
        [
            {"get-available-slots": "get_available_slots"},
            {"a.b.c": "a_b_c", "get slots": "get_slots", "1-tool": "1_tool"},
            {"café-lookup": "caf__lookup", "emoji😀x": "emoji_x"},
            {"": "tool"},
            {"a" * 70: "a" * 64},
            {"a" * 70: "a" * 64, "a" * 70 + "-x": "a" * 62 + "_2"},
            {"Get-Slots": "Get_Slots", "get-slots": "get_slots"},
            {"get-slots": "get_slots_2", "get_slots": "get_slots"},
            {
                "a b": "a_b_3",
                "a-b": "a_b_4",
                "a.b": "a_b_5",
                "a_b": "a_b",
                "a_b_2": "a_b_2",
            },
            {"x.y": "x_y_2", "x-y": "x_y"},
            {"a😀": "a__2", "a\uffff": "a_"},
        ],
    )
    async def test_nova_name_table(self, expected: dict[str, str]) -> None:
        for keys in (tuple(expected), tuple(reversed(expected))):
            assert (
                await _bound_tool_names("Bedrock", "amazon.nova-pro-v1:0", keys)
                == expected
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("keys", "offered", "expected"),
        [
            # Aliases go out in sorted order, so "-" claims the shared alias before ".".
            (("a.b", "a-b"), ("a.b",), {"a.b": "a_b"}),
            (("a-b", "a_b"), ("a-b",), {"a-b": "a_b"}),
            (("get.slots", "get-slots"), ("get.slots",), {"get.slots": "get_slots"}),
            (("a.b", "a-b"), ("a.b", "a-b"), {"a.b": "a_b_2", "a-b": "a_b"}),
        ],
    )
    async def test_nova_alias_ignores_tools_that_are_not_offered(
        self, keys: tuple[str, ...], offered: tuple[str, ...], expected: dict[str, str]
    ) -> None:
        assert (
            await _bound_tool_names("Bedrock", "amazon.nova-pro-v1:0", keys, offered)
            == expected
        )

    @pytest.mark.asyncio
    async def test_nova_alias_ignores_tools_that_are_not_offered_when_streaming(
        self,
    ) -> None:
        mocks = _make_langchain_mock()
        mocks["_agent"].astream = MagicMock(return_value=_empty_astream())
        config = _make_config(
            provider={"name": "Bedrock"},
            model={"name": "amazon.nova-pro-v1:0"},
            tools={
                key: {"description": key, "parameters": {"type": "object"}}
                for key in ("a.b", "a-b")
            },
        )

        with _patch_lc(mocks), patch.object(spans_mod, "_HAS_OTEL", False):
            h = create_langchain_agents_handler(llm=MagicMock())
            assert h.stream is not None
            async for _ in await h.stream(config, "hi", {"a.b": AsyncMock()}):
                pass

        built = [
            call.args[0] for call in mocks["langchain_core.tools"].tool.call_args_list
        ]
        assert built == ["a_b"]

    @pytest.mark.asyncio
    async def test_nova_alias_offered_only_matches_every_key_when_all_offered(
        self,
    ) -> None:
        keys = ("a.b", "a-b", "a b", "a_b", "ok")
        every = await _bound_tool_names("Bedrock", "amazon.nova-pro-v1:0", keys)
        assert (
            await _bound_tool_names("Bedrock", "amazon.nova-pro-v1:0", keys, keys)
            == every
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider", "model", "expected"),
        [
            ("Bedrock", "amazon.nova-pro-v1:0", "get_slots"),
            ("Bedrock", "us.amazon.nova-pro-v1:0", "get_slots"),
            ("Bedrock", "eu.amazon.nova-pro-v1:0", "get_slots"),
            ("Bedrock", "apac.amazon.nova-pro-v1:0", "get_slots"),
            ("Bedrock", "global.amazon.nova-pro-v1:0", "get_slots"),
            (
                "Bedrock",
                "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-pro-v1:0",
                "get_slots",
            ),
            (
                "Bedrock",
                "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.amazon.nova-pro-v1:0",
                "get_slots",
            ),
            ("Bedrock", "amazon.titan-text-express-v1", "get-slots"),
            ("Bedrock", "anthropic.claude-3-haiku-20240307-v1:0", "get-slots"),
            ("Bedrock", "supernova", "get-slots"),
            ("Bedrock", "amazon.novacustom", "get-slots"),
            ("OpenAI", "amazon.nova-pro-v1:0", "get-slots"),
        ],
    )
    async def test_nova_detection(
        self, provider: str, model: str, expected: str
    ) -> None:
        assert await _bound_tool_names(provider, model, ("get-slots",)) == {
            "get-slots": expected
        }


def _ai_message(
    content: Any = "",
    input_tokens: int = 10,
    output_tokens: int = 5,
    tool_calls: list[dict[str, Any]] | None = None,
    response_metadata: dict[str, Any] | None = None,
) -> Any:
    from langchain_core.messages import AIMessage

    return AIMessage(
        content=content,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        tool_calls=tool_calls or [],
        response_metadata=response_metadata or {},
    )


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

    A single MagicMock cannot see a span tree at all: every span would be the same object, so a
    parent and its children would be indistinguishable.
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
    """Patches the tracer that ``spans.py`` holds, and yields the recorder.

    ``AsyncCallbackHandler`` (the base class of ``SpanCallbackHandler``) stays real: LangChain's own
    callback machinery decides when ``on_chat_model_start`` / ``on_llm_end`` / ``on_tool_start`` /
    ``on_tool_end`` fire, and that dispatch is exactly what these tests need to prove, not something
    to mock away.
    """
    import launchdarkly_ai_langchain_agents.spans as spans_mod

    recorder = SpanRecorder()
    return patch.object(spans_mod, "trace", recorder), recorder


BASE_CONFIG: dict[str, Any] = {
    "model": {"name": "gpt-4o"},
    "provider": {"name": "OpenAI"},
    "instructions": "You are helpful.",
}

TOOL_CONFIG: dict[str, Any] = {
    **BASE_CONFIG,
    "tools": {
        "search": {
            "description": "search the web",
            "parameters": {"type": "object", "properties": {}},
        }
    },
}


class TestSpanTree:
    """TELEMETRY-CONTRACT.md section 1. A real langgraph agent and a real LangChain callback
    dispatch, against a tracer this file controls."""

    @pytest.mark.asyncio
    async def test_opens_a_root_span_named_invoke_agent(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("Hello!")])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert rec.root.name == "invoke_agent"
        assert rec.root.attributes["gen_ai.operation.name"] == "invoke_agent"

    @pytest.mark.asyncio
    async def test_emits_one_chat_child_per_model_turn(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("Hello!")])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        chats = rec.named("chat ")
        assert len(chats) == 1
        assert chats[0].name == "chat gpt-4o"
        assert chats[0].attributes["gen_ai.operation.name"] == "chat"
        assert chats[0].context == ("context-of", rec.root)

    @pytest.mark.asyncio
    async def test_names_the_chat_span_after_the_model(self) -> None:
        ctx, rec = _recording()
        cfg = {**BASE_CONFIG, "model": {"name": "claude-sonnet-4-5"}}
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(cfg, "q")
        assert "chat claude-sonnet-4-5" in rec.names

    @pytest.mark.asyncio
    async def test_emits_a_chat_span_per_turn_of_a_tool_loop(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}]
                ),
                _ai_message("done"),
            ]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}
            )
        assert len(rec.named("chat ")) == 2

    @pytest.mark.asyncio
    async def test_emits_an_execute_tool_span_per_tool_call(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}]
                ),
                _ai_message("done"),
            ]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}
            )
        tools = rec.named("execute_tool ")
        assert len(tools) == 1
        assert tools[0].name == "execute_tool search"
        assert tools[0].attributes["gen_ai.operation.name"] == "execute_tool"
        assert tools[0].attributes["gen_ai.tool.name"] == "search"
        assert tools[0].attributes["gen_ai.tool.call.id"] == "call_1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_nova_alias_dispatches_and_records_the_library_key(
        self, stream: bool
    ) -> None:
        class NovaModel(_FakeToolModel):
            def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
                assert {tool.name for tool in tools} == {"get_slots", "get_slots_2"}
                return self

        config = _make_config(
            provider={"name": "Bedrock"},
            model={"name": "us.amazon.nova-pro-v1:0"},
            tools=dict.fromkeys(
                ("get-slots", "get_slots"), TOOL_CONFIG["tools"]["search"]
            ),
        )
        llm = NovaModel(
            replies=[
                _ai_message(
                    tool_calls=[
                        {"name": "get_slots_2", "args": {"q": "x"}, "id": "call_1"}
                    ]
                ),
                _ai_message("done"),
            ]
        )
        hyphenated, unchanged = AsyncMock(return_value="slots"), AsyncMock()
        handlers = {"get-slots": hyphenated, "get_slots": unchanged}
        handler = create_langchain_agents_handler(llm, capture_content=True)
        ctx, rec = _recording()
        with ctx:
            if stream:
                events = [
                    event async for event in await handler.stream(config, "q", handlers)
                ]
                assert [
                    event["toolCallName"]
                    for event in events
                    if event["type"] == "TOOL_CALL_START"
                ] == ["get-slots"]
            else:
                assert (await handler(config, "q", handlers))["output"] == "done"

        hyphenated.assert_awaited_once_with({"q": "x"})
        unchanged.assert_not_called()
        assert (
            rec.named("execute_tool ")[0].attributes["gen_ai.tool.name"] == "get-slots"
        )
        chat_output = rec.named("chat ")[0].attributes["gen_ai.output.messages"]
        assert '"get-slots"' in chat_output
        assert '"get_slots_2"' not in chat_output
        chat_input = rec.named("chat ")[1].attributes["gen_ai.input.messages"]
        assert [
            part["name"]
            for message in json.loads(chat_input)
            for part in message["parts"]
            if part["type"] == "tool_call"
        ] == ["get-slots"]

    @pytest.mark.asyncio
    async def test_nova_root_captures_original_key_in_terminal_tool_call(self) -> None:
        from langchain.agents import create_agent

        config = _make_config(
            provider={"name": "Bedrock"},
            model={"name": "us.amazon.nova-pro-v1:0"},
            tools={"get-slots": TOOL_CONFIG["tools"]["search"]},
        )
        llm = _BindingModel(
            replies=[
                _ai_message(
                    tool_calls=[
                        {"name": "get_slots", "args": {"q": "x"}, "id": "call_1"}
                    ]
                )
            ]
        )
        lookup = AsyncMock()
        ctx, rec = _recording()
        with (
            ctx,
            patch(
                "langchain.agents.create_agent",
                side_effect=lambda *args, **kwargs: create_agent(
                    *args, **kwargs, interrupt_before=["tools"]
                ),
            ),
        ):
            await create_langchain_agents_handler(llm, capture_content=True)(
                config, "q", {"get-slots": lookup}
            )

        assert list(llm.bound_names.values()) == ["get_slots"]
        lookup.assert_not_called()
        root_output = json.loads(rec.root.attributes["gen_ai.output.messages"])
        assert [
            part["name"]
            for message in root_output
            for part in message["parts"]
            if part["type"] == "tool_call"
        ] == ["get-slots"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        ("provider", "model"),
        [
            (None, {"name": "gpt-4o"}),
            ({"name": None}, {"name": "gpt-4o"}),
            ({"name": "Bedrock"}, None),
            ({"name": "Bedrock"}, {"name": None}),
        ],
    )
    async def test_null_model_metadata_does_not_interrupt_the_run(
        self, stream: bool, provider: Any, model: Any
    ) -> None:
        config = _make_config(provider=provider, model=model)
        llm = _FakeToolModel(replies=[_ai_message("done")])
        handler = create_langchain_agents_handler(llm)
        ctx, rec = _recording()
        with ctx:
            if stream:
                events = [event async for event in await handler.stream(config, "q")]
                assert any(
                    event["type"] == "TEXT_MESSAGE_CONTENT" and event["delta"] == "done"
                    for event in events
                )
            else:
                assert (await handler(config, "q"))["output"] == "done"
        assert rec.root.ended == 1

    @pytest.mark.asyncio
    async def test_tool_spans_are_siblings_of_chat_not_children(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}]
                ),
                _ai_message("done"),
            ]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}
            )
        assert rec.named("execute_tool ")[0].context == ("context-of", rec.root)

    @pytest.mark.asyncio
    async def test_every_span_is_ended(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}]
                ),
                _ai_message("done"),
            ]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}
            )
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)

    @pytest.mark.asyncio
    async def test_nests_the_chat_span_under_the_root_in_the_streaming_path(
        self,
    ) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("Hello!")])
        with ctx:
            async for _ in await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
            ):
                pass
        chats = rec.named("chat ")
        assert chats
        assert chats[0].context == ("context-of", rec.root)


class TestRootSpanAttributes:
    """TELEMETRY-CONTRACT.md sections 2, 2a and 9."""

    @pytest.mark.asyncio
    async def test_gen_ai_provider_name_is_openai_for_a_non_anthropic_config(
        self,
    ) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        attrs = rec.root.attributes
        # gen_ai.provider.name names who really served the model: ChatOpenAI here. gen_ai.system
        # keeps the framework name so existing dashboards do not break.
        assert attrs["gen_ai.provider.name"] == "openai"
        assert attrs["gen_ai.system"] == "langchain"

    @pytest.mark.asyncio
    async def test_gen_ai_provider_name_is_anthropic_when_config_names_it(self) -> None:
        ctx, rec = _recording()
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Anthropic"},
            "model": {"name": "claude-sonnet-4-5"},
        }
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(cfg, "q")
        assert rec.root.attributes["gen_ai.provider.name"] == "anthropic"
        assert rec.root.attributes["gen_ai.system"] == "langchain"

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
    @pytest.mark.asyncio
    async def test_gen_ai_provider_name_is_the_configured_name(
        self, provider_name: str, expected: str
    ) -> None:
        ctx, rec = _recording()
        cfg = {**BASE_CONFIG, "provider": {"name": provider_name}}
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(cfg, "q")
        assert rec.root.attributes["gen_ai.provider.name"] == expected

    @pytest.mark.asyncio
    async def test_response_model_is_the_requested_name(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert rec.root.attributes["gen_ai.response.model"] == "gpt-4o"
        assert rec.root.attributes["gen_ai.request.model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_carries_the_launchdarkly_attributes_and_feature_flag_event(
        self,
    ) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        variables = {
            "__ld": {
                "configKey": "k",
                "variationKey": "v",
                "runId": "r",
                "graphKey": "g",
            }
        }
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q", {}, variables)
        attrs = rec.root.attributes
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "k"
        assert attrs["launchdarkly.variation.key"] == "v"
        assert attrs["launchdarkly.run.id"] == "r"
        assert attrs["launchdarkly.graph.key"] == "g"
        assert [
            name for name, _ in rec.root.events if not name.startswith("gen_ai.content")
        ] == ["feature_flag"]

    @pytest.mark.asyncio
    async def test_child_spans_carry_no_launchdarkly_identity(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}]
                ),
                _ai_message("done"),
            ]
        )
        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}, variables
            )
        for child in rec.spans[1:]:
            assert not [k for k in child.attributes if k.startswith("launchdarkly.")]
            assert "feature_flag" not in [n for n, _ in child.events]

    @pytest.mark.asyncio
    async def test_carries_the_run_total_not_one_turn(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    input_tokens=10,
                    output_tokens=1,
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}],
                ),
                _ai_message("done", input_tokens=20, output_tokens=2),
            ]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 30
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 3
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 33


class TestChatSpanAttributes:
    """TELEMETRY-CONTRACT.md sections 3, 5 and 8."""

    @pytest.mark.asyncio
    async def test_writes_all_seven_usage_attributes_including_zeros(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[_ai_message("hi", input_tokens=10, output_tokens=5)]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 10
        assert attrs["gen_ai.usage.output_tokens"] == 5
        assert attrs["gen_ai.usage.total_tokens"] == 15
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 0
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 0
        assert attrs["gen_ai.usage.prompt_tokens"] == 10
        assert attrs["gen_ai.usage.completion_tokens"] == 5

    @pytest.mark.asyncio
    async def test_input_tokens_pass_through_untouched_cache_included(self) -> None:
        # LangChain already includes cached tokens inside input_tokens, unlike Anthropic: the input
        # figure must pass through as reported, and the cache figures are for parity only. This is
        # the assertion that catches a fold applied in the wrong direction.
        from langchain_core.messages import AIMessage

        reply = AIMessage(
            content="hi",
            usage_metadata={
                "input_tokens": 23554,
                "output_tokens": 10,
                "total_tokens": 23564,
                "input_token_details": {"cache_read": 19971, "cache_creation": 3580},
            },
        )
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[reply])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        attrs = rec.named("chat ")[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 23554
        assert attrs["gen_ai.usage.cache_read.input_tokens"] == 19971
        assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 3580
        assert attrs["gen_ai.usage.total_tokens"] == 23564 + 10 - 10  # input + output

    @pytest.mark.asyncio
    async def test_reports_the_mapped_finish_reason(self) -> None:
        # LangChain does not normalise the field; the handler reads response_metadata.stop_reason
        # and maps Anthropic's `end_turn` onto semconv's `stop`.
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[_ai_message("hi", response_metadata={"stop_reason": "end_turn"})]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "stop"
        ]

    @pytest.mark.asyncio
    async def test_maps_openai_finish_reason_too(self) -> None:
        # This handler can serve either vendor; both spellings must map onto one vocabulary.
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[_ai_message("hi", response_metadata={"finish_reason": "stop"})]
        )
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert rec.named("chat ")[0].attributes["gen_ai.response.finish_reasons"] == [
            "stop"
        ]

    @pytest.mark.asyncio
    async def test_omits_the_finish_reason_when_the_provider_gives_none(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert "gen_ai.response.finish_reasons" not in rec.named("chat ")[0].attributes

    @pytest.mark.asyncio
    async def test_sets_status_ok_on_a_successful_turn(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert StatusCode.OK in rec.named("chat ")[0].statuses


class TestContentCapture:
    """TELEMETRY-CONTRACT.md section 7."""

    @pytest.mark.asyncio
    async def test_emits_content_by_default(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert any(
            "gen_ai.input.messages" in span.attributes
            or any(key.startswith("gen_ai.prompt") for key in span.attributes)
            for span in rec.spans
        )

    async def test_emits_no_content_when_capture_content_is_false(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm, capture_content=False)(
                BASE_CONFIG, "q"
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

    @pytest.mark.asyncio
    async def test_puts_prompt_and_completion_on_the_root_when_enabled(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("Hello World")])
        with ctx:
            await create_langchain_agents_handler(llm, capture_content=True)(
                BASE_CONFIG, "q"
            )
        root = rec.root
        assert root.attributes["gen_ai.system_instructions"]
        assert "gen_ai.input.messages" in root.attributes
        assert root.attributes["gen_ai.completion.0.content"] == "Hello World"
        assert "gen_ai.output.messages" in root.attributes

    @pytest.mark.asyncio
    async def test_records_the_tool_catalog_on_the_chat_span_when_enabled(self) -> None:
        import json

        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            await create_langchain_agents_handler(llm, capture_content=True)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}
            )
        definitions = json.loads(
            rec.named("chat ")[0].attributes["gen_ai.tool.definitions"]
        )
        assert definitions[0]["name"] == "search"
        assert definitions[0]["type"] == "function"

    @pytest.mark.asyncio
    async def test_records_tool_arguments_and_results_when_enabled(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    tool_calls=[
                        {"name": "search", "args": {"q": "weather"}, "id": "call_1"}
                    ]
                ),
                _ai_message("done"),
            ]
        )
        with ctx:
            await create_langchain_agents_handler(llm, capture_content=True)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="72F")}
            )
        tool = rec.named("execute_tool ")[0]
        assert "weather" in tool.attributes["gen_ai.tool.call.arguments"]
        assert tool.attributes["gen_ai.tool.call.result"] == "72F"


class TestErrorHandling:
    """TELEMETRY-CONTRACT.md section 6."""

    @pytest.mark.asyncio
    async def test_fails_the_chat_span_when_the_provider_call_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[], fail_after=0, fail_with=RuntimeError("model down")
        )
        with ctx, pytest.raises(RuntimeError, match="model down"):
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        chat = rec.named("chat ")[0]
        assert len(chat.exceptions) == 1
        assert StatusCode.ERROR in chat.statuses
        assert chat.ended == 1

    @pytest.mark.asyncio
    async def test_fails_the_root_span_too(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[], fail_after=0, fail_with=RuntimeError("model down")
        )
        with ctx, pytest.raises(RuntimeError):
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert len(rec.root.exceptions) == 1
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    @pytest.mark.asyncio
    async def test_fails_the_execute_tool_span_when_a_tool_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        async def _boom(_args: Any) -> str:
            raise RuntimeError("tool exploded")

        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}]
                )
            ]
        )
        with ctx, pytest.raises(Exception, match="tool exploded"):
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": _boom}
            )
        tool = rec.named("execute_tool ")[0]
        assert len(tool.exceptions) == 1
        assert StatusCode.ERROR in tool.statuses
        assert tool.ended == 1

    @pytest.mark.asyncio
    async def test_reports_the_spend_of_completed_turns_on_a_failed_run(self) -> None:
        # The first turn was billed. The root is the only span a config-scoped cost query finds it
        # on. There is no `result` to sum on this path, so the total comes from the callbacks.
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[
                _ai_message(
                    input_tokens=40,
                    output_tokens=7,
                    tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}],
                )
            ],
            fail_after=1,
            fail_with=RuntimeError("second turn died"),
        )
        with ctx, pytest.raises(RuntimeError):
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}
            )
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 40
        assert rec.root.attributes["gen_ai.usage.output_tokens"] == 7

    @pytest.mark.asyncio
    async def test_writes_no_usage_when_no_turn_ever_reported_any(self) -> None:
        # All-zero attributes would assert the run cost nothing; an absent attribute says "unknown".
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[], fail_after=0, fail_with=RuntimeError("died first")
        )
        with ctx, pytest.raises(RuntimeError):
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert "gen_ai.usage.input_tokens" not in rec.root.attributes

    @pytest.mark.asyncio
    async def test_rethrows_error(self) -> None:
        mocks = _make_langchain_mock()
        mocks["_agent"].ainvoke = AsyncMock(side_effect=RuntimeError("specific error"))

        with _patch_lc(mocks):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_langchain_agents_handler(llm=MagicMock())
                with pytest.raises(RuntimeError, match="specific error"):
                    await h(_make_config(), "hi")


# ---------------------------------------------------------------------------
# Convenience export
# ---------------------------------------------------------------------------


class TestConvenienceExport:
    def test_calls_through_to_model_call(self) -> None:
        from launchdarkly_ai_langchain_agents.handler import langchain_agents

        assert callable(langchain_agents)

    def test_passes_config_key_user_input_and_context(self) -> None:
        import inspect

        from launchdarkly_ai_langchain_agents.handler import langchain_agents

        sig = inspect.signature(langchain_agents)
        assert "config_key" in sig.parameters
        assert "user_input" in sig.parameters
        assert "context" in sig.parameters

    def test_config_key_forwarded_as_key(self) -> None:

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_langchain_agents.handler import langchain_agents

            ctx = {"kind": "user", "key": "u1"}
            langchain_agents("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        call_kwargs = mock_config_fn.call_args.kwargs
        assert call_kwargs.get("key") == "my-flag"
        handler = call_kwargs.get("handler")
        assert handler is not None
        assert handler.provides_for == ("*", "agent")
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )

    def test_providers_is_forwarded_to_the_handler(self) -> None:
        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_langchain_agents.handler import langchain_agents

            ctx = {"kind": "user", "key": "u1"}
            langchain_agents("my-flag", "hello", ctx, providers=["Bedrock"])

        call_kwargs = mock_config_fn.call_args.kwargs
        assert "providers" not in call_kwargs
        assert call_kwargs["handler"].providers == ("Bedrock",)

    def test_callable_without_extra_kwargs(self) -> None:

        mock_config_instance = MagicMock()
        mock_config_fn = MagicMock(return_value=mock_config_instance)
        mock_config_instance.invoke = MagicMock(return_value="result")

        with patch.object(handler_mod, "_config", mock_config_fn):
            from launchdarkly_ai_langchain_agents.handler import langchain_agents

            ctx = {"kind": "user", "key": "u1"}
            langchain_agents("my-flag", "hello", ctx)

        mock_config_fn.assert_called_once()
        mock_config_instance.invoke.assert_called_once_with(
            "hello", ctx, variables=None
        )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class TestStreaming:
    def test_stream_is_defined(self) -> None:
        h = create_langchain_agents_handler()
        assert hasattr(h, "stream")

    @pytest.mark.asyncio
    async def test_stream_returns_async_generator(self) -> None:
        import inspect

        mocks = _make_langchain_mock()

        async def _mock_astream(*a: Any, **kw: Any) -> AsyncIterator[Any]:
            return
            yield

        mocks["_agent"].astream = _mock_astream

        with _patch_lc(mocks):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_langchain_agents_handler(llm=MagicMock())
                gen = await h.stream(_make_config(), "hi")
                assert inspect.isasyncgen(gen) or hasattr(gen, "__aiter__")

    @pytest.mark.asyncio
    async def test_yields_exactly_one_done_event(self) -> None:
        mocks = _make_langchain_mock()

        async def _mock_astream(*a: Any, **kw: Any) -> AsyncIterator[Any]:
            return
            yield

        mocks["_agent"].astream = _mock_astream

        with _patch_lc(mocks):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_langchain_agents_handler(llm=MagicMock())
                events = [e async for e in await h.stream(_make_config(), "hi")]

        done_events = [e for e in events if e.get("type") == "done"]
        assert len(done_events) == 1

    @pytest.mark.asyncio
    async def test_streams_text_while_ignoring_thinking_blocks(self) -> None:
        mocks = _make_langchain_mock()
        msg = _make_ai_msg(
            [
                {"type": "thinking", "thinking": "internal reasoning"},
                {"type": "text", "text": "visible answer"},
            ]
        )

        async def _mock_astream(*a: Any, **kw: Any) -> AsyncIterator[Any]:
            yield {"agent": {"messages": [msg]}}

        mocks["_agent"].astream = _mock_astream
        with _patch_lc(mocks), patch.object(spans_mod, "_HAS_OTEL", False):
            events = [
                event
                async for event in await create_langchain_agents_handler(
                    llm=MagicMock()
                ).stream(_make_config(), "q")
            ]
        assert any(
            event.get("type") == "TEXT_MESSAGE_CONTENT"
            and event.get("delta") == "visible answer"
            for event in events
        )
        assert events[-1]["output"] == "visible answer"

    @pytest.mark.asyncio
    async def test_generator_throws_on_provider_error(self) -> None:
        mocks = _make_langchain_mock()

        async def _bad_astream(*a: Any, **kw: Any) -> AsyncIterator[Any]:
            raise RuntimeError("stream fail")
            yield

        mocks["_agent"].astream = _bad_astream

        with _patch_lc(mocks):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_langchain_agents_handler(llm=MagicMock())
                with pytest.raises(RuntimeError, match="stream fail"):
                    async for _ in await h.stream(_make_config(), "hi"):
                        pass

    @pytest.mark.asyncio
    async def test_a_failed_run_closes_started_tool_calls(self) -> None:
        mocks = _make_langchain_mock()
        msg = _make_ai_msg("looking")
        msg.tool_calls = [
            {"name": "search", "id": "c1", "args": {"q": "x"}},
            {"name": "other", "id": "d1", "args": {"n": 1}},
        ]

        async def _astream(*_a: Any, **_kw: Any) -> AsyncIterator[Any]:
            yield {"agent": {"messages": [msg]}}
            raise RuntimeError("tool failed")

        mocks["_agent"].astream = _astream
        seen: list[dict[str, Any]] = []
        with (
            _patch_lc(mocks),
            patch.object(spans_mod, "_HAS_OTEL", False),
            pytest.raises(RuntimeError, match="tool failed"),
        ):
            handler = create_langchain_agents_handler(llm=MagicMock())
            async for event in await handler.stream(_make_config(), "q"):
                seen.append(event)
        results = {
            event["toolCallId"] for event in seen if event["type"] == "TOOL_CALL_RESULT"
        }
        assert results == {"c1", "d1"}

    @pytest.mark.asyncio
    async def test_tool_messages_close_parallel_calls(self) -> None:
        mocks = _make_langchain_mock()
        ai = _make_ai_msg("looking")
        ai.tool_calls = [
            {"name": "search", "id": "c1", "args": {"q": "x"}},
            {"name": "other", "id": "d1", "args": {"n": 1}},
        ]

        def tool(call_id: str, content: str) -> Any:
            message = MagicMock()
            message.type = "tool"
            message.tool_call_id = call_id
            message.content = content
            message.status = "success"
            message.usage_metadata = None
            return message

        async def _astream(*_a: Any, **_kw: Any) -> AsyncIterator[Any]:
            yield {"agent": {"messages": [ai]}}
            yield {"tools": {"messages": [tool("c1", "found"), tool("d1", "also")]}}

        mocks["_agent"].astream = _astream
        with _patch_lc(mocks), patch.object(spans_mod, "_HAS_OTEL", False):
            events = [
                event
                async for event in await create_langchain_agents_handler(
                    llm=MagicMock(), capture_content=True
                ).stream(_make_config(), "q")
            ]
        by_id: dict[str, list[str]] = {}
        for event in events:
            if not str(event.get("type", "")).startswith("TOOL_CALL"):
                continue
            by_id.setdefault(event["toolCallId"], []).append(event["type"])
        assert by_id["c1"] == [
            "TOOL_CALL_START",
            "TOOL_CALL_ARGS",
            "TOOL_CALL_END",
            "TOOL_CALL_RESULT",
        ]
        assert by_id["d1"] == [
            "TOOL_CALL_START",
            "TOOL_CALL_ARGS",
            "TOOL_CALL_END",
            "TOOL_CALL_RESULT",
        ]
        contents = {
            event["toolCallId"]: event["content"]
            for event in events
            if event["type"] == "TOOL_CALL_RESULT"
        }
        assert contents == {"c1": "found", "d1": "also"}

    @pytest.mark.asyncio
    async def test_a_successful_run_closes_a_call_with_no_tool_message(self) -> None:
        mocks = _make_langchain_mock()
        ai = _make_ai_msg("looking")
        ai.tool_calls = [{"name": "search", "id": "c1", "args": {"q": "x"}}]

        async def _astream(*_a: Any, **_kw: Any) -> AsyncIterator[Any]:
            yield {"agent": {"messages": [ai]}}

        mocks["_agent"].astream = _astream
        with _patch_lc(mocks), patch.object(spans_mod, "_HAS_OTEL", False):
            events = [
                event
                async for event in await create_langchain_agents_handler(
                    llm=MagicMock()
                ).stream(_make_config(), "q")
            ]
        result = next(event for event in events if event["type"] == "TOOL_CALL_RESULT")
        assert result["toolCallId"] == "c1"
        assert result["metadata"]["launchdarkly"]["toolFailed"] is True
        assert events[-1]["type"] == "done"
        assert events.index(result) < len(events) - 1


# ---------------------------------------------------------------------------
# Streaming telemetry (do not patch _HAS_OTEL=False)
# ---------------------------------------------------------------------------


class TestStreamingTelemetry:
    """TELEMETRY-CONTRACT.md sections 1 and 6. The streaming path emits the same tree."""

    @pytest.mark.asyncio
    async def test_opens_the_same_root_span_name_as_the_blocking_path(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            async for _ in await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
            ):
                pass
        assert rec.root.name == "invoke_agent"
        assert "chat gpt-4o" in rec.names

    @pytest.mark.asyncio
    async def test_carries_the_launchdarkly_attributes_on_the_root(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        variables = {"__ld": {"configKey": "k", "variationKey": "v", "runId": "r"}}
        with ctx:
            async for _ in await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, variables
            ):
                pass
        attrs = rec.root.attributes
        assert attrs["launchdarkly.operation.type"] == "gen_ai"
        assert attrs["launchdarkly.config.key"] == "k"
        assert attrs["launchdarkly.variation.key"] == "v"
        assert attrs["launchdarkly.run.id"] == "r"

    @pytest.mark.asyncio
    async def test_ends_every_span_once_when_the_stream_completes(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            async for _ in await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
            ):
                pass
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)
        assert "launchdarkly.stream.abandoned" not in rec.root.attributes

    @pytest.mark.asyncio
    async def test_writes_the_run_total_to_the_root(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[_ai_message("hi", input_tokens=11, output_tokens=4)]
        )
        with ctx:
            async for _ in await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
            ):
                pass
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 11
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 15

    @pytest.mark.asyncio
    async def test_an_abandoned_stream_still_ends_and_exports_every_span(self) -> None:
        # A consumer that breaks out of `async for` makes this generator run `finally` without ever
        # entering `except`: GeneratorExit is a BaseException. Without the cleanup there the root is
        # never ended, so it is never exported.
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            gen = await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
            )
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.ended == 1
        assert [s.ended for s in rec.spans] == [1] * len(rec.spans)

    @pytest.mark.asyncio
    async def test_an_abandoned_stream_is_a_cancelled_failure(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            gen = await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
            )
            async for _ in gen:
                break
            await gen.aclose()
        assert rec.root.attributes["launchdarkly.stream.abandoned"] is True
        assert rec.root.attributes["launchdarkly.run.cancelled"] is True
        assert rec.root.attributes["error.type"] == "cancelled"
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.exceptions == []

    @pytest.mark.asyncio
    async def test_fails_the_spans_when_the_stream_raises(self) -> None:
        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[], fail_after=0, fail_with=RuntimeError("stream died")
        )
        with ctx, pytest.raises(RuntimeError, match="stream died"):
            async for _ in await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
            ):
                pass
        assert StatusCode.ERROR in rec.root.statuses
        assert rec.root.ended == 1

    @pytest.mark.asyncio
    async def test_emits_content_by_default_on_the_streaming_path(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            async for _ in await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, {}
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
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with ctx:
            async for _ in await create_langchain_agents_handler(
                llm, capture_content=False
            ).stream(BASE_CONFIG, "q", {}, {}):
                pass
        for span in rec.spans:
            assert [k for k in span.attributes if k.startswith("gen_ai.prompt")] == []
            assert [n for n, _ in span.events if n.startswith("gen_ai.content")] == []

    @pytest.mark.asyncio
    async def test_process_default_is_read_on_the_streaming_path(self) -> None:
        from launchdarkly_ai_server import SDKOptions, configure
        from launchdarkly_ai_server.lifecycle import _reset_for_testing

        _reset_for_testing()
        try:
            configure(options=SDKOptions(capture_content=True))
            ctx, rec = _recording()
            llm = _FakeToolModel(replies=[_ai_message("hi")])
            with ctx:
                async for _ in await create_langchain_agents_handler(llm).stream(
                    BASE_CONFIG, "q", {}, {}
                ):
                    pass
            assert any("gen_ai.input.messages" in span.attributes for span in rec.spans)
        finally:
            _reset_for_testing()


# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------


class TestOutputFormat:
    @pytest.mark.asyncio
    async def test_absent_output_format_no_change(self) -> None:
        mocks = _make_langchain_mock()
        with _patch_lc(mocks):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_langchain_agents_handler(
                    llm=MagicMock(ainvoke=AsyncMock(return_value=mocks["_ai_msg"]))
                )
                result = await h(_make_config(), "hi")
        assert "output" in result

    @pytest.mark.asyncio
    async def test_output_format_appends_schema_instruction(self) -> None:
        mocks = _make_langchain_mock()
        captured_calls: list[tuple[Any, ...]] = []

        def _capture_agent(*args: Any, **kw: Any) -> Any:
            captured_calls.append((args, kw))
            return mocks["_agent"]

        mocks["langchain.agents"].create_agent = MagicMock(side_effect=_capture_agent)

        with _patch_lc(mocks):
            with patch.object(spans_mod, "_HAS_OTEL", False):
                h = create_langchain_agents_handler(
                    llm=MagicMock(ainvoke=AsyncMock(return_value=mocks["_ai_msg"]))
                )
                config = _make_config(
                    outputFormat={
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    }
                )
                await h(config, "hi")

        assert captured_calls, "create_agent was not called"
        # The system prompt is passed as create_agent's "system_prompt" keyword argument
        system = captured_calls[0][1].get("system_prompt", "")
        assert "json" in (system or "").lower() or "schema" in (system or "").lower()


# ---------------------------------------------------------------------------
# None user_input must not raise or produce None content
# ---------------------------------------------------------------------------


class TestNoneUserInput:
    """_build_initial_messages must not pass None to
    HumanMessage when user_input is None."""

    def test_none_user_input_no_none_human_message_content(self) -> None:
        """HumanMessage must be constructed with '' not None when user_input=None."""
        config = _make_config(instructions="help")
        captured_human_args: list[Any] = []

        lc_msgs = MagicMock()
        lc_msgs.HumanMessage = MagicMock(
            side_effect=lambda c: (
                captured_human_args.append(c) or MagicMock(content=c, type="human")
            )
        )
        lc_msgs.AIMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="ai")
        )

        with patch(
            "importlib.import_module",
            side_effect=lambda n: (
                lc_msgs if n == "langchain_core.messages" else __import__(n)
            ),
        ):
            _build_initial_messages(config, None, {})

        # Every HumanMessage must have non-None content
        assert len(captured_human_args) > 0
        for arg in captured_human_args:
            assert arg is not None, (
                "HumanMessage was constructed with None content; "
                "must use '' when user_input is None"
            )


# ---------------------------------------------------------------------------
# History parameter
# ---------------------------------------------------------------------------


class TestHistory:
    SAMPLE_HISTORY: ClassVar[list[dict[str, Any]]] = [
        {"role": "user", "content": "What is feature flagging?"},
        {"role": "assistant", "content": "Feature flagging is a technique..."},
    ]

    def test_history_not_stuffed_into_system_prompt(self) -> None:
        config = _make_config(instructions="Be concise.")
        system = _extract_system_prompt(config, {})
        assert system is not None
        assert "Be concise." in system
        assert "Conversation History:" not in system

    def test_empty_history_treated_like_no_history(self) -> None:
        config = _make_config(instructions="Be concise.")
        system_with_empty = _extract_system_prompt(config, {})
        system_without = _extract_system_prompt(config, {})
        assert system_with_empty == system_without
        assert "Conversation History:" not in (system_with_empty or "")

    def test_history_without_instructions_keeps_system_none(self) -> None:
        config = _make_config()
        system = _extract_system_prompt(config, {})
        assert system is None or "Conversation History:" not in system

    @staticmethod
    def _build(
        config: dict[str, Any],
        user_input: str | None,
        history: list[dict[str, Any]] | None,
    ) -> list[Any]:
        lc_msgs = MagicMock()
        lc_msgs.HumanMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="human")
        )
        lc_msgs.AIMessage = MagicMock(
            side_effect=lambda c: MagicMock(content=c, type="ai")
        )
        with patch(
            "importlib.import_module",
            side_effect=lambda n: (
                lc_msgs if n == "langchain_core.messages" else __import__(n)
            ),
        ):
            return _build_initial_messages(config, user_input, {}, history)

    def test_history_becomes_structured_messages_before_user_input(self) -> None:
        msgs = self._build(
            _make_config(instructions="Be concise."), "and now?", self.SAMPLE_HISTORY
        )
        assert [m.type for m in msgs] == ["human", "ai", "human"]
        assert msgs[0].content == "What is feature flagging?"
        assert msgs[-1].content == "and now?"

    def test_image_history_maps_to_langchain_image_url_parts(self) -> None:
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "abc123",
                        },
                    },
                ],
            }
        ]
        msgs = self._build(_make_config(instructions="Be concise."), "", history)
        assert {"type": "text", "text": "what is this?"} in msgs[0].content
        assert {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,abc123"},
        } in msgs[0].content

    def test_config_messages_precede_history(self) -> None:
        config = _make_config(messages=[{"role": "user", "content": "config turn"}])
        msgs = self._build(config, "q", self.SAMPLE_HISTORY)
        assert msgs[0].content == "config turn"
        assert msgs[1].content == "What is feature flagging?"
        assert msgs[-1].content == "q"


class TestAbandonOpenSpans:
    """An early consumer stop must not look like a provider failure.

    The abandonment path used to reuse `close_open_spans`, which records a synthetic exception and
    sets ERROR on every span still open. TELEMETRY-CONTRACT.md section 6 says an abandoned span stays
    UNSET and carries `launchdarkly.stream.abandoned`, and `openai-agents` already did that.

    Tested directly on the callback handler rather than through the streaming path. Reaching the
    state that matters, a chat or tool span still open at the break, needs a fake model that yields
    mid-turn, and with the fixtures here LangGraph has already run every callback by the time the
    first chunk reaches the consumer. A test driven through `stream` therefore passes whether or not
    the fix is present, which is worse than no test.
    """

    def _handler_with_open_spans(self) -> tuple[Any, Any, Any]:
        import launchdarkly_ai_langchain_agents.spans as spans_mod
        from launchdarkly_ai_langchain_agents.spans import build_span_callbacks

        recorder = SpanRecorder()
        with patch.object(spans_mod, "trace", recorder):
            bundle = build_span_callbacks(BASE_CONFIG, None, capture_content=False)
            handler = bundle._handler
            chat = recorder.start_span("chat gpt-4o")
            tool = recorder.start_span("execute_tool search")
        handler.model_spans["run-1"] = chat
        handler.tool_spans["run-2"] = tool
        return bundle, chat, tool

    def test_marks_open_spans_abandoned_as_cancelled_failures(self) -> None:
        from opentelemetry.trace import StatusCode

        bundle, chat, tool = self._handler_with_open_spans()
        bundle.abandon_open_spans(set())
        for span in (chat, tool):
            assert span.ended == 1
            assert span.attributes["launchdarkly.stream.abandoned"] is True
            assert span.attributes["launchdarkly.run.cancelled"] is True
            assert span.attributes["error.type"] == "cancelled"
            assert StatusCode.ERROR in span.statuses
            assert span.exceptions == []

    def test_close_open_spans_still_fails_them_for_a_real_error(self) -> None:
        # The failure path keeps its behaviour; only abandonment changed.
        from opentelemetry.trace import StatusCode

        bundle, chat, tool = self._handler_with_open_spans()
        bundle.close_open_spans(RuntimeError("provider died"))
        for span in (chat, tool):
            assert span.ended == 1
            assert StatusCode.ERROR in span.statuses
            assert len(span.exceptions) == 1
            assert "launchdarkly.stream.abandoned" not in span.attributes

    def test_abandoning_twice_ends_each_span_once(self) -> None:
        bundle, chat, tool = self._handler_with_open_spans()
        ended: set[int] = set()
        bundle.abandon_open_spans(ended)
        bundle.abandon_open_spans(ended)
        assert chat.ended == 1
        assert tool.ended == 1


class TestConvenienceWrapperForwardsCaptureContent:
    """`capture_content` must reach the handler, not fall through into `config()`.

    `config()` takes no such argument, so leaving it in kwargs raised TypeError: a caller asking for
    content on spans got an exception instead. Five of the six wrappers had this.
    """

    def _run(self, **kwargs: Any) -> dict[str, Any]:

        seen: dict[str, Any] = {}

        def _factory(*args: Any, capture_content: bool = False, **kw: Any) -> Any:
            seen["capture_content"] = capture_content
            return MagicMock()

        fake_config = MagicMock()
        fake_config.return_value.invoke = MagicMock(return_value="ok")
        with (
            patch.object(handler_mod, "_create_langchain_agents_handler", _factory),
            patch.object(handler_mod, "_config", fake_config),
        ):
            handler_mod.langchain_agents("k", "q", {}, **kwargs)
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


class TestCallbackSpansNeverLeak:
    """A raise inside a callback must not leave a span both untracked and unended.

    The end callbacks pop the span before doing work that can raise, so after the pop nothing else
    can reach it and ending it is that callback's job alone. `on_tool_start` had the mirror problem:
    it created the span before inserting it, so a raise in between left a span no cleanup path knew
    about.
    """

    class _Unserialisable:
        __slots__ = ()

    def _recording_handler(self) -> Any:
        """The patch must stay active while the callbacks run, not only while they are built."""
        import launchdarkly_ai_langchain_agents.spans as spans_mod

        recorder = SpanRecorder()
        return patch.object(spans_mod, "trace", recorder), recorder

    @pytest.mark.asyncio
    async def test_a_raise_in_on_tool_end_still_ends_the_span(self) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_agents.spans import build_span_callbacks

        ctx, recorder = self._recording_handler()
        with ctx:
            handler = build_span_callbacks(
                BASE_CONFIG, None, capture_content=True
            )._handler
            await handler.on_tool_start({"name": "search"}, "{}", run_id="r1")
            assert "r1" in handler.tool_spans
            with _encoder_refuses(self._Unserialisable), pytest.raises(TypeError):
                await handler.on_tool_end(self._Unserialisable(), run_id="r1")

        span = recorder.named("execute_tool ")[0]
        assert span.ended == 1, "the tool span leaked"
        assert StatusCode.ERROR in span.statuses

    @pytest.mark.asyncio
    async def test_on_tool_start_tracks_the_span_before_it_can_raise(self) -> None:
        from launchdarkly_ai_langchain_agents.spans import build_span_callbacks

        ctx, recorder = self._recording_handler()
        with ctx:
            bundle = build_span_callbacks(BASE_CONFIG, None, capture_content=True)
            handler = bundle._handler
            with _encoder_refuses(self._Unserialisable), pytest.raises(TypeError):
                await handler.on_tool_start(
                    {"name": "search"}, "{}", run_id="r1", inputs=self._Unserialisable()
                )
            # Tracked despite the raise, so the caller's cleanup can still close it.
            assert "r1" in handler.tool_spans
            bundle.abandon_open_spans(set())

        assert recorder.named("execute_tool ")[0].ended == 1


class TestModelSpanTrackedBeforeContent:
    """`_start_model` must insert the span before writing content that can raise.

    A span created but never inserted is unreachable by close_open_spans, abandon_open_spans and the
    end callbacks alike, so it never ends and never exports. `on_tool_start` already had this fix.
    """

    @pytest.mark.asyncio
    async def test_a_raise_while_writing_input_still_leaves_the_span_reachable(
        self,
    ) -> None:
        import launchdarkly_ai_langchain_agents.spans as spans_mod
        from launchdarkly_ai_langchain_agents.spans import build_span_callbacks

        class _Exploding:
            def _get_type(self) -> str:
                raise TypeError("cannot narrow this message")

        recorder = SpanRecorder()
        with patch.object(spans_mod, "trace", recorder):
            bundle = build_span_callbacks(BASE_CONFIG, None, capture_content=True)
            handler = bundle._handler
            with pytest.raises(TypeError):
                await handler.on_chat_model_start({}, [[_Exploding()]], run_id="r1")
            assert "r1" in handler.model_spans, "the chat span was never tracked"
            bundle.abandon_open_spans(set())

        assert recorder.named("chat ")[0].ended == 1


class TestZeroTokensAreStillReported:
    """A reported 0 is not a missing count.

    `extract_llm_usage` read the llm_output fallback with `or`, so a genuine 0 was skipped. With both
    counts at zero the bag came back all None, `lang_chain_span_usage` read that as "the provider
    said nothing", and the run went unreported: a turn that completed and cost nothing became
    indistinguishable from one that never reported.
    """

    def test_a_zero_prompt_count_survives(self) -> None:
        from launchdarkly_ai_langchain_agents.spans import extract_llm_usage

        result = SimpleNamespace(
            generations=[],
            llm_output={"token_usage": {"prompt_tokens": 0, "completion_tokens": 7}},
        )
        assert extract_llm_usage(result) == {"input_tokens": 0, "output_tokens": 7}

    def test_both_zero_still_counts_as_reported(self) -> None:
        from launchdarkly_ai_langchain_agents.spans import extract_llm_usage
        from launchdarkly_ai_server import lang_chain_span_usage

        result = SimpleNamespace(
            generations=[],
            llm_output={"token_usage": {"prompt_tokens": 0, "completion_tokens": 0}},
        )
        raw = extract_llm_usage(result)
        assert raw == {"input_tokens": 0, "output_tokens": 0}
        # The distinction that matters downstream: this is a reported turn, not an absent one.
        assert lang_chain_span_usage(raw) is not None

    def test_an_absent_count_is_still_none(self) -> None:
        from launchdarkly_ai_langchain_agents.spans import extract_llm_usage

        result = SimpleNamespace(generations=[], llm_output={"token_usage": {}})
        assert extract_llm_usage(result) == {}


class TestSuccessAndFailureUsageAgree:
    """A successful root must not report zero while its own chat spans report real tokens.

    The two sides read different fields. The success path sums `usage_metadata` off each message; the
    callbacks read the whole `LLMResult` and fall back to `llm_output.token_usage`, which some
    providers use instead. For those providers the chat spans carried the tokens and the successful
    run's root, and the bag handed back to the caller, both stayed at zero.
    """

    @pytest.mark.asyncio
    async def test_llm_output_only_usage_still_reaches_the_root(self) -> None:
        # A provider that reports in llm_output and leaves usage_metadata empty.
        class _LlmOutputOnlyModel(_FakeToolModel):
            async def _agenerate(
                self,
                messages: Any,
                stop: Any = None,
                run_manager: Any = None,
                **kwargs: Any,
            ) -> Any:
                from langchain_core.messages import AIMessage
                from langchain_core.outputs import ChatGeneration, ChatResult

                self.calls += 1
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content="hi"))],
                    llm_output={
                        "token_usage": {"prompt_tokens": 41, "completion_tokens": 9}
                    },
                )

        ctx, rec = _recording()
        result = None
        with ctx:
            result = await create_langchain_agents_handler(_LlmOutputOnlyModel())(
                BASE_CONFIG, "q"
            )
        chat = rec.named("chat ")[0].attributes
        assert chat["gen_ai.usage.input_tokens"] == 41
        # The point of the test: the root and the returned bag must agree with the chat span.
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 41
        assert result["usage"] == {"input_tokens": 41, "output_tokens": 9}

    @pytest.mark.asyncio
    async def test_usage_metadata_still_wins_when_both_are_present(self) -> None:
        # The message-level sum stays authoritative where it has anything to say, so this change
        # cannot double-count a provider that reports in both places.
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[_ai_message("hi", input_tokens=10, output_tokens=5)]
        )
        with ctx:
            result = await create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert result["usage"] == {"input_tokens": 10, "output_tokens": 5}


class TestCallbackKeepsBilledTokens:
    """The callback must report the tokens a turn spent even when writing its content fails.

    `on_llm_end` accumulated after the content write. A raise while serialising completion content
    dropped a turn the provider had already billed, and that accumulator is what a failed run's root
    reports and what a successful run falls back to when the messages carry no usage of their own.
    """

    @pytest.mark.asyncio
    async def test_a_content_failure_does_not_lose_the_tokens_already_billed(
        self,
    ) -> None:
        from langchain_core.outputs import ChatGeneration, LLMResult

        import launchdarkly_ai_langchain_agents.spans as spans_mod

        callbacks = spans_mod.build_span_callbacks(BASE_CONFIG, None, True, [])
        handler = callbacks._handler

        result = LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=_ai_message("hi", input_tokens=61, output_tokens=14)
                    )
                ]
            ],
        )

        def _explode(*_a: Any, **_k: Any) -> None:
            raise TypeError("cannot serialise this content")

        await handler.on_llm_start({}, ["q"], run_id="r1")
        with patch.object(spans_mod, "set_output_content_attributes", _explode):
            with pytest.raises(TypeError):
                await handler.on_llm_end(result, run_id="r1")

        # The turn was billed before the write that failed, so its tokens are still counted.
        assert callbacks.run_usage.total.input == 61
        assert callbacks.run_usage.total.output == 14


class TestInputWritesNeverLeakASpan:
    """Serialising the prompt must not be able to strand the root span.

    The input content write ran before the guard that fails the root, so a raise there left it open:
    never ended, never exported, so the run disappeared from AI Config Monitoring along with the
    feature_flag event it carries.
    """

    @pytest.mark.asyncio
    async def test_the_blocking_root_still_ends(self) -> None:
        from opentelemetry.trace import StatusCode

        import launchdarkly_ai_langchain_agents.handler as handler_mod

        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with (
            ctx,
            patch.object(
                handler_mod,
                "set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            await create_langchain_agents_handler(llm, capture_content=True)(
                BASE_CONFIG, "q"
            )

        assert rec.root.ended == 1, "the root span leaked"
        assert StatusCode.ERROR in rec.root.statuses

    @pytest.mark.asyncio
    async def test_the_streaming_root_still_ends(self) -> None:
        import launchdarkly_ai_langchain_agents.handler as handler_mod

        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("hi")])
        with (
            ctx,
            patch.object(
                handler_mod,
                "set_input_content_attributes",
                side_effect=TypeError("cannot serialise this prompt"),
            ),
            pytest.raises(TypeError),
        ):
            async for _ in await create_langchain_agents_handler(
                llm, capture_content=True
            ).stream(BASE_CONFIG, "q"):
                pass

        assert rec.root.ended == 1, "the root span leaked"


class TestCancellationEndsEverySpan:
    """TELEMETRY-CONTRACT.md section 6: a `finally` owns every end."""

    @pytest.mark.asyncio
    async def test_a_cancelled_run_still_exports_its_spans(self) -> None:
        # asyncio.CancelledError is a BaseException, so `except Exception` never sees it. Before
        # this, a cancelled run exported nothing at all: the root carries the feature_flag event
        # and every launchdarkly.* attribute, so the run vanished from AI Config Monitoring rather
        # than showing as incomplete.
        import asyncio

        ctx, rec = _recording()
        llm = _FakeToolModel(hang=True)

        with ctx:
            task = asyncio.create_task(
                create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert rec.names[0] == "invoke_agent"
        assert rec.names[1].startswith("chat ")
        assert all(s.ended == 1 for s in rec.spans)

    @pytest.mark.asyncio
    async def test_a_cancelled_run_is_a_cancelled_failure(self) -> None:
        # A cancelled run is a failed run: config() tracks $ld:ai:generation:error for it.
        import asyncio

        from opentelemetry.trace import StatusCode

        ctx, rec = _recording()
        llm = _FakeToolModel(hang=True)

        with ctx:
            task = asyncio.create_task(
                create_langchain_agents_handler(llm)(BASE_CONFIG, "q")
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        for span in rec.spans:
            assert span.statuses == [StatusCode.ERROR]
            assert span.attributes["error.type"] == "cancelled"
            assert span.attributes["launchdarkly.run.cancelled"] is True


class _HangsAfterFirstTurn(_FakeToolModel):
    async def _agenerate(self, *a: Any, **k: Any) -> Any:
        import asyncio

        if self.calls >= 1:
            await asyncio.sleep(3600)
        return await super()._agenerate(*a, **k)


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
        return _ai_message(
            "",
            input_tokens=10,
            output_tokens=5,
            tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call_1"}],
        )

    @pytest.mark.asyncio
    async def test_a_second_turn_failure_reports_the_first_turn(self) -> None:
        class RateLimitError(Exception):
            status_code = 429

        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[self._first_turn()],
            fail_after=1,
            fail_with=RateLimitError("slow down"),
        )
        sink, variables = self._sink_variables()
        with ctx, pytest.raises(RateLimitError):
            await create_langchain_agents_handler(llm)(
                TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}, variables
            )
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert rec.root.attributes["error.type"] == "RateLimitError"
        assert rec.root.attributes["http.response.status_code"] == 429

    @pytest.mark.asyncio
    async def test_a_first_turn_failure_reports_nothing(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(replies=[], fail_after=0, fail_with=ValueError("bad"))
        sink, variables = self._sink_variables()
        with ctx, pytest.raises(ValueError):
            await create_langchain_agents_handler(llm)(BASE_CONFIG, "q", {}, variables)
        assert sink == {}
        assert rec.root.attributes["error.type"] == "ValueError"

    @pytest.mark.asyncio
    async def test_a_run_cancelled_after_its_first_turn_reports_it(self) -> None:
        import asyncio

        ctx, rec = _recording()
        llm = _HangsAfterFirstTurn(replies=[self._first_turn()])
        sink, variables = self._sink_variables()
        with ctx:
            task = asyncio.create_task(
                create_langchain_agents_handler(llm)(
                    TOOL_CONFIG, "q", {"search": AsyncMock(return_value="r")}, variables
                )
            )
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert sink["usage"] == {"input": 10, "output": 5, "total": 15}
        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 10
        assert rec.root.attributes["error.type"] == "cancelled"

    @pytest.mark.asyncio
    async def test_an_abandoned_stream_reports_the_turns_it_completed(self) -> None:
        ctx, rec = _recording()
        llm = _FakeToolModel(
            replies=[_ai_message("hi", input_tokens=4, output_tokens=6)]
        )
        sink, variables = self._sink_variables()
        with ctx:
            gen = await create_langchain_agents_handler(llm).stream(
                BASE_CONFIG, "q", {}, variables
            )
            async for _ in gen:
                break
            await gen.aclose()
        assert sink["usage"] == {"input": 4, "output": 6, "total": 10}
        assert rec.root.attributes["error.type"] == "cancelled"


class TestCancelledStreamSaysCancelled:
    """TELEMETRY-CONTRACT.md section 6."""

    @pytest.mark.asyncio
    async def test_a_cancelled_stream_says_cancelled_not_abandoned(self) -> None:
        # A consumer that stops reading abandoned the stream, and keeps that word. A CancelledError
        # is not a choice: something cancelled the run, usually a timeout. The blocking path already
        # reports launchdarkly.run.cancelled, so reporting this one as abandoned made a timed-out run
        # and a timed-out stream disagree about why they stopped.
        import asyncio

        ctx, rec = _recording()

        class _SlowModel(_FakeToolModel):
            async def _agenerate(self, *a: Any, **k: Any) -> Any:
                # Suspends inside the run, so a consumer awaiting the next chunk is cancelled while
                # the generator itself is mid-await. That raises CancelledError in the handler, which
                # is the real timeout shape. Sleeping in the consumer's loop body unwinds as a
                # GeneratorExit instead, which is abandonment and a different thing.
                await asyncio.sleep(3600)
                return await super()._agenerate(*a, **k)

        async def _drain() -> None:
            with ctx:
                gen = await create_langchain_agents_handler(
                    _SlowModel(replies=[_ai_message("hi")])
                ).stream(BASE_CONFIG, "q", {}, {})
                async for _ in gen:
                    pass

        task = asyncio.create_task(_drain())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert rec.root.attributes.get("launchdarkly.run.cancelled") is True
        assert "launchdarkly.stream.abandoned" not in rec.root.attributes

    def test_the_wrapper_forwards_the_cancelled_flag_to_the_handler(self) -> None:
        # The root-level test above cannot see this line: it opens no tool span, and the wrapper only
        # matters for the spans the callback handler owns. A wrapper that accepted the flag and
        # dropped it would leave a cancelled run's tool spans saying abandoned under a root saying
        # cancelled.
        from launchdarkly_ai_langchain_agents.spans import SpanCallbacks

        seen: dict[str, Any] = {}

        class _Handler:
            def abandon_open_spans(
                self, ended: set[int], cancelled: bool = False
            ) -> None:
                seen["cancelled"] = cancelled

        callbacks = SpanCallbacks.__new__(SpanCallbacks)
        callbacks._handler = _Handler()  # type: ignore[attr-defined]
        callbacks.abandon_open_spans(set(), cancelled=True)

        assert seen["cancelled"] is True


class TestStreamingRootUsageFallsBackToTheCallbacks:
    """The blocking path reconciles the two usage sources; streaming did not."""

    @pytest.mark.asyncio
    async def test_a_provider_that_reports_only_in_llm_output_still_totals_the_root(
        self,
    ) -> None:
        # The streaming walk reads usage_metadata off the astream payloads and sees nothing when a
        # provider reports in llm_output.token_usage instead. Without the fallback the root wrote
        # zero while its own chat spans held the billed tokens, which is the mismatch the blocking
        # path already guards against.
        from langchain_core.outputs import ChatGeneration, ChatResult

        class _LlmOutputOnlyModel(_FakeToolModel):
            async def _agenerate(
                self,
                messages: Any,
                stop: Any = None,
                run_manager: Any = None,
                **kwargs: Any,
            ) -> Any:
                reply = _ai_message("hi")
                reply.usage_metadata = None
                return ChatResult(
                    generations=[ChatGeneration(message=reply)],
                    llm_output={
                        "token_usage": {"prompt_tokens": 11, "completion_tokens": 4}
                    },
                )

        ctx, rec = _recording()
        with ctx:
            async for _ in await create_langchain_agents_handler(
                _LlmOutputOnlyModel()
            ).stream(BASE_CONFIG, "q", {}, {}):
                pass

        assert rec.root.attributes["gen_ai.usage.input_tokens"] == 11
        assert rec.root.attributes["gen_ai.usage.total_tokens"] == 15


class TestRootCompletionWithBlockContent:
    """The root and its chat child must describe the same reply the same way."""

    @pytest.mark.asyncio
    async def test_a_reply_in_content_blocks_still_reaches_the_root(self) -> None:
        # `output` is blank whenever the last message content is a list, because it is also what the
        # handler returns to the caller. Reading it for the span made the root record an empty
        # completion while the chat child held the real text.
        reply = _ai_message("")
        reply.content = [{"type": "text", "text": "a typed block"}]
        llm = _FakeToolModel(replies=[reply])

        ctx, rec = _recording()
        with ctx:
            await create_langchain_agents_handler(llm, capture_content=True)(
                BASE_CONFIG, "q"
            )

        assert rec.root.attributes["gen_ai.completion.0.content"] == "a typed block"
        assert "a typed block" in str(rec.root.attributes["gen_ai.output.messages"])


class TestModelParametersForwarding:
    @pytest.mark.asyncio
    async def test_ui_key_the_sdk_rejects_is_dropped_without_raising(self) -> None:
        """``tools`` is not a ``ChatOpenAI`` constructor field (tools are bound via
        ``bind_tools`` at call time); forwarding it unfiltered is a landmine, not a crash today
        (pydantic ignores unknown constructor kwargs), but this handler must not rely on that."""
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("answer")])
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_OPENAI.model_fields
        cfg = {
            **BASE_CONFIG,
            "model": {
                "name": "gpt-4o",
                "parameters": {"temperature": 0.2, "tools": [{"name": "x"}]},
            },
        }
        with (
            ctx,
            patch.dict("sys.modules", {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs == {"temperature": 0.2, "model": "gpt-4o"}

    @pytest.mark.asyncio
    async def test_transport_key_is_never_forwarded(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("answer")])
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_OPENAI.model_fields
        cfg = {
            **BASE_CONFIG,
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
            patch.dict("sys.modules", {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs == {"temperature": 0.2, "model": "gpt-4o"}


class TestModelSource:
    @pytest.mark.asyncio
    async def test_factory_receives_config_and_returned_model_is_used(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("from-factory")])
        seen: list[Any] = []

        def factory(config: Any) -> Any:
            seen.append(config)
            return llm

        cfg = {
            **BASE_CONFIG,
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
            result = await create_langchain_agents_handler(factory)(cfg, "q")
        assert seen[0]["model"]["parameters"] == {
            "temperature": 0.2,
            "max_tokens": 512,
            "tools": [{"name": "openai-tool"}],
        }
        assert result["output"] == "from-factory"

    @pytest.mark.asyncio
    async def test_prebuilt_instance_is_used_as_is(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("from-instance")])
        with ctx:
            result = await create_langchain_agents_handler(llm)(
                {
                    **BASE_CONFIG,
                    "model": {"name": "gpt-4o", "parameters": {"temperature": 0.2}},
                },
                "q",
            )
        assert result["output"] == "from-instance"

    @pytest.mark.asyncio
    async def test_default_openai_constructor_receives_parameters(self) -> None:
        """``tools`` is dropped: it is not a ``ChatOpenAI`` constructor field (tools are bound via
        ``bind_tools`` at call time, not passed to the constructor), so the UI offering it must not
        raise or silently no-op — it is filtered out before this handler ever reaches the
        constructor."""
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("default-openai")])
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_OPENAI.model_fields
        cfg = {
            **BASE_CONFIG,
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
            patch.dict("sys.modules", {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs == {
            "temperature": 0.2,
            "max_tokens": 512,
            "model": "gpt-4o",
        }

    @pytest.mark.asyncio
    async def test_default_anthropic_constructor_receives_parameters(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("default-anthropic")])
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _REAL_CHAT_ANTHROPIC.model_fields
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Anthropic"},
            "model": {"name": "claude-sonnet-4-5", "parameters": {"temperature": 0.1}},
        }
        with (
            ctx,
            patch.dict(
                "sys.modules", {"langchain_anthropic": MagicMock(ChatAnthropic=ctor)}
            ),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs == {
            "temperature": 0.1,
            "model": "claude-sonnet-4-5",
        }

    @pytest.mark.asyncio
    async def test_bedrock_region_is_prepended_to_the_default_constructor(
        self,
    ) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("bedrock")])
        ctor = MagicMock(return_value=llm)
        ctor.model_fields = _FAKE_BEDROCK_FIELDS
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "tools": TOOL_CONFIG["tools"],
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
                "sys.modules",
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_agents_handler()(
                cfg, "q", {"search": AsyncMock(return_value="result")}
            )
        assert ctor.call_args.kwargs == {
            "temperature": 0.2,
            "model": "us.anthropic.claude-sonnet-4-5",
        }
        assert cfg["model"]["parameters"]["tools"] == [{"name": "duplicated-search"}]
        assert cfg["model"]["name"] == "anthropic.claude-sonnet-4-5"

    @pytest.mark.asyncio
    async def test_bedrock_region_prefix_is_idempotent(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("bedrock")])
        ctor = MagicMock(return_value=llm)
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {
                "name": "us.anthropic.claude-sonnet-4-5",
                "region": "us",
            },
        }
        with (
            ctx,
            patch.dict(
                "sys.modules",
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs["model"] == "us.anthropic.claude-sonnet-4-5"

    @pytest.mark.asyncio
    async def test_bedrock_region_skips_another_cross_region_prefix(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("bedrock")])
        ctor = MagicMock(return_value=llm)
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {
                "name": "global.anthropic.claude-sonnet-4-5",
                "region": "us",
            },
        }
        with (
            ctx,
            patch.dict(
                "sys.modules",
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs["model"] == "global.anthropic.claude-sonnet-4-5"

    @pytest.mark.asyncio
    async def test_bedrock_without_region_keeps_the_model_name(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("bedrock")])
        ctor = MagicMock(return_value=llm)
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-sonnet-4-5"},
        }
        with (
            ctx,
            patch.dict(
                "sys.modules",
                {"langchain_aws": MagicMock(ChatBedrockConverse=ctor)},
            ),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs["model"] == "anthropic.claude-sonnet-4-5"

    def test_bedrock_without_langchain_aws_has_a_clear_error(self) -> None:
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {"name": "anthropic.claude-sonnet-4-5"},
        }
        with patch(
            "importlib.import_module",
            side_effect=ModuleNotFoundError("No module named 'langchain_aws'"),
        ):
            with pytest.raises(
                ImportError,
                match=r"pip install \"launchdarkly-ai-langchain-agents\[aws\]\"",
            ):
                handler_mod._make_default_chat_model(cfg)

    @pytest.mark.asyncio
    async def test_gemini_routes_to_chat_google_generative_ai(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("gemini")])
        ctor = MagicMock(return_value=llm)
        cfg = {
            **BASE_CONFIG,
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
                "sys.modules",
                {"langchain_google_genai": MagicMock(ChatGoogleGenerativeAI=ctor)},
            ),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        # Each alias arrives under its field name, and model.region is Bedrock-only.
        assert ctor.call_args.kwargs == {
            "temperature": 0.2,
            "max_output_tokens": 256,
            "thinking_level": "low",
            "model": "gemini-3.1-pro-preview",
        }

    def test_gemini_without_langchain_google_genai_has_a_clear_error(self) -> None:
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Gemini"},
            "model": {"name": "gemini-3.1-pro-preview"},
        }
        with patch(
            "importlib.import_module",
            side_effect=ModuleNotFoundError("No module named 'langchain_google_genai'"),
        ):
            with pytest.raises(
                ImportError,
                match=r"pip install \"launchdarkly-ai-langchain-agents\[google\]\"",
            ):
                handler_mod._make_default_chat_model(cfg)

    def test_gemini_builds_the_real_class(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lc_google = pytest.importorskip("langchain_google_genai")
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Gemini"},
            "model": {
                "name": "gemini-3.1-pro-preview",
                "parameters": {"stop": ["A"], "stop_sequences": ["B"], "top_k": 5},
            },
        }
        model = handler_mod._make_default_chat_model(cfg)
        assert isinstance(model, lc_google.ChatGoogleGenerativeAI)
        assert model.model == "gemini-3.1-pro-preview"
        # stop and stop_sequences are one field, and stop_sequences wins when both are set.
        assert model.stop == ["B"]
        assert model.top_k == 5

    @pytest.mark.asyncio
    async def test_non_bedrock_ignores_model_region(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("openai")])
        ctor = MagicMock(return_value=llm)
        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "OpenAI"},
            "model": {"name": "gpt-4o", "region": "us"},
        }
        with (
            ctx,
            patch.dict("sys.modules", {"langchain_openai": MagicMock(ChatOpenAI=ctor)}),
        ):
            await create_langchain_agents_handler()(cfg, "q")
        assert ctor.call_args.kwargs["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_factory_receives_prefixed_bedrock_name_without_mutating_config(
        self,
    ) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("from-factory")])
        seen: list[Any] = []

        def factory(config: Any) -> Any:
            seen.append(config)
            return llm

        cfg = {
            **BASE_CONFIG,
            "provider": {"name": "Bedrock"},
            "model": {
                "name": "anthropic.claude-sonnet-4-5",
                "region": "us",
                "parameters": {"temperature": 0.2},
            },
        }
        with ctx:
            await create_langchain_agents_handler(factory)(cfg, "q")
        assert seen[0]["model"]["name"] == "us.anthropic.claude-sonnet-4-5"
        assert cfg["model"]["name"] == "anthropic.claude-sonnet-4-5"
        assert seen[0] is not cfg

    @pytest.mark.asyncio
    async def test_factory_is_resolved_on_the_streaming_path(self) -> None:
        ctx, _rec = _recording()
        llm = _FakeToolModel(replies=[_ai_message("streamed")])
        seen: list[Any] = []

        def factory(config: Any) -> Any:
            seen.append(config)
            return llm

        cfg = {
            **BASE_CONFIG,
            "model": {"name": "gpt-4o", "parameters": {"temperature": 0.2}},
        }
        with ctx:
            events = [
                e
                async for e in await create_langchain_agents_handler(factory).stream(
                    cfg, "q", {}, {}
                )
            ]
        assert seen[0]["model"]["parameters"] == {"temperature": 0.2}
        assert any(
            e.get("type") == "TEXT_MESSAGE_CONTENT" and e.get("delta") == "streamed"
            for e in events
        )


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
        from launchdarkly_ai_langchain_agents.handler import (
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
            **BASE_CONFIG,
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

    import launchdarkly_ai_langchain_agents.spans as spans_mod

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return patch.object(spans_mod.trace, "get_tracer", provider.get_tracer), exporter


def _exported_root(exporter: Any) -> Any:
    roots = [s for s in exporter.get_finished_spans() if s.name == "invoke_agent"]
    assert len(roots) == 1
    return roots[0]


async def _run(path: str, cfg: dict[str, Any]) -> None:
    from launchdarkly_ai_langchain_agents import create_langchain_agents_handler

    handler = create_langchain_agents_handler()
    if path == "invoke":
        await handler(cfg, "q")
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
        cfg = {**BASE_CONFIG, "provider": {"name": provider}, "model": {"name": "m"}}
        with ctx, patch.dict("sys.modules", {module: None}):
            with pytest.raises(ImportError) as raised:
                await _run(path, cfg)
        assert f'pip install "launchdarkly-ai-langchain-agents[{extra}]"' in str(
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
        cfg = {**BASE_CONFIG, "provider": {"name": "Gemini"}, "model": {"name": "m"}}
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
        import launchdarkly_ai_langchain_agents.handler as handler_mod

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
        import launchdarkly_ai_langchain_agents.handler as handler_mod

        if google is None:
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GOOGLE_API_KEY", google)
        monkeypatch.setenv("GEMINI_API_KEY", gemini)
        model = handler_mod._make_default_chat_model(
            {**BASE_CONFIG, "provider": {"name": "Gemini"}}
        )
        assert model.google_api_key.get_secret_value() == used

    def test_an_empty_gemini_model_name_falls_back_to_gemini_2_5_flash(self) -> None:
        pytest.importorskip("langchain_google_genai")
        import launchdarkly_ai_langchain_agents.handler as handler_mod

        cfg = {**BASE_CONFIG, "provider": {"name": "Gemini"}, "model": {"name": ""}}
        model = handler_mod._make_default_chat_model(cfg)
        assert model.model.endswith("gemini-2.5-flash")

    @pytest.mark.parametrize("provider", ["Google", "Google AI", "Vertex", "Azure"])
    def test_a_near_miss_provider_name_falls_back_to_chat_openai(
        self, monkeypatch: pytest.MonkeyPatch, provider: str
    ) -> None:
        """Only ``gemini`` routes to Gemini; a name that looks like Google's, or one the SDK does
        not recognise, builds ``ChatOpenAI``."""
        from langchain_openai import ChatOpenAI

        import launchdarkly_ai_langchain_agents.handler as handler_mod

        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        cfg = {**BASE_CONFIG, "provider": {"name": provider}, "model": {"name": "m"}}
        assert type(handler_mod._make_default_chat_model(cfg)) is ChatOpenAI

    @pytest.mark.parametrize(
        "provider",
        [{"name": ""}, {"name": None}, {}, None, "missing"],
        ids=["empty-name", "none-name", "no-name", "none-provider", "missing-provider"],
    )
    def test_an_empty_or_missing_provider_falls_back_to_chat_openai(
        self, monkeypatch: pytest.MonkeyPatch, provider: Any
    ) -> None:
        """A config with no usable provider name builds ``ChatOpenAI`` instead of raising."""
        from langchain_openai import ChatOpenAI

        import launchdarkly_ai_langchain_agents.handler as handler_mod

        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        cfg = {k: v for k, v in BASE_CONFIG.items() if k != "provider"}
        cfg["model"] = {"name": "m"}
        if provider != "missing":
            cfg["provider"] = provider
        assert type(handler_mod._make_default_chat_model(cfg)) is ChatOpenAI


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
    import launchdarkly_ai_langchain_agents.handler as handler_mod
    from launchdarkly_ai_langchain_agents import create_langchain_agents_handler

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

        async def chunks() -> AsyncIterator[Any]:
            for chunk in reply if isinstance(reply, list) else [reply]:
                yield chunk

        return chunks()

    def stubbed(*args: Any, **kwargs: Any) -> Any:
        model = build(*args, **kwargs)
        model.client.aio.models.generate_content = generate_content
        model.client.aio.models.generate_content_stream = generate_content_stream
        return model

    ctx, rec = _recording()
    handler = create_langchain_agents_handler()
    with ctx, patch.object(handler_mod, "_make_default_chat_model", stubbed):
        if path == "invoke":
            result = await handler(cfg, "q", tool_handlers or {})
        else:
            events = [
                event
                async for event in await handler.stream(cfg, "q", tool_handlers or {})
            ]
            result = next(event for event in events if event.get("type") == "done")
    return result, requests, rec


_GEMINI_CONFIG: dict[str, Any] = {
    **BASE_CONFIG,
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
            {**_GEMINI_CONFIG, "tools": TOOL_CONFIG["tools"]},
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
            {**_GEMINI_CONFIG, "tools": TOOL_CONFIG["tools"]},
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
    from google.genai import types
    from langchain_core.messages import HumanMessage, SystemMessage

    import launchdarkly_ai_langchain_agents.handler as handler_mod

    model = handler_mod._make_default_chat_model(_GEMINI_CONFIG)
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
    **BASE_CONFIG,
    "tools": {
        name: {"description": name, "parameters": {"type": "object", "properties": {}}}
        for name in ("good", "bad")
    },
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
    `tool_error` and no result; an OK one carries no `error.type`, and an abandoned or cancelled one is `cancelled`."""

    @pytest.mark.asyncio
    async def test_marks_only_the_failed_call(self) -> None:
        from opentelemetry.trace import StatusCode

        async def _good(_args: Any) -> str:
            return "fine"

        async def _bad(_args: Any) -> str:
            raise RuntimeError("tool exploded")

        llm = _FakeToolModel(
            replies=[
                _ai_message(tool_calls=[{"name": "good", "args": {}, "id": "c1"}]),
                _ai_message(tool_calls=[{"name": "bad", "args": {}, "id": "c2"}]),
            ]
        )
        ctx, exporter = _exported_spans()
        with ctx, pytest.raises(Exception, match="tool exploded"):
            await create_langchain_agents_handler(llm, capture_content=True)(
                _GOOD_BAD_CONFIG, "q", {"good": _good, "bad": _bad}
            )

        tools = _tool_spans(exporter)
        good, bad = tools["good"], tools["bad"]
        assert good.status.status_code is StatusCode.OK
        assert "error.type" not in good.attributes
        assert good.attributes["gen_ai.tool.call.result"] == "fine"
        assert bad.status.status_code is StatusCode.ERROR
        assert bad.attributes["error.type"] == "tool_error"
        assert "gen_ai.tool.call.result" not in bad.attributes

    @pytest.mark.asyncio
    async def test_teardown_and_unrecordable_results_are_marked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An ordinary run failure (not a cancellation) leaves its open call `tool_error`.
        # A cancelled run is the next test.
        from opentelemetry.trace import StatusCode

        monkeypatch.setattr(
            spans_mod,
            "set_tool_call_content_attributes",
            _refuse_unrecordable_result(spans_mod.set_tool_call_content_attributes),
        )

        from launchdarkly_ai_langchain_agents.spans import build_span_callbacks

        ctx, exporter = _exported_spans()
        with ctx:
            callbacks = build_span_callbacks(BASE_CONFIG, None, capture_content=True)
            handler = callbacks._handler
            await handler.on_tool_start({"name": "unrecordable"}, "{}", run_id="r1")
            with pytest.raises(TypeError):
                await handler.on_tool_end(object(), run_id="r1")
            await handler.on_tool_start({"name": "open"}, "{}", run_id="r2")
            callbacks.close_open_spans(RuntimeError("run failed"))

        for span in _tool_spans(exporter).values():
            assert span.status.status_code is StatusCode.ERROR
            assert span.attributes["error.type"] == "tool_error"
            assert "gen_ai.tool.call.result" not in span.attributes
        assert set(_tool_spans(exporter)) == {"unrecordable", "open"}

    @pytest.mark.asyncio
    async def test_an_abandoned_call_ends_cancelled(self) -> None:
        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_agents.spans import build_span_callbacks

        ctx, exporter = _exported_spans()
        with ctx:
            callbacks = build_span_callbacks(BASE_CONFIG, None, capture_content=True)
            await callbacks._handler.on_tool_start({"name": "open"}, "{}", run_id="r1")
            callbacks.abandon_open_spans(set())

        tool = _tool_spans(exporter)["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["launchdarkly.stream.abandoned"] is True

    @pytest.mark.asyncio
    async def test_a_tool_that_failed_and_a_cancelled_run_end_cancelled(self) -> None:
        # Cancellation wins over tool_error when both apply.
        import asyncio

        from opentelemetry.trace import StatusCode

        from launchdarkly_ai_langchain_agents.spans import build_span_callbacks

        ctx, exporter = _exported_spans()
        with ctx:
            callbacks = build_span_callbacks(BASE_CONFIG, None, capture_content=True)
            await callbacks._handler.on_tool_start({"name": "open"}, "{}", run_id="r1")
            callbacks.close_open_spans(asyncio.CancelledError())

        tool = _tool_spans(exporter)["open"]
        assert tool.status.status_code is StatusCode.ERROR
        assert tool.attributes["error.type"] == "cancelled"
        assert tool.attributes["launchdarkly.run.cancelled"] is True
