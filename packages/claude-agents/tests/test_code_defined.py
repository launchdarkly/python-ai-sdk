"""Tests for ``resolve_claude_agent_options`` (code-defined agents).

The hooks are called the way Claude Code calls them, with the hook inputs the pinned
Agent SDK delivers, against a session transcript written to disk in the CLI's format:
one JSON line per content block, so one response is several lines sharing a message id.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import json
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from claude_agent_sdk import ClaudeAgentOptions, HookMatcher
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_claude_agents import code_defined as module
from launchdarkly_ai_claude_agents import resolve_claude_agent_options
from launchdarkly_ai_server import ProviderHandler, shutdown
from launchdarkly_ai_server import code_defined as core
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage

CONTEXT = {"kind": "user", "key": "u1"}
KEY = "claude-agent"
FALLTHROUGH = {"kind": "FALLTHROUGH"}
CODE_PROMPT = "You are the code's assistant."
BOOKKEEPING = {"$ld:ai:sdk:usage", "$ld:ai:sdk:info"}


def _variation(
    key: str = "code",
    *,
    instructions: str = CODE_PROMPT,
    model: str = "claude-haiku-4-5",
    provider: str = "Anthropic",
    enabled: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "_ldMeta": {
            "enabled": enabled,
            "variationKey": key,
            "version": 2,
            "mode": "agent",
        },
        "model": {"name": model, "parameters": extra.pop("parameters", {})},
        "provider": {"name": provider},
        "instructions": instructions,
        **extra,
    }


def _client(
    value: Any, reason: Any = FALLTHROUGH, variations: dict[str, Any] | None = None
) -> MagicMock:
    client = MagicMock()
    client.track = MagicMock()
    client.flush = AsyncMock()
    client.close = AsyncMock()
    client.variation_detail = AsyncMock(
        return_value=SimpleNamespace(value=value, reason=reason)
    )

    async def _variation_of(key: str, *args: Any) -> Any:
        return (variations or {}).get(key)

    client.variation = AsyncMock(side_effect=_variation_of)
    lifecycle_module._set_client_for_testing(client)
    return client


def _events(client: MagicMock) -> list[tuple[str, dict[str, Any], Any]]:
    return [
        (c[0][0], c[0][2], c[0][3])
        for c in client.track.call_args_list
        if c[0][0] not in BOOKKEEPING
    ]


def _names(client: MagicMock) -> list[str]:
    return [n for n, _, _ in _events(client)]


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    lifecycle_module._reset_for_testing()
    reset_sdk_usage()
    yield
    lifecycle_module._reset_for_testing()


#: The real bound of the max-turns transcript wait, before the fixture below shortens
#: it. ``test_the_real_two_second_bound`` runs with it.
REAL_MAX_TURNS_SETTLE_S = module._MAX_TURNS_SETTLE_S
#: The real bound of the wait after ``Stop`` for the final response, before the
#: fixture below shortens it.
REAL_TRANSCRIPT_SETTLE_S = module._TRANSCRIPT_SETTLE_S


@pytest.fixture(autouse=True)
def _short_max_turns_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Most runs here write a tool's response after its hook, or never, so the
    max-turns check would wait out its full bound; a short one keeps the suite fast."""
    monkeypatch.setattr(module, "_MAX_TURNS_SETTLE_S", 0.2)
    # The 5-second wait after Stop, shortened the same way.
    monkeypatch.setattr(module, "_TRANSCRIPT_SETTLE_S", 1.0)


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    monkeypatch.setattr("opentelemetry.trace.get_tracer", provider.get_tracer)
    return spans


def _by_name(spans: tuple[ReadableSpan, ...], prefix: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name.startswith(prefix)]


async def _settle() -> None:
    await core._wait_for_background_for_testing()


def _code_options(**overrides: Any) -> ClaudeAgentOptions:
    args: dict[str, Any] = {
        "system_prompt": CODE_PROMPT,
        "model": "claude-haiku-4-5",
        "allowed_tools": ["mcp__tools__add", "mcp__tools__lookup", "Read"],
        "max_turns": 5,
        # No host settings, so Claude Code can find no skills on its own and a tool
        # selection leaves ``Skill`` out unless a test turns skills on.
        "setting_sources": [],
    }
    args.update(overrides)
    return ClaudeAgentOptions(**args)


async def _resolve(options: ClaudeAgentOptions | None = None, **kwargs: Any) -> Any:
    kwargs.setdefault("key", KEY)
    kwargs.setdefault("context", CONTEXT)
    kwargs.setdefault("linked_variation", "code")
    return await resolve_claude_agent_options(options or _code_options(), **kwargs)


def _snapshot(options: ClaudeAgentOptions) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for f in dataclasses.fields(options):
        value = getattr(options, f.name)
        snapshot[f.name] = id(value)
        if isinstance(value, list):
            snapshot[f.name + "[]"] = [id(v) for v in value]
        if isinstance(value, dict):
            snapshot[f.name + "{}"] = {
                k: [id(m) for m in v] if isinstance(v, list) else id(v)
                for k, v in value.items()
            }
    return snapshot


# ─── A session transcript and the hooks Claude Code calls ───────────────────


class Session:
    """Writes a transcript as Claude Code does and calls the copy's hooks."""

    def __init__(
        self, options: ClaudeAgentOptions, tmp_path: Path, session: str = "s1"
    ) -> None:
        self.options = options
        self.session = session
        self.path = tmp_path / f"{session}.jsonl"
        self.path.write_text("")
        self.prompt_id = ""

    def _ours(self, event: str) -> Any:
        return self.options.hooks[event][-1].hooks[0]

    def _input(self, event: str, **fields: Any) -> dict[str, Any]:
        return {
            "hook_event_name": event,
            "session_id": self.session,
            "prompt_id": self.prompt_id,
            "transcript_path": str(self.path),
            "cwd": "/tmp",
            **fields,
        }

    def write(self, *entries: dict[str, Any]) -> None:
        with self.path.open("a") as handle:
            for entry in entries:
                handle.write(json.dumps(entry) + "\n")

    async def prompt(self, text: str, prompt_id: str = "p1") -> None:
        self.prompt_id = prompt_id
        self.write(_user(text))
        await self._ours("UserPromptSubmit")(
            self._input("UserPromptSubmit", prompt=text), None, {}
        )

    async def tool(
        self,
        name: str,
        use_id: str,
        args: Any,
        result: Any,
        *,
        error: str | None = None,
    ) -> None:
        await self._ours("PreToolUse")(
            self._input(
                "PreToolUse", tool_name=name, tool_use_id=use_id, tool_input=args
            ),
            use_id,
            {},
        )
        if error is None:
            await self._ours("PostToolUse")(
                self._input(
                    "PostToolUse",
                    tool_name=name,
                    tool_use_id=use_id,
                    tool_input=args,
                    tool_response=result,
                ),
                use_id,
                {},
            )
        else:
            await self._ours("PostToolUseFailure")(
                self._input(
                    "PostToolUseFailure",
                    tool_name=name,
                    tool_use_id=use_id,
                    error=error,
                ),
                use_id,
                {},
            )

    async def stop(self, last: str) -> Any:
        return await self._ours("Stop")(
            self._input("Stop", stop_hook_active=False, last_assistant_message=last),
            None,
            {},
        )


def _user(content: Any) -> dict[str, Any]:
    return {
        "type": "user",
        "timestamp": "2026-12-10T10:00:00.000Z",
        "message": {"role": "user", "content": content},
    }


def _assistant(
    message_id: str,
    block: dict[str, Any],
    *,
    output_tokens: int = 5,
    model: str = "claude-haiku-4-5-20251001",
    ts: str = "2026-12-10T10:00:01.000Z",
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": ts,
        "message": {
            "id": message_id,
            "model": model,
            "role": "assistant",
            "content": [block],
            "stop_reason": None,
            "usage": usage
            or {
                "input_tokens": 3,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 7,
                "output_tokens": output_tokens,
            },
        },
    }


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _tool_use(use_id: str, name: str, args: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": use_id, "name": name, "input": args}


async def _one_tool_run(session: Session) -> None:
    """A run of two responses: the first is two transcript lines (text, tool use)
    sharing one id, then a tool result, then the answer."""
    await session.prompt("what is 2+3?")
    session.write(
        _assistant("msg_1", _text("Let me add.")),
        _assistant("msg_1", _tool_use("tu1", "mcp__tools__add", {"a": 2, "b": 3})),
    )
    await session.tool("mcp__tools__add", "tu1", {"a": 2, "b": 3}, "5")
    session.write(
        _user([{"type": "tool_result", "tool_use_id": "tu1", "content": "5"}]),
        {
            "type": "assistant",
            "message": {
                "id": "x",
                "model": "<synthetic>",
                "content": [],
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
        _assistant("msg_2", _text("5"), output_tokens=2, ts="2026-12-10T10:00:02.000Z"),
    )
    await session.stop("5")


# ─── rows ──────────────────────────────────────────────────────────────


class TestRows:
    async def test_linked_variation_keeps_the_codes_content_and_appends_hooks(
        self,
    ) -> None:
        _client(_variation("code", instructions="older copy"))
        user_matcher = HookMatcher(hooks=[AsyncMock(return_value={})])
        options = _code_options(hooks={"Stop": [user_matcher]})
        before = _snapshot(options)
        result = await _resolve(options)
        assert result is not options
        for name in ("system_prompt", "model", "allowed_tools", "max_turns", "cwd"):
            assert getattr(result, name) is getattr(options, name), name
        assert result.hooks["Stop"][0] is user_matcher
        assert len(result.hooks["Stop"]) == 2
        assert set(result.hooks) >= {
            "UserPromptSubmit",
            "PreToolUse",
            "PostToolUse",
            "PostToolUseFailure",
            "Stop",
        }
        assert _snapshot(options) == before
        assert options.hooks == {"Stop": [user_matcher]}

    async def test_another_variation_is_mapped(self) -> None:
        _client(
            _variation(
                "b",
                instructions="Served for {{ldContext.key}}.",
                model="claude-sonnet-4-5",
                parameters={"max_turns": 9, "max_tokens": 200},
                tools={"add": {"name": "add", "type": "function", "parameters": {}}},
            )
        )
        options = _code_options(env={"KEEP": "1"}, thinking={"type": "adaptive"})
        before = _snapshot(options)
        result = await _resolve(options)
        assert result.system_prompt == "Served for u1."
        assert result.model == "claude-sonnet-4-5"
        assert result.max_turns == 9
        assert result.env == {"KEEP": "1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "200"}
        assert result.thinking is options.thinking
        assert result.allowed_tools == ["mcp__tools__add"]
        # allowed_tools only pre-approves: the unselected code tools are disallowed,
        # which takes them out of the model's tools.
        assert result.disallowed_tools == ["mcp__tools__lookup", "Read"]
        # The code left ``tools`` unset, so Claude Code would offer its default
        # built-ins: the built-ins offered become the selected names. ``add`` is
        # no built-in, and Claude Code ignores it there.
        assert result.tools == ["add"]
        assert _snapshot(options) == before

    async def test_tool_selection_filters_a_code_tools_list_and_keeps_its_denials(
        self,
    ) -> None:
        _client(
            _variation(
                "b",
                tools={"Read": {"name": "Read", "type": "function", "parameters": {}}},
            )
        )
        options = _code_options(
            allowed_tools=["Read", "Bash"],
            tools=["Read", "Bash", "Grep"],
            disallowed_tools=["WebFetch"],
        )
        result = await _resolve(options)
        assert result.allowed_tools == ["Read"]
        assert result.tools == ["Read"]
        assert result.disallowed_tools == ["WebFetch", "Bash", "Grep"]
        assert options.tools == ["Read", "Bash", "Grep"]

    async def test_unselected_sdk_mcp_tools_are_denied_after_the_apps_hooks(
        self, tmp_path: Path
    ) -> None:
        """``disallowed_tools`` does not take an in-process SDK MCP server's tools out
        of the model's tools, so the copy's ``PreToolUse`` hook denies a call to one
        the variation did not select. The app's own hook is kept, first."""
        _client(
            _variation(
                "b",
                tools={"add": {"name": "add", "type": "function", "parameters": {}}},
            )
        )
        seen: list[str] = []

        async def mine(input_data: Any, tool_use_id: Any, context: Any) -> Any:
            seen.append(str(input_data.get("tool_name")))
            return {}

        from claude_agent_sdk import HookMatcher

        options = _code_options(
            mcp_servers={"tools": {"type": "sdk", "name": "tools", "instance": None}},
            hooks={"PreToolUse": [HookMatcher(hooks=[mine])]},
        )
        session = Session(await _resolve(options), tmp_path)
        assert session.options.hooks["PreToolUse"][0].hooks == [mine]
        await session.prompt("go")
        for name in ("mcp__tools__lookup", "mcp__tools__other"):
            for matcher in session.options.hooks["PreToolUse"]:
                answer = await matcher.hooks[0](
                    session._input("PreToolUse", tool_name=name, tool_use_id="t"),
                    "t",
                    {},
                )
            assert answer["hookSpecificOutput"]["permissionDecision"] == "deny"
            assert (
                "not enabled"
                in answer["hookSpecificOutput"]["permissionDecisionReason"]
            )
        assert (
            await session._ours("PreToolUse")(
                session._input(
                    "PreToolUse",
                    tool_name="mcp__tools__add",
                    tool_use_id="t2",
                    tool_input={},
                ),
                "t2",
                {},
            )
            == {}
        )
        assert seen == ["mcp__tools__lookup", "mcp__tools__other"]

    async def test_a_denied_call_on_the_last_turn_still_ends_at_max_turns(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        """A denied call never runs and may get no Post hook, so it counts as
        settled: the run still ends with ``error_max_turns``."""
        client = _client(
            _variation(
                "b",
                tools={"add": {"name": "add", "type": "function", "parameters": {}}},
            )
        )
        session = Session(await _resolve(_code_options(max_turns=1)), tmp_path)
        await session.prompt("go")
        session.write(_assistant("msg_1", _tool_use("tu1", "mcp__tools__lookup", {})))
        answer = await session._ours("PreToolUse")(
            session._input(
                "PreToolUse", tool_name="mcp__tools__lookup", tool_use_id="tu1"
            ),
            "tu1",
            {},
        )
        assert answer["hookSpecificOutput"]["permissionDecision"] == "deny"
        await _settle()
        assert _names(client).count("$ld:ai:generation:error") == 1
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["error.type"] == "error_max_turns"

    async def test_the_linked_variation_denies_nothing(self, tmp_path: Path) -> None:
        _client(
            _variation(
                tools={"add": {"name": "add", "type": "function", "parameters": {}}}
            )
        )
        session = Session(await _resolve(), tmp_path)
        await session.prompt("go")
        answer = await session._ours("PreToolUse")(
            session._input(
                "PreToolUse", tool_name="mcp__tools__lookup", tool_use_id="t"
            ),
            "t",
            {},
        )
        assert answer == {}

    async def test_a_selected_default_built_in_the_code_never_listed_is_offered(
        self,
    ) -> None:
        """``Task`` is a default built-in the code never pre-approved: selecting it
        keeps it offered, next to the selected built-in the code listed."""
        fn = {"type": "function", "parameters": {}}
        _client(
            _variation(
                "b",
                tools={
                    "Task": {"name": "Task", **fn},
                    "Read": {"name": "Read", **fn},
                    "add": {"name": "add", **fn},
                },
            )
        )
        result = await _resolve(_code_options())
        assert result.tools == ["Read", "Task", "add"]
        assert result.allowed_tools == ["mcp__tools__add", "Read"]

    async def test_a_built_in_sharing_an_mcp_tools_name_stays_offered(self) -> None:
        """``Read`` is the own name of a built-in, so it selects the built-in only:
        the code's ``mcp__files__Read`` is not pre-approved and is disallowed."""
        _client(
            _variation(
                "b",
                tools={"Read": {"name": "Read", "type": "function", "parameters": {}}},
            )
        )
        result = await _resolve(_code_options(allowed_tools=["mcp__files__Read"]))
        assert result.allowed_tools == []
        assert result.tools == ["Read"]
        assert result.disallowed_tools == ["mcp__files__Read"]

    async def test_no_tools_field_leaves_the_codes_tools(self) -> None:
        _client(_variation("b"))
        options = _code_options(tools=["Read", "Bash"])
        result = await _resolve(options)
        assert result.allowed_tools == options.allowed_tools
        assert result.tools == ["Read", "Bash"]
        assert result.disallowed_tools == []

    async def test_empty_instructions_with_messages_runs_the_messages(self) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                messages=[{"role": "system", "content": "From messages."}],
            )
        )
        assert (await _resolve()).system_prompt == "From messages."

    async def test_an_empty_system_message_defines_an_empty_system_prompt(
        self,
    ) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                messages=[{"role": "system", "content": ""}],
            )
        )
        assert (await _resolve()).system_prompt == ""

    async def test_only_non_system_messages_keep_the_codes(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(
            _variation(
                "b",
                instructions="",
                messages=[
                    {"role": "user", "content": "An example."},
                    {"role": "assistant", "content": "An answer."},
                ],
            )
        )
        with caplog.at_level(logging.WARNING):
            assert (await _resolve()).system_prompt == CODE_PROMPT
            assert (await _resolve()).system_prompt == CODE_PROMPT
        dropped = [r for r in caplog.records if "non-system messages" in r.message]
        assert len(dropped) == 1

    async def test_empty_instructions_and_no_messages_keeps_the_codes(self) -> None:
        _client(
            _variation(
                "b", instructions="", classifiers=[{"key": "c", "type": "label"}]
            )
        )
        assert (await _resolve()).system_prompt == CODE_PROMPT

    async def test_a_preset_prompt_keeps_the_preset_and_appends_the_text(self) -> None:
        _client(_variation("b", instructions="Extra."))
        preset = {"type": "preset", "preset": "claude_code"}
        result = await _resolve(_code_options(system_prompt=preset))
        assert result.system_prompt == {
            "type": "preset",
            "preset": "claude_code",
            "append": "Extra.",
        }
        assert preset == {"type": "preset", "preset": "claude_code"}

    async def test_bedrock_is_runnable(self) -> None:
        _client(_variation("b", provider="Bedrock", model="anthropic.claude-haiku"))
        result = await _resolve()
        assert result.model == "anthropic.claude-haiku"

    @pytest.mark.parametrize(
        ("value", "reason", "level"),
        [
            (_variation(enabled=False), FALLTHROUGH, logging.INFO),
            (None, {"kind": "OFF"}, logging.INFO),
            (None, FALLTHROUGH, logging.WARNING),
            ({"_ldMeta": {"enabled": True}, "model": 3}, FALLTHROUGH, logging.WARNING),
            (_variation("b", provider="OpenAI"), FALLTHROUGH, logging.WARNING),
        ],
    )
    async def test_fallback_rows_return_the_users_object(
        self, value: Any, reason: Any, level: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client(value, reason)
        options = _code_options()
        before = _snapshot(options)
        with caplog.at_level(logging.DEBUG):
            assert await _resolve(options) is options
            assert await _resolve(options) is options
        records = [r for r in caplog.records if r.name.startswith("launchdarkly_ai")]
        assert [r.levelno for r in records] == [level]
        assert _snapshot(options) == before
        assert _names(client) == []

    async def test_unreachable_returns_the_users_object(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LD_SDK_KEY", raising=False)
        options = _code_options()
        assert await _resolve(options) is options

    async def test_sdk_failure_returns_the_users_object(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        _client(_variation("b"))
        monkeypatch.setattr(
            module, "_variation_changes", MagicMock(side_effect=RuntimeError("bug"))
        )
        options = _code_options()
        with caplog.at_level(logging.ERROR):
            assert await _resolve(options) is options
        assert any(r.levelno == logging.ERROR for r in caplog.records)

    async def test_empty_linked_variation_raises(self) -> None:
        _client(_variation())
        with pytest.raises(ValueError):
            await _resolve(linked_variation=" ")


# ─── tracking ──────────────────────────────────────────────────────────


class TestTracking:
    async def test_one_tool_run(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation("code", instructions="drift"))
        session = Session(await _resolve(), tmp_path)
        await _one_tool_run(session)
        await _settle()

        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        chats = _by_name(spans, "chat ")
        (tool,) = _by_name(spans, "execute_tool")
        assert len(chats) == 2
        assert tool.name == "execute_tool add"
        for child in [*chats, tool]:
            assert (
                child.parent is not None
                and child.parent.span_id == root.context.span_id
            )
        assert root.status.status_code == StatusCode.OK
        assert root.attributes["launchdarkly.code.drift"] is True
        assert (
            chats[0].attributes["gen_ai.response.model"] == "claude-haiku-4-5-20251001"
        )

        events = _events(client)
        assert {d["runId"] for _, d, _ in events} == {
            root.attributes["launchdarkly.run.id"]
        }
        tokens = {n: v for n, _, v in events if n.startswith("$ld:ai:tokens")}
        # Two responses, each 3 + 100 cache read + 7 cache write in, counted once each.
        assert tokens == {
            "$ld:ai:tokens:input": 220,
            "$ld:ai:tokens:output": 7,
            "$ld:ai:tokens:total": 227,
        }
        assert _names(client).count("$ld:ai:generation:success") == 1
        assert [d["toolKey"] for n, d, _ in events if n == "$ld:ai:tool_call"] == [
            "add"
        ]

    async def test_final_turn_written_after_stop_is_waited_for(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        """Measured on Claude Code 2.1.316: at ``Stop`` the transcript lacks the final turn."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("hi")
        session.write(_assistant("msg_1", _tool_use("tu1", "Read", {})))
        await session.stop("done")
        assert "$ld:ai:generation:success" not in _names(client)
        await asyncio.sleep(0.12)
        session.write(_assistant("msg_2", _text("done"), output_tokens=9))
        await _settle()
        assert len(_by_name(exporter.get_finished_spans(), "chat ")) == 2
        output = [v for n, _, v in _events(client) if n == "$ld:ai:tokens:output"]
        assert output == [14]

    async def test_a_linked_run_names_the_codes_model(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        # The variation says claude-haiku-4-5. The code runs claude-sonnet-4-5.
        client = _client(_variation())
        session = Session(
            await _resolve(_code_options(model="claude-sonnet-4-5")), tmp_path
        )
        await session.prompt("hi")
        session.write(_assistant("m", _text("ok")))
        await session.stop("ok")
        await _settle()
        assert {d["modelName"] for _, d, _ in _events(client)} == {"claude-sonnet-4-5"}
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.attributes["gen_ai.request.model"] == "claude-sonnet-4-5"
        assert root.attributes["gen_ai.response.model"] == "claude-sonnet-4-5"

    async def test_two_prompts_in_one_session_are_two_runs(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("one", "p1")
        session.write(_assistant("msg_1", _text("a")))
        await session.stop("a")
        await _settle()
        await session.prompt("two", "p2")
        session.write(_assistant("msg_2", _text("b"), output_tokens=1))
        await session.stop("b")
        await _settle()
        successes = [
            d for n, d, _ in _events(client) if n == "$ld:ai:generation:success"
        ]
        assert len(successes) == 2 and successes[0]["runId"] != successes[1]["runId"]
        assert [v for n, _, v in _events(client) if n == "$ld:ai:tokens:output"] == [
            5,
            1,
        ]

    async def test_concurrent_sessions_do_not_mix(self, tmp_path: Path) -> None:
        client = _client(_variation())
        options = await _resolve()
        one, two = Session(options, tmp_path, "s1"), Session(options, tmp_path, "s2")
        await one.prompt("a")
        await two.prompt("b")
        two.write(_assistant("m2", _text("B"), output_tokens=2))
        one.write(_assistant("m1", _text("A"), output_tokens=1))
        await two.stop("B")
        await one.stop("A")
        await _settle()
        by_run: dict[str, list[Any]] = {}
        for name, data, value in _events(client):
            if name == "$ld:ai:tokens:output":
                by_run.setdefault(data["runId"], []).append(value)
        assert sorted(by_run.values()) == [[1], [2]]

    async def test_user_hooks_stay_first(self, tmp_path: Path) -> None:
        _client(_variation())
        calls: list[str] = []

        async def mine(*args: Any) -> dict[str, Any]:
            calls.append("user")
            return {}

        options = await _resolve(
            _code_options(hooks={"Stop": [HookMatcher(hooks=[mine])]})
        )
        assert options.hooks["Stop"][0].hooks == [mine]

    async def test_a_failed_tool_fails_its_span(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("hi")
        await session.tool("Bash", "tu9", {"cmd": "x"}, None, error="denied")
        session.write(_assistant("m", _text("ok")))
        await session.stop("ok")
        await _settle()
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.status.status_code == StatusCode.ERROR

    async def test_tracking_that_throws_never_reaches_claude_code(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        client.track.side_effect = RuntimeError("broken")
        await session.prompt("hi")
        await session.tool("Read", "t", {}, "r")
        session.write(_assistant("m", _text("ok")))
        assert await session.stop("ok") == {}
        await _settle()


class TestFinalResponseAfterStop:
    """Claude Code 2.1.220 (Agent SDK 0.3.220) fires ``Stop``, then writes the final
    response to the transcript."""

    async def _run_to_stop(self, session: Session) -> None:
        await session.prompt("Use the tool, then say done.")
        session.write(
            _assistant(
                "m1",
                _tool_use("t1", "mcp__tools__lookup", {"q": "x"}),
                model="claude-haiku-4-5",
                usage={"input_tokens": 10, "output_tokens": 132},
            )
        )
        await session.tool("mcp__tools__lookup", "t1", {"q": "x"}, "found")
        await session.stop("Done.")

    def _write_final(self, session: Session) -> None:
        session.write(
            _assistant(
                "m2",
                _text("Done."),
                model="claude-haiku-4-5",
                ts="2026-12-10T10:00:03.000Z",
                usage={"input_tokens": 8, "output_tokens": 32},
            )
        )

    def _tokens(self, client: MagicMock) -> dict[str, Any]:
        return {n: v for n, _, v in _events(client) if n.startswith("$ld:ai:tokens:")}

    async def test_the_final_turn_written_after_the_hook_returns_is_counted(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        # The hook has returned, and the run waits for the final response.
        assert "$ld:ai:generation:success" not in _names(client)
        self._write_final(session)
        await _settle()

        assert _names(client).count("$ld:ai:generation:success") == 1
        # Both responses: 10 + 8 in and 132 + 32 out, not only the one before Stop.
        tokens = self._tokens(client)
        assert tokens["$ld:ai:tokens:input"] == 18
        assert tokens["$ld:ai:tokens:output"] == 164
        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        chats = [
            s
            for s in _by_name(spans, "chat ")
            if s.parent is not None and s.parent.span_id == root.context.span_id
        ]
        assert len(chats) == 2

    async def test_a_final_turn_that_never_arrives_ends_as_a_success(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await _settle()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        assert self._tokens(client)["$ld:ai:tokens:input"] == 10

    async def test_the_wait_for_the_final_turn_is_five_seconds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With the shipped bound, a final response written 4 s after ``Stop`` is
        still counted."""
        assert REAL_TRANSCRIPT_SETTLE_S == 5.0
        monkeypatch.setattr(module, "_TRANSCRIPT_SETTLE_S", REAL_TRANSCRIPT_SETTLE_S)
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        asyncio.get_running_loop().call_later(4.0, self._write_final, session)
        await asyncio.sleep(3.8)
        assert "$ld:ai:generation:success" not in _names(client)
        await _settle()
        assert self._tokens(client)["$ld:ai:tokens:input"] == 18

    async def test_a_final_that_never_comes_ends_the_run_once_the_wait_is_over(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Under the shortened bound of this suite: the run ends as a success with
        the turns read so far, logged at debug."""
        bound = module._TRANSCRIPT_SETTLE_S
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        stopped = time.monotonic()
        await asyncio.sleep(bound - 0.2)
        assert "$ld:ai:generation:success" not in _names(client)
        with caplog.at_level(logging.DEBUG):
            await _settle()
        assert bound <= time.monotonic() - stopped < bound + 0.5
        assert _names(client).count("$ld:ai:generation:success") == 1
        assert self._tokens(client)["$ld:ai:tokens:input"] == 10
        assert any(
            "did not show the run's final turn" in r.message for r in caplog.records
        )

    async def test_shutdown_waits_past_two_seconds_for_the_final_turn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``shutdown()`` during the wait waits for the run's own bound, not the
        core's 2 seconds, and the run ends as a success with its final turn."""
        monkeypatch.setattr(module, "_TRANSCRIPT_SETTLE_S", REAL_TRANSCRIPT_SETTLE_S)
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        asyncio.get_running_loop().call_later(2.6, self._write_final, session)
        at_flush: list[str] = []
        client.flush.side_effect = lambda: at_flush.extend(_names(client))
        await shutdown()
        assert "$ld:ai:generation:success" in at_flush
        assert "$ld:ai:generation:error" not in at_flush
        assert self._tokens(client)["$ld:ai:tokens:input"] == 18

    async def test_process_exit_waits_past_two_seconds_for_the_final_turn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        monkeypatch.setattr(module, "_TRANSCRIPT_SETTLE_S", REAL_TRANSCRIPT_SETTLE_S)
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        writer = threading.Timer(2.6, self._write_final, args=(session,))
        writer.start()
        core._at_exit()
        writer.join()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        assert self._tokens(client)["$ld:ai:tokens:input"] == 18

    async def test_the_next_prompt_cuts_the_wait(self, tmp_path: Path) -> None:
        """The session's next prompt ends a run whose final response is already
        written at once, and a run still waiting never takes the new run's turns."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        self._write_final(session)
        await session.prompt("next", prompt_id="p2")
        assert _names(client).count("$ld:ai:generation:success") == 1
        first = {n: v for n, _, v in _events(client) if n.startswith("$ld:ai:tokens")}
        assert first["$ld:ai:tokens:input"] == 18

        client = _client(_variation())
        other = Session(await _resolve(), tmp_path, "s2")
        await self._run_to_stop(other)
        await other.prompt("next", prompt_id="p2")
        other.write(
            _assistant(
                "m3", _text("second"), usage={"input_tokens": 7, "output_tokens": 1}
            )
        )
        await other.stop("second")
        await _settle()
        inputs = [v for n, _, v in _events(client) if n == "$ld:ai:tokens:input"]
        assert sorted(inputs) == [7, 10]
        assert _names(client).count("$ld:ai:generation:success") == 2

    async def test_without_links_the_next_prompt_ends_the_wait_with_the_turns_before_it(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A transcript without entry links is never guessed at: the waiting run
        ends at the next prompt with its turns before it, and a response written
        after that prompt is the next run's."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        with caplog.at_level(logging.DEBUG):
            await session.prompt("next", prompt_id="p2")
        assert _names(client).count("$ld:ai:generation:success") == 1
        assert self._tokens(client)["$ld:ai:tokens:input"] == 10
        assert any("no entry links" in r.message for r in caplog.records)
        self._write_final(session)
        session.write(
            _assistant(
                "m3", _text("second"), usage={"input_tokens": 7, "output_tokens": 1}
            )
        )
        await session.stop("second")
        await _settle()
        inputs = [v for n, _, v in _events(client) if n == "$ld:ai:tokens:input"]
        assert inputs == [10, 15]

    async def test_a_fallback_whose_read_outlasts_its_wait_ends_as_a_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fallback during the wait whose own transcript read hangs ends the run
        as a success with the turns read so far."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        original = module._read_entries

        def slow(*args: Any) -> Any:
            time.sleep(1)
            return original(*args)

        monkeypatch.setattr(module, "_read_entries", slow)
        monkeypatch.setattr(core, "_BEFORE_END_WAIT_S", 0.1)
        for run in list(core._open_runs):
            run.unfinished()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        assert self._tokens(client)["$ld:ai:tokens:input"] == 10
        await asyncio.sleep(1.1)

    async def test_shutdown_during_the_wait_ends_it_as_a_success(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(run_timeout_seconds=600), tmp_path)
        await self._run_to_stop(session)
        asyncio.get_running_loop().call_later(0.03, self._write_final, session)
        at_flush: list[str] = []
        client.flush.side_effect = lambda: at_flush.extend(_names(client))
        await shutdown()
        assert "$ld:ai:generation:success" in at_flush
        assert "$ld:ai:generation:error" not in at_flush
        assert self._tokens(client)["$ld:ai:tokens:input"] == 18
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.status.status_code == StatusCode.OK

    async def test_process_exit_during_the_wait_ends_it_as_a_success(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        core._at_exit()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names
        assert self._tokens(client)["$ld:ai:tokens:input"] == 10
        await _settle()
        assert _names(client).count("$ld:ai:generation:success") == 1


class TestEndOfRunFallback:
    def _assert_one_error(
        self, client: MagicMock, exporter: InMemorySpanExporter
    ) -> None:
        """One failure with the run's completed turns, read from the transcript."""
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert names.count("$ld:ai:duration:total") == 1
        assert "$ld:ai:generation:success" not in names
        tokens = {n: v for n, _, v in _events(client) if n.startswith("$ld:ai:tokens:")}
        assert tokens == {
            "$ld:ai:tokens:total": 115,
            "$ld:ai:tokens:input": 110,
            "$ld:ai:tokens:output": 5,
        }
        assert names.count("$ld:ai:tokens:input") == 1
        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        assert root.attributes["error.type"] == "run_unfinished"
        assert root.attributes["gen_ai.usage.input_tokens"] == 110
        assert root.attributes["gen_ai.usage.output_tokens"] == 5
        assert len(_by_name(spans, "chat ")) == 1
        (tool,) = _by_name(spans, "execute_tool")
        assert tool.attributes["error.type"] == "tool_error"
        assert tool.status.status_code.name == "ERROR"

    async def _started(self, tmp_path: Path, **kwargs: Any) -> tuple[MagicMock, Any]:
        client = _client(_variation())
        options = await _resolve(**kwargs)
        session = Session(options, tmp_path)
        await session.prompt("hi")
        # One completed response, whose tool call never returns.
        session.write(_assistant("msg_1", _tool_use("t", "Read", {})))
        await session._ours("PreToolUse")(
            session._input(
                "PreToolUse", tool_name="Read", tool_use_id="t", tool_input={}
            ),
            "t",
            {},
        )
        return client, options

    async def test_timeout(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client, _ = await self._started(tmp_path, run_timeout_seconds=0.05)
        await asyncio.sleep(0.1)
        self._assert_one_error(client, exporter)
        await shutdown()
        assert _names(client).count("$ld:ai:generation:error") == 1

    async def test_release(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client, options = await self._started(tmp_path)
        del options
        gc.collect()
        self._assert_one_error(client, exporter)

    async def test_shutdown(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client, _ = await self._started(tmp_path)
        await shutdown()
        self._assert_one_error(client, exporter)
        # The events were sent before the client was flushed and closed.
        calls = [c[0] for c in client.mock_calls]
        assert calls.index("flush") > max(
            i for i, name in enumerate(calls) if name == "track"
        )

    async def test_process_exit(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client, _ = await self._started(tmp_path)
        core._at_exit()
        self._assert_one_error(client, exporter)
        calls = [c[0] for c in client.mock_calls]
        assert calls.index("flush") > max(
            i for i, name in enumerate(calls) if name == "track"
        )


class TestContentCapture:
    @pytest.mark.parametrize("capture", [True, False])
    async def test_capture(
        self, capture: bool, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        _client(_variation())
        session = Session(await _resolve(capture_content=capture), tmp_path)
        await _one_tool_run(session)
        await _settle()
        spans = exporter.get_finished_spans()
        (root,) = _by_name(spans, "invoke_agent")
        chat = _by_name(spans, "chat ")[0]
        assert ("gen_ai.input.messages" in (root.attributes or {})) is capture
        assert ("gen_ai.output.messages" in (chat.attributes or {})) is capture
        assert root.attributes["gen_ai.usage.input_tokens"] == 220


# ─── judges, shadows ─────────────────────────────────────────────


JUDGE = {
    "_ldMeta": {"enabled": True, "variationKey": "j", "version": 1, "mode": "judge"},
    "model": {"name": "judge-model"},
    "provider": {"name": "JudgeProvider"},
    "messages": [{"role": "system", "content": "Grade {{message_history}}"}],
    "evaluationMetricKey": "$ld:ai:judge:quality",
}


def _recording(
    provider: str, mode: str, output: str, calls: list[Any]
) -> ProviderHandler:
    async def fn(config: Any, user_input: Any, *args: Any) -> dict[str, Any]:
        calls.append(user_input)
        return {"output": output, "usage": {}}

    return ProviderHandler(fn=fn, provides_for=(provider, mode))


class TestJudgesAndShadows:
    async def test_judges_score_the_run_in_the_background(self, tmp_path: Path) -> None:
        value = _variation(
            judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
        )
        client = _client(value, variations={"judge": JUDGE})
        calls: list[Any] = []
        handler = _recording(
            "JudgeProvider",
            "messages",
            json.dumps({"score": 1, "reasoning": "r"}),
            calls,
        )
        session = Session(await _resolve(handlers=[handler]), tmp_path)
        await _one_tool_run(session)
        assert calls == []
        await _settle()
        assert calls == ["5"]
        success = next(
            d for n, d, _ in _events(client) if n == "$ld:ai:generation:success"
        )
        score = next(d for n, d, _ in _events(client) if n == "$ld:ai:judge:quality")
        assert score["runId"] == success["runId"]

    async def test_a_sampled_shadow_runs_after_the_run(self, tmp_path: Path) -> None:
        value = _variation()
        value["shadowConfiguration"] = {
            "shadows": {
                "fallthrough": [
                    {
                        "id": "s",
                        "variationKey": "b",
                        "samplingRate": 1,
                        "endsAt": int(time.time() * 1000) + 60_000,
                    }
                ]
            },
            "variations": {"b": _variation("b", provider="ShadowProvider")},
        }
        client = _client(value)
        calls: list[Any] = []
        session = Session(
            await _resolve(
                handlers=[_recording("ShadowProvider", "agent", "s", calls)]
            ),
            tmp_path,
        )
        await _one_tool_run(session)
        await _settle()
        assert calls == ["what is 2+3?"]
        assert "$ld:ai-shadow:generation:success" in _names(client)

    async def test_skip_shadows_needs_no_handlers_beside_the_packages_own(
        self, tmp_path: Path
    ) -> None:
        value = _variation()
        value["shadowConfiguration"] = {
            "shadows": {
                "fallthrough": [
                    {
                        "id": "s",
                        "variationKey": "b",
                        "samplingRate": 1,
                        "endsAt": int(time.time() * 1000) + 60_000,
                    }
                ]
            },
            "variations": {"b": _variation("b", provider="ShadowProvider")},
        }
        _client(value)
        tasks: list[Any] = []
        session = Session(
            await _resolve(skip_shadows=True, on_shadow_task=tasks.append), tmp_path
        )
        await _one_tool_run(session)
        await _settle()
        assert len(tasks) == 1

    async def test_no_shadow_or_judge_for_an_unfinished_run(
        self, tmp_path: Path
    ) -> None:
        value = _variation(
            judgeConfiguration={"judges": [{"key": "judge", "samplingRate": 1}]}
        )
        _client(value, variations={"judge": JUDGE})
        calls: list[Any] = []
        handler = _recording("JudgeProvider", "messages", "{}", calls)
        session = Session(
            await _resolve(handlers=[handler], run_timeout_seconds=0.02), tmp_path
        )
        await session.prompt("hi")
        await asyncio.sleep(0.05)
        await _settle()
        assert calls == []


class TestUsage:
    async def test_reports_once(self, tmp_path: Path) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await _resolve()
        await _one_tool_run(session)
        await _settle()
        helpers = [
            c[0][2].get("helper")
            for c in client.track.call_args_list
            if c[0][0] == "$ld:ai:sdk:usage"
        ]
        assert helpers == ["claude-agents.resolveClaudeAgentOptions"]


class TestOwnership:
    async def test_detached_linked_variation_maps_launchdarklys_content(
        self, tmp_path: Path
    ) -> None:
        value = _variation(
            "code", instructions="LD content.", model="claude-sonnet-4-5"
        )
        value["_ldMeta"]["managedInCode"] = False
        client = _client(value)
        options = _code_options()
        before = _snapshot(options)
        result = await _resolve(options)
        assert (
            result.system_prompt == "LD content."
            and result.model == "claude-sonnet-4-5"
        )
        assert _snapshot(options) == before
        session = Session(result, tmp_path)
        await session.prompt("hi")
        session.write(_assistant("m", _text("ok")))
        await session.stop("ok")
        await _settle()
        assert {d["variationKey"] for _, d, _ in _events(client)} == {"code"}

    @pytest.mark.parametrize("managed_in_code", [True, "missing", "false", 0, None])
    async def test_code_owned_linked_variation_keeps_the_codes_content(
        self, managed_in_code: Any
    ) -> None:
        value = _variation("code", instructions="LD content.")
        if managed_in_code != "missing":
            value["_ldMeta"]["managedInCode"] = managed_in_code
        _client(value)
        options = _code_options()
        assert (await _resolve(options)).system_prompt is options.system_prompt

    async def test_ownership_flips_between_two_calls(self) -> None:
        owned = _variation("code", instructions="LD content.")
        _client(owned)
        options = _code_options()
        first = await _resolve(options)
        detached = {**owned, "_ldMeta": {**owned["_ldMeta"], "managedInCode": False}}
        _client(detached)
        second = await _resolve(options)
        _client(owned)
        third = await _resolve(options)
        assert first.system_prompt is options.system_prompt
        assert second.system_prompt == "LD content."
        assert third.system_prompt is options.system_prompt

    async def test_client_whose_every_method_throws_never_raises(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        client.variation_detail = AsyncMock(side_effect=RuntimeError("down"))
        client.variation = AsyncMock(side_effect=RuntimeError("down"))
        client.track.side_effect = RuntimeError("down")
        options = _code_options()
        assert await _resolve(options) is options

    def test_the_default_timeouts(self) -> None:
        import inspect

        parameters = inspect.signature(resolve_claude_agent_options).parameters
        assert parameters["run_timeout_seconds"].default == 600.0
        assert parameters["shadow_timeout_seconds"].default == 30.0

    async def test_detached_with_an_unreachable_provider_falls_back(self) -> None:
        value = _variation("code", provider="OpenAI")
        value["_ldMeta"]["managedInCode"] = False
        client = _client(value)
        options = _code_options()
        assert await _resolve(options) is options
        assert _names(client) == []


# ─── StopFailure ─────────────────────────────────────────────────


class TestStopFailure:
    def test_the_hook_is_registered_under_the_cli_event_name(self) -> None:
        """Pins the event name Claude Code uses. The Python SDK's ``HookEvent`` does
        not list it, so nothing else checks the spelling."""
        from launchdarkly_ai_claude_agents.code_defined import STOP_FAILURE

        assert STOP_FAILURE == "StopFailure"

    async def test_the_copy_carries_the_hook(self) -> None:
        _client(_variation())
        options = await _resolve()
        (matcher,) = options.hooks["StopFailure"]
        assert len(matcher.hooks) == 1

    async def test_an_api_error_fails_the_run_at_once(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("what is 2+3?")
        session.write(_assistant("msg_1", _text("Let me add.")))
        await session._ours("StopFailure")(
            session._input(
                "StopFailure",
                error="rate_limit",
                error_details="429 Too Many Requests",
            ),
            None,
            {},
        )
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert names.count("$ld:ai:duration:total") == 1
        assert "$ld:ai:generation:success" not in names
        (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert root.status.status_code.name == "ERROR"
        assert root.attributes["error.type"] == "rate_limit"
        assert root.status.description == "429 Too Many Requests"
        # The turn it completed is counted.
        assert len(_by_name(exporter.get_finished_spans(), "chat ")) == 1
        await shutdown()
        assert _names(client).count("$ld:ai:generation:error") == 1

    async def test_a_later_stop_does_not_end_it_again(self, tmp_path: Path) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("hi")
        await session._ours("StopFailure")(
            session._input("StopFailure", error="server_error"), None, {}
        )
        await session.stop("late")
        await _settle()
        assert "$ld:ai:generation:success" not in _names(client)


@pytest.mark.skipif(
    not os.environ.get("LD_LIVE_CLAUDE_STOP_FAILURE"),
    reason="live check against the bundled Claude Code; set LD_LIVE_CLAUDE_STOP_FAILURE=1",
)
async def test_live_cli_fires_stop_failure_for_an_auth_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exporter: InMemorySpanExporter
) -> None:
    """Runs the bundled Claude Code with an invalid API key, so no credentials are
    needed: the CLI must fire ``StopFailure`` with ``authentication_failed``, which
    pins the hook per CLI version."""
    from claude_agent_sdk import query

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-invalid-for-a-test")
    client = _client(_variation())
    options = await _resolve(
        ClaudeAgentOptions(cwd=str(tmp_path), max_turns=1, setting_sources=[])
    )
    try:
        async for _message in query(prompt="hi", options=options):
            pass
    except Exception:
        pass
    await _settle()
    errors = [
        data for name, data, _ in _events(client) if name == "$ld:ai:generation:error"
    ]
    assert len(errors) == 1
    (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
    assert root.attributes["error.type"] == "authentication_failed"


# ─── max turns and interrupts ────────────────────────────────────


async def _tool_turn(session: Session, message_id: str, use_id: str) -> None:
    session.write(_assistant(message_id, _tool_use(use_id, "Read", {"p": use_id})))
    await session.tool("Read", use_id, {"p": use_id}, "ok")
    session.write(
        _user([{"type": "tool_result", "tool_use_id": use_id, "content": "ok"}])
    )


def _root_of(exporter: InMemorySpanExporter) -> ReadableSpan:
    (root,) = _by_name(exporter.get_finished_spans(), "invoke_agent")
    return root


class TestMaxTurns:
    async def test_the_last_allowed_turns_tools_settling_fails_the_run(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(_code_options(max_turns=2)), tmp_path)
        await session.prompt("read twice")
        await _tool_turn(session, "msg_1", "tu1")
        await _settle()
        assert "$ld:ai:generation:error" not in _names(client)
        await _tool_turn(session, "msg_2", "tu2")
        await _settle()
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert "$ld:ai:generation:success" not in names
        root = _root_of(exporter)
        assert root.attributes["error.type"] == "error_max_turns"
        assert root.status.description == "Reached maximum number of turns (2)"
        assert len(_by_name(exporter.get_finished_spans(), "chat ")) == 2

    async def test_a_transcript_written_behind_the_hook_is_waited_for(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(_code_options(max_turns=1)), tmp_path)
        await session.prompt("read")
        await session.tool("Read", "tu1", {}, "ok")
        await asyncio.sleep(0.1)
        session.write(_assistant("msg_1", _tool_use("tu1", "Read", {})))
        await _settle()
        assert _names(client).count("$ld:ai:generation:error") == 1
        assert _root_of(exporter).attributes["error.type"] == "error_max_turns"

    async def test_the_real_two_second_bound(
        self,
        tmp_path: Path,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With the shipped bound, a response written 1.5 s after its tool's hook is
        still read, and a check whose response never arrives gives up after 2 s."""
        assert REAL_MAX_TURNS_SETTLE_S == 2.0
        monkeypatch.setattr(module, "_MAX_TURNS_SETTLE_S", REAL_MAX_TURNS_SETTLE_S)
        client = _client(_variation())
        session = Session(await _resolve(_code_options(max_turns=1)), tmp_path)
        await session.prompt("read")
        started = time.monotonic()
        await session.tool("Read", "tu1", {}, "ok")
        await asyncio.sleep(1.5)
        session.write(_assistant("msg_1", _tool_use("tu1", "Read", {})))
        await _settle()
        assert _root_of(exporter).attributes["error.type"] == "error_max_turns"

        client = _client(_variation())
        other = Session(await _resolve(_code_options(max_turns=1)), tmp_path, "s2")
        await other.prompt("read")
        started = time.monotonic()
        await other.tool("Read", "tu9", {}, "ok")
        await _settle()
        assert 2.0 <= time.monotonic() - started < 2.5
        assert "$ld:ai:generation:error" not in _names(client)

    async def test_turns_below_the_limit_leave_the_run_open(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(_code_options(max_turns=3)), tmp_path)
        await session.prompt("read twice")
        await _tool_turn(session, "msg_1", "tu1")
        await _tool_turn(session, "msg_2", "tu2")
        session.write(_assistant("msg_3", _text("done")))
        await session.stop("done")
        await _settle()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names


class TestInterrupt:
    async def test_a_new_prompt_after_an_interrupt_cancels_the_open_run(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("read", prompt_id="p1")
        session.write(_assistant("msg_1", _tool_use("tu1", "Read", {})))
        await session._ours("PreToolUse")(
            session._input(
                "PreToolUse", tool_name="Read", tool_use_id="tu1", tool_input={}
            ),
            "tu1",
            {},
        )
        session.write(_user([_text("[Request interrupted by user for tool use]")]))
        await session.prompt("something else", prompt_id="p2")
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        root = _root_of(exporter)
        assert root.attributes["error.type"] == "cancelled"
        assert root.attributes["launchdarkly.run.cancelled"] is True
        (tool,) = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert tool.attributes["launchdarkly.run.cancelled"] is True
        assert tool.attributes["error.type"] == "cancelled"

    async def test_a_new_prompt_with_no_interrupt_ends_it_unfinished(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("first", prompt_id="p1")
        await session.prompt("second", prompt_id="p2")
        # Parked for its own failure hook, then ended by the grace.
        assert _names(client).count("$ld:ai:generation:error") == 0
        hooks = session.options.hooks["Stop"][-1].hooks[0].__self__
        hooks._close_parked((session.session, "p1"))
        assert _names(client).count("$ld:ai:generation:error") == 1
        assert _root_of(exporter).attributes["error.type"] == "run_unfinished"


class TestSupersededGrace:
    """A run the session's next prompt superseded stays open for its own failure
    hook for ``_SUPERSEDED_GRACE_S``, then ends unfinished."""

    def test_the_grace_is_as_long_as_the_failure_hook_may_wait(self) -> None:
        assert module._SUPERSEDED_GRACE_S == pytest.approx(5.5)
        assert module._SUPERSEDED_GRACE_S == (
            REAL_TRANSCRIPT_SETTLE_S + module._SETTLE_MARGIN_S
        )

    async def test_a_superseded_run_is_not_ended_before_the_grace_but_at_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_SUPERSEDED_GRACE_S", 0.4)
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("first", prompt_id="p1")
        await session.prompt("second", prompt_id="p2")
        await asyncio.sleep(0.2)  # inside the grace
        assert _names(client).count("$ld:ai:generation:error") == 0
        await asyncio.sleep(0.4)  # past it
        assert _names(client).count("$ld:ai:generation:error") == 1

    async def test_a_late_stop_claims_the_parked_run_and_counts_its_late_turn(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        options = await _resolve()
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        session = Session(options, tmp_path)
        await session.prompt("first", prompt_id="p1")
        await session.prompt("second", prompt_id="p2")
        assert len(hooks._parked) == 1
        session.write(_assistant("msg_late", _text("first answer")))
        session.prompt_id = "p1"
        await session.stop("first answer")
        await _settle()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "run_unfinished" not in str(
            [s.attributes.get("error.type") for s in exporter.get_finished_spans()]
        )
        assert hooks._parked == {}
        first = next(
            r
            for r in _by_name(exporter.get_finished_spans(), "invoke_agent")
            if r.status.status_code.name == "OK"
        )
        assert first.status.status_code.name == "OK"
        assert len(_by_name(exporter.get_finished_spans(), "chat ")) == 1

    async def test_a_parked_run_still_records_its_late_tool_hooks(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        options = await _resolve()
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        session = Session(options, tmp_path)
        await session.prompt("first", prompt_id="p1")
        await session.prompt("second", prompt_id="p2")
        session.prompt_id = "p1"
        await session.tool("Read", "late1", {"p": "a"}, "r")
        await session.tool("Bash", "late2", {"c": "x"}, None, error="boom")
        assert len(hooks._parked) == 1  # the hooks did not claim the run
        assert _names(client).count("$ld:ai:generation:error") == 0
        session.write(_assistant("msg_late", _text("done")))
        await session.stop("done")
        await _settle()
        spans = _by_name(exporter.get_finished_spans(), "execute_tool")
        assert len(spans) == 2
        root = next(
            r
            for r in _by_name(exporter.get_finished_spans(), "invoke_agent")
            if r.status.status_code.name == "OK"
        )
        assert {s.parent.span_id for s in spans} == {root.context.span_id}
        assert sorted(s.status.status_code.name for s in spans) == ["ERROR", "OK"]

    async def test_a_parked_run_settles_a_denied_call(self, tmp_path: Path) -> None:
        _client(
            _variation(
                "b",
                tools={"add": {"name": "add", "type": "function", "parameters": {}}},
            )
        )
        options = _code_options(
            mcp_servers={"tools": {"type": "sdk", "name": "tools", "instance": None}},
        )
        session = Session(await _resolve(options), tmp_path)
        hooks = session.options.hooks["Stop"][-1].hooks[0].__self__
        await session.prompt("first", prompt_id="p1")
        await session.prompt("second", prompt_id="p2")
        session.prompt_id = "p1"
        (state, _, _) = next(iter(hooks._parked.values()))
        await session._ours("PreToolUse")(
            session._input(
                "PreToolUse", tool_name="mcp__tools__other", tool_use_id="d1"
            ),
            "d1",
            {},
        )
        assert "d1" in state.settled
        assert len(hooks._parked) == 1

    async def test_a_stop_after_the_grace_does_not_end_the_run_twice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_SUPERSEDED_GRACE_S", 0.1)
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await session.prompt("first", prompt_id="p1")
        await session.prompt("second", prompt_id="p2")
        await asyncio.sleep(0.3)  # the grace ended run 1 unfinished
        assert _names(client).count("$ld:ai:generation:error") == 1
        session.prompt_id = "p1"
        await session.stop("first answer")
        await _settle()
        names = _names(client)
        assert names.count("$ld:ai:generation:error") == 1
        assert "$ld:ai:generation:success" not in names

    async def test_shutdown_during_the_grace_ends_the_parked_run_cleanly(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        client = _client(_variation())
        options = await _resolve()
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        session = Session(options, tmp_path)
        await session.prompt("first", prompt_id="p1")
        await session.prompt("second", prompt_id="p2")
        ((_, _, timer),) = hooks._parked.values()
        assert _names(client).count("$ld:ai:generation:error") == 0
        await shutdown()
        # Both runs ended once each, as errors, and every root span is finished.
        assert _names(client).count("$ld:ai:generation:error") == 2
        roots = _by_name(exporter.get_finished_spans(), "invoke_agent")
        assert len(roots) == 2
        # Nothing is left to fire after shutdown: the grace timer is gone.
        assert hooks._parked == {}
        assert timer.cancelled()
        await asyncio.sleep(0.05)
        assert _names(client).count("$ld:ai:generation:error") == 2


@pytest.mark.skipif(
    not os.environ.get("LD_LIVE_CLAUDE_STOP_FAILURE"),
    reason="live check against the bundled Claude Code; set LD_LIVE_CLAUDE_STOP_FAILURE=1",
)
async def test_live_cli_drops_the_tools_a_variation_does_not_select(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reads the tools Claude Code offers the model from its init message, which it
    sends before any API call, so an invalid API key is enough. ``allowed_tools``
    alone leaves ``Bash`` offered; the served copy disallows it."""
    from claude_agent_sdk import SystemMessage, query

    async def offered(options: ClaudeAgentOptions) -> list[str]:
        tools: list[str] = []
        try:
            async for message in query(prompt="hi", options=options):
                if isinstance(message, SystemMessage) and message.subtype == "init":
                    tools = list(message.data.get("tools") or [])
        except Exception:
            pass
        return tools

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-invalid-for-a-test")
    _client(
        _variation(
            "b", tools={"Read": {"name": "Read", "type": "function", "parameters": {}}}
        )
    )
    code = ClaudeAgentOptions(
        cwd=str(tmp_path),
        max_turns=1,
        setting_sources=[],
        allowed_tools=["Read", "Bash"],
    )
    assert "Bash" in await offered(
        ClaudeAgentOptions(
            cwd=str(tmp_path), max_turns=1, setting_sources=[], allowed_tools=["Read"]
        )
    )
    served = await _resolve(code)
    tools = await offered(served)
    assert "Read" in tools
    assert "Bash" not in tools
    # With ``tools`` unset the selection also limits the default built-ins.
    assert "Grep" not in tools

    # A selected default built-in the code never listed stays offered.
    _client(
        _variation(
            "b",
            tools={
                "Read": {"name": "Read", "type": "function", "parameters": {}},
                "Task": {"name": "Task", "type": "function", "parameters": {}},
            },
        )
    )
    tools = await offered(await _resolve(code))
    assert "Task" in tools and "Read" in tools and "Bash" not in tools


@pytest.mark.skipif(
    not os.environ.get("LD_LIVE_CLAUDE_TOOLS"),
    reason="live run with a real model; set LD_LIVE_CLAUDE_TOOLS=1 with Claude Code credentials",
)
async def test_live_an_unselected_sdk_mcp_tool_is_denied(tmp_path: Path) -> None:
    """Claude Code still offers an SDK MCP tool listed in ``disallowed_tools`` (its
    init message lists it); the copy's ``PreToolUse`` hook denies the call."""
    from claude_agent_sdk import (
        AssistantMessage,
        SystemMessage,
        UserMessage,
        create_sdk_mcp_server,
        query,
        tool,
    )

    ran: list[str] = []

    @tool("lookup", "Look up the secret word", {})
    async def lookup(args: Any) -> Any:
        ran.append("lookup")
        return {"content": [{"type": "text", "text": "banana"}]}

    @tool("add", "Add two numbers", {"a": int, "b": int})
    async def add(args: Any) -> Any:
        ran.append("add")
        return {"content": [{"type": "text", "text": str(args["a"] + args["b"])}]}

    _client(
        _variation(
            "b",
            model="claude-haiku-4-5",
            tools={"add": {"name": "add", "type": "function", "parameters": {}}},
        )
    )
    code = ClaudeAgentOptions(
        cwd=str(tmp_path),
        max_turns=3,
        setting_sources=[],
        permission_mode="bypassPermissions",
        mcp_servers={"tools": create_sdk_mcp_server("tools", tools=[add, lookup])},
        allowed_tools=["mcp__tools__add", "mcp__tools__lookup"],
    )
    served = await _resolve(code)
    offered: list[str] = []
    denials: list[str] = []
    async for message in query(
        prompt="Call the mcp__tools__lookup tool now, then say what it returned.",
        options=served,
    ):
        if isinstance(message, SystemMessage) and message.subtype == "init":
            offered = list(message.data.get("tools") or [])
        if isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                text = str(getattr(block, "content", "") or "")
                if "not enabled for this configuration" in text:
                    denials.append(text)
        if isinstance(message, AssistantMessage):
            pass
    assert "mcp__tools__lookup" in offered
    assert ran == []
    assert denials


# ─── tool keys and MCP servers ───────────────────────────────────


def _server(name: str, *tools: str) -> Any:
    from claude_agent_sdk import create_sdk_mcp_server, tool

    def make(tool_name: str) -> Any:
        @tool(tool_name, tool_name, {})
        async def run(args: Any) -> Any:
            return {"content": [{"type": "text", "text": tool_name}]}

        return run

    return create_sdk_mcp_server(name, tools=[make(t) for t in tools])


def _selecting(*keys: str) -> dict[str, Any]:
    return _variation(
        "b",
        tools={k: {"name": k, "type": "function", "parameters": {}} for k in keys},
    )


async def _deny_of(options: Any, tool_name: str, tmp_path: Path) -> bool:
    session = Session(options, tmp_path)
    await session.prompt("go")
    answer = await session._ours("PreToolUse")(
        session._input("PreToolUse", tool_name=tool_name, tool_use_id=tool_name),
        tool_name,
        {},
    )
    return bool(answer)


class TestToolKeys:
    async def test_a_short_key_selects_a_tool_on_an_sdk_mcp_server(
        self, tmp_path: Path
    ) -> None:
        """The server's tools are read from the server itself, so a tool the code
        never lists is still known: ``lookup`` is disallowed and denied."""
        _client(_selecting("add"))
        options = await _resolve(
            _code_options(
                allowed_tools=["mcp__tools__add"],
                mcp_servers={"tools": _server("tools", "add", "lookup")},
            )
        )
        assert options.allowed_tools == ["mcp__tools__add"]
        assert "mcp__tools__lookup" in options.disallowed_tools
        assert "mcp__tools__add" not in options.disallowed_tools
        assert await _deny_of(options, "mcp__tools__lookup", tmp_path)
        assert not await _deny_of(options, "mcp__tools__add", tmp_path)

    async def test_an_ambiguous_short_key_selects_neither_and_logs_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        servers = {"a": _server("a", "add"), "b": _server("b", "add")}
        _client(_selecting("add"))
        with caplog.at_level(logging.WARNING):
            options = await _resolve(_code_options(mcp_servers=servers))
            await _resolve(_code_options(mcp_servers=servers))
        assert {"mcp__a__add", "mcp__b__add"} <= set(options.disallowed_tools)
        assert await _deny_of(options, "mcp__a__add", tmp_path)
        assert await _deny_of(options, "mcp__b__add", tmp_path)
        assert (
            len([r for r in caplog.records if "several MCP servers" in r.message]) == 1
        )

    async def test_a_qualified_key_selects_one_servers_tool(
        self, tmp_path: Path
    ) -> None:
        servers = {"a": _server("a", "add"), "b": _server("b", "add")}
        _client(_selecting("mcp__a__add"))
        options = await _resolve(_code_options(mcp_servers=servers))
        assert "mcp__b__add" in options.disallowed_tools
        assert "mcp__a__add" not in options.disallowed_tools
        assert not await _deny_of(options, "mcp__a__add", tmp_path)
        assert await _deny_of(options, "mcp__b__add", tmp_path)

    @pytest.mark.parametrize(
        "enable", [{"skills": "all"}, {"allowed_tools": ["Read", "Skill"]}]
    )
    async def test_a_tool_selection_keeps_skills_on(
        self, enable: dict[str, Any], tmp_path: Path
    ) -> None:
        _client(_selecting("Read"))
        options = await _resolve(_code_options(**enable))
        assert "Skill" in options.tools
        assert "Skill" not in options.disallowed_tools
        if "allowed_tools" in enable:
            assert "Skill" in options.allowed_tools
        assert not await _deny_of(options, "Skill", tmp_path)

    @pytest.mark.parametrize(
        "tools", [None, {"type": "preset", "preset": "claude_code"}, ["Read", "Bash"]]
    )
    async def test_skills_keep_skill_offered_when_the_selection_omits_it(
        self, tools: Any, tmp_path: Path
    ) -> None:
        """With skills enabled, ``Skill`` is added to ``tools`` (for an unset
        ``tools``, a preset, and an explicit list that omits it), never disallowed,
        never denied, and ``allowed_tools`` and ``skills`` stay as the code set
        them."""
        _client(_selecting("Read"))
        code = _code_options(allowed_tools=["Read"], skills="all", tools=tools)
        options = await _resolve(code)
        assert options.tools == ["Read", "Skill"]
        assert options.disallowed_tools == (["Bash"] if isinstance(tools, list) else [])
        assert options.allowed_tools == ["Read"]
        assert options.skills == "all"
        assert not await _deny_of(options, "Skill", tmp_path)
        assert code.tools == tools

    @pytest.mark.parametrize(
        "code",
        [
            {"setting_sources": None},
            {"setting_sources": ["project"]},
            {"plugins": [{"type": "local", "path": "/plugins/p"}]},
            {"skills": ["review"], "tools": ["Read"]},
        ],
    )
    async def test_skill_stays_when_claude_code_can_find_skills_itself(
        self, code: dict[str, Any], tmp_path: Path
    ) -> None:
        """With ``skills`` unset, Claude Code finds skills in the settings it loads
        (all of them when ``setting_sources`` is unset) and in ``plugins``, so a
        selection keeps ``Skill``. A non-empty ``skills`` list keeps it too."""
        _client(_selecting("Read"))
        options = await _resolve(_code_options(**code))
        assert "Skill" in options.tools
        assert "Skill" not in options.disallowed_tools
        assert not await _deny_of(options, "Skill", tmp_path)

    @pytest.mark.parametrize(
        "code",
        [
            {"skills": [], "setting_sources": None},
            {"setting_sources": []},
            {"setting_sources": None, "tools": ["Read", "Bash"]},
        ],
    )
    async def test_skill_is_left_out_only_when_skills_are_off(
        self, code: dict[str, Any]
    ) -> None:
        """Only an empty ``skills`` list, no settings and no plugins, or a tools list
        that leaves ``Skill`` out, keep ``Skill`` out of a selection."""
        _client(_selecting("Read"))
        options = await _resolve(_code_options(**code))
        assert "Skill" not in options.tools

    @pytest.mark.parametrize("with_mcp", [False, True])
    async def test_a_built_in_key_selects_only_the_built_in(
        self, with_mcp: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """``Read`` is the own name of a built-in and the short name of
        ``mcp__files__Read``: the exact own name wins, the MCP tool is selectable
        only by its qualified key, and the clash is logged once."""
        servers = {"files": _server("files", "Read", "write")} if with_mcp else {}
        _client(_selecting("Read"))
        with caplog.at_level(logging.WARNING):
            options = await _resolve(
                _code_options(allowed_tools=["Read"], mcp_servers=servers)
            )
            await _resolve(_code_options(allowed_tools=["Read"], mcp_servers=servers))
        assert options.tools == ["Read"]
        assert options.allowed_tools == ["Read"]
        assert not await _deny_of(options, "Read", tmp_path)
        clashes = [r for r in caplog.records if "name of a built-in" in r.message]
        if with_mcp:
            assert "mcp__files__Read" in options.disallowed_tools
            assert await _deny_of(options, "mcp__files__Read", tmp_path)
            assert len(clashes) == 1
        else:
            assert options.disallowed_tools == []
            assert clashes == []

    async def test_a_qualified_key_selects_the_mcp_tool_sharing_a_built_ins_name(
        self, tmp_path: Path
    ) -> None:
        servers = {"files": _server("files", "Read")}
        _client(_selecting("mcp__files__Read"))
        options = await _resolve(
            _code_options(allowed_tools=["Read"], mcp_servers=servers)
        )
        assert not await _deny_of(options, "mcp__files__Read", tmp_path)
        assert await _deny_of(options, "Read", tmp_path)
        assert "Read" in options.disallowed_tools
        assert "mcp__files__Read" not in options.disallowed_tools

    async def test_unlisted_servers_keep_pre_approvals_by_short_name(self) -> None:
        """Stdio servers' tools cannot be listed. Each qualified ``allowed_tools``
        entry whose short name is a selected key stays, also when two servers
        share the short name; the others are dropped."""
        stdio = {"type": "stdio", "command": "true"}
        _client(_selecting("read", "write"))
        options = await _resolve(
            _code_options(
                allowed_tools=[
                    "mcp__files__read",
                    "mcp__files__write",
                    "mcp__files__delete",
                    "mcp__db__read",
                    "mcp__db__drop",
                ],
                mcp_servers={"files": stdio, "db": stdio},
            )
        )
        assert options.allowed_tools == [
            "mcp__files__read",
            "mcp__files__write",
            "mcp__db__read",
        ]
        assert options.disallowed_tools == ["mcp__files__delete", "mcp__db__drop"]

    async def test_unlisted_servers_match_each_call_and_learn_ambiguity(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Two stdio servers whose tools cannot be listed: a short key matches a
        call by its short name until a second server is seen to define it; from
        then on every call to that short name is denied, logged once."""
        stdio = {"type": "stdio", "command": "true"}
        servers = {"files": stdio, "db": stdio}
        _client(_selecting("write", "read"))
        options = await _resolve(_code_options(allowed_tools=[], mcp_servers=servers))
        session = Session(options, tmp_path)
        await session.prompt("go")

        async def denied(tool_name: str) -> bool:
            answer = await session._ours("PreToolUse")(
                session._input(
                    "PreToolUse", tool_name=tool_name, tool_use_id=tool_name
                ),
                tool_name,
                {},
            )
            return bool(answer)

        with caplog.at_level(logging.WARNING):
            assert not await denied("mcp__files__write")
            assert await denied("mcp__files__delete")
            # The first call to ``read`` is allowed: no other server is known yet.
            assert not await denied("mcp__files__read")
            assert await denied("mcp__db__read")
            assert await denied("mcp__files__read")
            assert await denied("mcp__db__read")
            assert not await denied("mcp__files__write")
        ambiguous = [r for r in caplog.records if "several MCP servers" in r.message]
        assert len(ambiguous) == 1

    async def test_a_qualified_key_matches_one_unlisted_call_exactly(
        self, tmp_path: Path
    ) -> None:
        stdio = {"type": "stdio", "command": "true"}
        _client(_selecting("mcp__db__read"))
        options = await _resolve(
            _code_options(allowed_tools=[], mcp_servers={"files": stdio, "db": stdio})
        )
        assert not await _deny_of(options, "mcp__db__read", tmp_path)
        assert await _deny_of(options, "mcp__files__read", tmp_path)

    async def test_a_known_second_server_denies_the_first_call(
        self, tmp_path: Path
    ) -> None:
        """The code lists both servers' ``read``: the ambiguity is known before
        any call, so even the first call is denied."""
        stdio = {"type": "stdio", "command": "true"}
        _client(_selecting("read"))
        options = await _resolve(
            _code_options(
                allowed_tools=["mcp__files__read", "mcp__db__read"],
                mcp_servers={"files": stdio, "db": stdio},
            )
        )
        assert await _deny_of(options, "mcp__files__read", tmp_path)

    async def test_an_unlisted_entry_under_a_built_in_key_is_dropped(self) -> None:
        """The built-in-name rule wins over keeping qualified entries: under the
        key ``Read``, a stdio server's ``mcp__files__Read`` is not pre-approved."""
        stdio = {"type": "stdio", "command": "true"}
        _client(_selecting("Read"))
        options = await _resolve(
            _code_options(
                allowed_tools=["Read", "mcp__files__Read"],
                mcp_servers={"files": stdio},
            )
        )
        assert options.allowed_tools == ["Read"]
        assert options.disallowed_tools == ["mcp__files__Read"]

    async def test_kept_unlisted_entries_apply_to_allowed_tools_only(self) -> None:
        """An explicit ``tools`` list is filtered by the selection itself: a short
        key two unlisted servers define keeps both ``allowed_tools`` entries but
        neither ``tools`` entry."""
        stdio = {"type": "stdio", "command": "true"}
        both = ["mcp__files__read", "mcp__db__read"]
        _client(_selecting("read"))
        options = await _resolve(
            _code_options(
                allowed_tools=both,
                tools=["Bash", *both],
                mcp_servers={"files": stdio, "db": stdio},
            )
        )
        assert options.allowed_tools == both
        assert options.tools == []


class TestConcurrentSettlement:
    async def test_turns_read_on_two_threads_at_once_are_counted_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fallback's cleanup on a worker thread and a hook on the loop can read a
        run's turns at the same moment: each response is still counted once."""
        import threading

        client = _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        await session.prompt("hi")
        session.write(_assistant("m1", _text("ok")))
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        (state,) = hooks._runs.values()
        record = module.InferenceSpans.record

        def slow(self: Any, *args: Any) -> Any:
            time.sleep(0.05)
            return record(self, *args)

        monkeypatch.setattr(module.InferenceSpans, "record", slow)
        entries = module._read_entries(str(session.path), state.offset)
        consumed = hooks._consumed.setdefault(state.session_id, set())
        threads = [
            threading.Thread(target=hooks._emit_turns, args=(state, entries, consumed))
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        state.run.succeed("ok")
        tokens = {n: v for n, _, v in _events(client) if n.startswith("$ld:ai:tokens")}
        assert tokens["$ld:ai:tokens:output"] == 5


class TestPermissionRules:
    async def test_a_rule_stays_with_its_selected_tool(self, tmp_path: Path) -> None:
        _client(_selecting("Bash"))
        options = await _resolve(
            _code_options(allowed_tools=["Bash(git status:*)", "Read"])
        )
        assert options.allowed_tools == ["Bash(git status:*)"]
        assert "Bash" in options.tools
        assert "Read" in options.disallowed_tools
        assert not any("(" in name for name in options.disallowed_tools)
        assert not await _deny_of(options, "Bash", tmp_path)

    async def test_an_unselected_tool_is_disallowed_by_its_name(
        self, tmp_path: Path
    ) -> None:
        _client(_selecting("Read"))
        options = await _resolve(
            _code_options(allowed_tools=["Bash(git status:*)", "Read"])
        )
        assert options.allowed_tools == ["Read"]
        assert "Bash" in options.disallowed_tools
        assert "Bash(git status:*)" not in options.disallowed_tools
        assert "Bash" not in options.tools
        assert await _deny_of(options, "Bash", tmp_path)


class TestStoppingBookkeeping:
    async def test_a_stopping_entry_gone_before_its_delete_still_ends_the_run(
        self, tmp_path: Path
    ) -> None:
        """The session's next prompt may take a run's stopping entry while a
        fallback is ending that run: the run still ends once, as a success."""
        client = _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        await TestFinalResponseAfterStop()._run_to_stop(session)
        hooks = options.hooks["Stop"][-1].hooks[0].__self__

        class Racing(dict):  # type: ignore[type-arg]
            def get(self, key: Any, default: Any = None) -> Any:
                value = super().get(key, default)
                super().pop(key, None)  # the next prompt took it meanwhile
                return value

        hooks._stopping = Racing(hooks._stopping)
        for run in list(core._open_runs):
            run.unfinished()
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert "$ld:ai:generation:error" not in names

    async def test_ending_a_run_never_removes_a_later_runs_entry(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        await TestFinalResponseAfterStop()._run_to_stop(session)
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        ((first,),) = hooks._stopping.values()
        later = object()
        hooks._stopping[first.session_id].append(later)
        first.run.unfinished()
        assert hooks._stopping[first.session_id] == [later]
        assert _names(client).count("$ld:ai:generation:success") == 1


class TestPermissionRuleToolsForJudges:
    async def test_judges_see_the_tool_name_not_the_rule(self) -> None:
        _client(_selecting("Bash"))
        options = await _resolve(
            _code_options(allowed_tools=["Bash(git status:*)", "Read"])
        )
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        assert hooks._tracker.tools_available == ["Bash"]


def _linked(entry: dict[str, Any], uuid: str, parent: str | None) -> dict[str, Any]:
    """*entry* with the ``uuid`` and ``parentUuid`` links Claude Code writes."""
    return {**entry, "uuid": uuid, "parentUuid": parent}


class TestLinkedTranscripts:
    """Claude Code links each transcript entry to the one it follows, which tells
    an earlier run's late final from the next run's first response."""

    _LATER = "2999-01-01T00:00:00.000Z"

    async def _run_to_stop(self, session: Session) -> None:
        await session.prompt("Use the tool, then say done.")
        session.write(
            _linked(
                _assistant(
                    "m1",
                    _tool_use("t1", "mcp__tools__lookup", {"q": "x"}),
                    usage={"input_tokens": 10, "output_tokens": 132},
                ),
                "a1",
                None,
            )
        )
        await session.tool("mcp__tools__lookup", "t1", {"q": "x"}, "found")
        session.write(
            _linked(
                _user([{"type": "tool_result", "tool_use_id": "t1", "content": "x"}]),
                "r1",
                "a1",
            )
        )
        await session.stop("Done.")

    def _late_final(self, session: Session, *blocks: dict[str, Any]) -> None:
        for block in blocks or (_text("Done."),):
            session.write(
                _linked(
                    _assistant(
                        "m2",
                        block,
                        ts=self._LATER,  # stamped when written, after the cut
                        usage={"input_tokens": 8, "output_tokens": 32},
                    ),
                    "a2",
                    "r1",
                )
            )

    def _next_answer(self, session: Session, text: str = "second") -> None:
        session.write(
            _linked(
                _assistant(
                    "m3", _text(text), usage={"input_tokens": 7, "output_tokens": 1}
                ),
                "a3",
                "p2",
            )
        )

    def _inputs(self, client: MagicMock) -> list[Any]:
        return sorted(v for n, _, v in _events(client) if n == "$ld:ai:tokens:input")

    async def test_a_late_final_linked_to_the_run_is_its_own_whatever_its_stamp(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        self._late_final(session)
        self._next_answer(session)
        await session.stop("second")
        await _settle()
        assert self._inputs(client) == [7, 18]
        assert _names(client).count("$ld:ai:generation:success") == 2

    async def test_a_first_response_linked_to_the_next_prompt_ends_the_wait(
        self, tmp_path: Path
    ) -> None:
        """The next run's answer, even with the same text, is the next run's, and
        the earlier run ends at once without waiting out its bound."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        self._next_answer(session, "Done.")
        await asyncio.sleep(0.3)
        assert _names(client).count("$ld:ai:generation:success") == 1
        assert self._inputs(client) == [10]

    async def test_a_final_whose_first_block_is_thinking_keeps_the_wait_open(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        self._late_final(session, {"type": "thinking", "thinking": "hmm"})
        await asyncio.sleep(0.3)
        assert "$ld:ai:generation:success" not in _names(client)
        self._late_final(session, _text("Done."))
        await asyncio.sleep(0.2)
        assert _names(client).count("$ld:ai:generation:success") == 1
        assert self._inputs(client) == [18]

    async def test_a_later_prompt_never_moves_the_cut(self, tmp_path: Path) -> None:
        _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        ((earlier,),) = hooks._stopping.values()
        cut = earlier.end_offset
        session.write(_linked(_assistant("m3", _text("partial")), "a3", "p2"))
        await session.prompt("third", prompt_id="p3")
        assert earlier.end_offset == cut

    async def test_a_late_final_linked_through_entries_after_the_cut_is_the_runs(
        self, tmp_path: Path
    ) -> None:
        """The chain is followed through entries written after the cut that are
        not a prompt, back to one of the run's entries."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        session.write(_linked({"type": "system", "content": "note"}, "s1", "r1"))
        session.write(
            _linked(
                _assistant(
                    "m2", _text("Done."), usage={"input_tokens": 8, "output_tokens": 32}
                ),
                "a2",
                "s1",
            )
        )
        self._next_answer(session)
        await session.stop("second")
        await _settle()
        assert self._inputs(client) == [7, 18]

    async def test_a_chain_through_an_entry_written_before_the_cut_is_followed(
        self, tmp_path: Path
    ) -> None:
        """An entry written after ``Stop`` and before the next prompt sits in the
        late final's chain: it is followed back to the run's entries."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        session.write(_linked({"type": "system", "content": "note"}, "s1", "r1"))
        await session.prompt("next", prompt_id="p2")
        session.write(
            _linked(
                _assistant(
                    "m2", _text("Done."), usage={"input_tokens": 8, "output_tokens": 32}
                ),
                "a2",
                "s1",
            )
        )
        self._next_answer(session)
        await session.stop("second")
        await _settle()
        assert self._inputs(client) == [7, 18]

    async def test_an_unlinked_response_does_not_hide_a_linked_final_after_it(
        self, tmp_path: Path
    ) -> None:
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        session.write(
            _assistant(
                "mx", _text("aside"), usage={"input_tokens": 1, "output_tokens": 1}
            )
        )
        self._late_final(session)
        await asyncio.sleep(0.2)
        assert _names(client).count("$ld:ai:generation:success") == 1
        assert self._inputs(client) == [18]

    @pytest.mark.parametrize("marker", ["isMeta", "isCompactSummary"])
    async def test_a_final_linked_through_cli_context_is_the_runs(
        self, marker: str, tmp_path: Path
    ) -> None:
        """Context entries the CLI writes itself, and compaction summaries, are user
        entries but not prompts: a late final linked through one is the run's."""
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        session.write({**_linked(_user("context"), "c1", "r1"), marker: True})
        session.write(
            _linked(
                _assistant(
                    "m2", _text("Done."), usage={"input_tokens": 8, "output_tokens": 32}
                ),
                "a2",
                "c1",
            )
        )
        self._next_answer(session)
        await session.stop("second")
        await _settle()
        assert self._inputs(client) == [7, 18]

    async def test_a_later_runs_stop_failure_waits_for_the_earlier_runs_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The later run's StopFailure waits for the earlier run's bounded read to
        end, so the earlier run's late final is counted on it, not taken by the
        failed run."""
        monkeypatch.setattr(module, "_TRANSCRIPT_POLL_S", 0.3)
        client = _client(_variation())
        session = Session(await _resolve(), tmp_path)
        await self._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        self._late_final(session)
        await session._ours("StopFailure")(
            session._input("StopFailure", error="rate_limit"), None, {}
        )
        names = _names(client)
        assert names.count("$ld:ai:generation:success") == 1
        assert names.count("$ld:ai:generation:error") == 1
        assert self._inputs(client) == [18]


class TestLinkedTranscriptRaces:
    _helpers = TestLinkedTranscripts()

    def _hooks(self, options: Any) -> Any:
        return options.hooks["Stop"][-1].hooks[0].__self__

    async def test_a_repeated_prompt_keeps_the_runs_own_prompt_entry(
        self, tmp_path: Path
    ) -> None:
        """The next prompt has the same text as the run's own: the run's own
        prompt entry still counts as its own, so a late final linked to it is the
        run's."""
        client = _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        session.prompt_id = "p1"
        await session._ours("UserPromptSubmit")(
            session._input("UserPromptSubmit", prompt="again"), None, {}
        )
        session.write(_linked(_user("again"), "u1", None))
        session.write(
            _linked(
                _assistant("m1", _text("thinking it over"), usage={"input_tokens": 5}),
                "a1",
                "u1",
            )
        )
        await session.stop("Done.")
        session.prompt_id = "p2"
        await session._ours("UserPromptSubmit")(
            session._input("UserPromptSubmit", prompt="again"), None, {}
        )
        session.write(_linked(_user("again"), "u2", "u1"))
        session.write(
            _linked(
                _assistant(
                    "m2", _text("Done."), usage={"input_tokens": 8, "output_tokens": 1}
                ),
                "a2",
                "u1",
            )
        )
        self._helpers._next_answer(session)
        await session.stop("second")
        await _settle()
        # The earlier run: its first response (5) and its late final (8).
        assert self._helpers._inputs(client) == [7, 13]

    async def test_a_fallback_on_the_next_run_leaves_the_late_final_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_TRANSCRIPT_POLL_S", 0.5)
        client = _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        await self._helpers._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        self._helpers._late_final(session)
        self._helpers._next_answer(session)
        (later,) = self._hooks(options)._runs.values()
        later.run.unfinished()  # a release or timeout of the next run
        await _settle()
        assert sorted(
            v for n, _, v in _events(client) if n == "$ld:ai:tokens:input"
        ) == [
            7,
            18,
        ]

    async def test_a_later_run_waits_until_the_earlier_runs_turns_are_counted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        monkeypatch.setattr(module, "_TRANSCRIPT_POLL_S", 0.5)
        client = _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        await self._helpers._run_to_stop(session)
        await session.prompt("next", prompt_id="p2")
        self._helpers._late_final(session)
        self._helpers._next_answer(session)
        hooks = self._hooks(options)
        ((earlier,),) = hooks._stopping.values()
        record = module.InferenceSpans.record

        def slow(self: Any, *args: Any) -> Any:
            time.sleep(0.1)
            return record(self, *args)

        monkeypatch.setattr(module.InferenceSpans, "record", slow)
        fallback = threading.Thread(target=earlier.run.unfinished)
        fallback.start()
        await asyncio.sleep(0.05)  # the fallback is counting the earlier run's turns
        await session.stop("second")
        fallback.join()
        await _settle()
        inputs = [v for n, _, v in _events(client) if n == "$ld:ai:tokens:input"]
        assert inputs == [18, 7]


class TestNextPromptEntryAndPartialFinals:
    _helpers = TestLinkedTranscripts()

    async def test_the_next_prompt_written_first_is_not_the_runs_own_entry(
        self, tmp_path: Path
    ) -> None:
        """The run's prompt was written before its hook and its final never came:
        the next prompt is the first entry after the run's offset, and the answer
        linked to it is the next run's."""
        client = _client(_variation())
        options = await _resolve()
        session = Session(options, tmp_path)
        session.write(_linked(_user("q1"), "u1", None))
        session.prompt_id = "p1"
        await session._ours("UserPromptSubmit")(
            session._input("UserPromptSubmit", prompt="q1"), None, {}
        )
        await session.stop("Done.")
        session.write(_linked(_user("q2"), "u2", "u1"))
        session.prompt_id = "p2"
        await session._ours("UserPromptSubmit")(
            session._input("UserPromptSubmit", prompt="q2"), None, {}
        )
        session.write(
            _linked(
                _assistant(
                    "m3",
                    _text("Done."),
                    ts=TestLinkedTranscripts._LATER,
                    usage={"input_tokens": 7, "output_tokens": 1},
                ),
                "a3",
                "u2",
            )
        )
        await session.stop("Done.")
        await _settle()
        assert _names(client).count("$ld:ai:generation:success") == 2
        runs = list(dict.fromkeys(d["runId"] for _, d, _ in _events(client)))
        tokens = [
            (d["runId"], v) for n, d, v in _events(client) if n == "$ld:ai:tokens:input"
        ]
        # The answer is counted on the next run, not the earlier one.
        assert tokens == [(runs[1], 7)]


class TestPromptEntryWrittenAfterHook:
    """Claude Code writes a run's own prompt entry after the ``UserPromptSubmit``
    hook ran (a fresh session's transcript may not exist yet), so the entry is
    looked for from the hook's offset on, never before it."""

    async def _hooks(self, tmp_path: Path) -> tuple[Any, Session]:
        _client(_variation())
        options = await _resolve()
        return options.hooks["Stop"][-1].hooks[0].__self__, Session(options, tmp_path)

    async def _submit(self, session: Session, text: str, pid: str) -> None:
        session.prompt_id = pid
        await session._ours("UserPromptSubmit")(
            session._input("UserPromptSubmit", prompt=text), None, {}
        )

    async def test_a_fresh_sessions_prompt_entry_is_found_after_the_hook(
        self, tmp_path: Path
    ) -> None:
        hooks, session = await self._hooks(tmp_path)
        session.path.unlink()  # a fresh session: no transcript yet
        await self._submit(session, "one", "p1")
        session.write(_linked(_user("one"), "u1", None))
        state = hooks._runs[(session.session, "p1")]
        module._without_other_runs(state, module._read_entries(state.transcript, 0))
        assert state.prompt_uuid == "u1"

    async def test_a_resumed_session_does_not_take_an_earlier_identical_prompt(
        self, tmp_path: Path
    ) -> None:
        hooks, session = await self._hooks(tmp_path)
        session.write(_linked(_user("same"), "old", None))
        await self._submit(session, "same", "p2")
        session.write(_linked(_user("same"), "u2", "old"))
        state = hooks._runs[(session.session, "p2")]
        module._without_other_runs(state, module._read_entries(state.transcript, 0))
        assert state.prompt_uuid == "u2"


class TestFailedRunLateTurns:
    """A run that fails while an earlier run still waits for its final response
    keeps its own late turns, whichever hook reaches them first. Claude Code does
    not wait for ``StopFailure``, so the session's next prompt and its ``Stop`` can
    run while that hook waits."""

    _helpers = TestLinkedTranscripts()

    async def _run(self, tmp_path: Path, order: str) -> dict[str, list[Any]]:
        """Run 1 stops with its final unwritten, run 2 fails, run 3 stops at once.
        Run 2's late response (40 in) and run 3's (300 in) are both in the
        transcript. Returns the input tokens counted per run, by label."""
        client = _client(_variation())
        options = await _resolve()
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        session = Session(options, tmp_path)
        await self._helpers._run_to_stop(session)
        ((first,),) = hooks._stopping.values()
        run1 = first.run.run_id

        async def prompt(text: str, pid: str, uuid: str, parent: str) -> str:
            session.prompt_id = pid
            await session._ours("UserPromptSubmit")(
                session._input("UserPromptSubmit", prompt=text), None, {}
            )
            session.write(_linked(_user(text), uuid, parent))
            return hooks._runs[(session.session, pid)].run.run_id

        def fail() -> Any:  # run 2's own hook, whatever prompt came since
            return session._ours("StopFailure")(
                session._input("StopFailure", error="rate_limit") | {"prompt_id": "p2"},
                None,
                {},
            )

        def late() -> None:  # run 2's response, linked to run 2's prompt
            session.write(
                _linked(
                    _assistant("m_r2", _text("late"), usage={"input_tokens": 40}),
                    "a_r2",
                    "u2",
                )
            )

        run2 = await prompt("two", "p2", "u2", "r1")
        tasks: list[asyncio.Task[Any]] = []
        if order == "sequential":
            late()
            hooks._succeed(first, first.latest, "Done.")  # nothing to wait for
            await fail()
        elif order == "hook_first":
            tasks.append(asyncio.create_task(fail()))
            await asyncio.sleep(0)  # the hook is running, waiting for run 1
        run3 = await prompt("three", "p3", "u3", "u2")
        if order != "sequential":
            late()
        session.write(
            _linked(
                _assistant("m_r3", _text("third"), usage={"input_tokens": 300}),
                "a_r3",
                "u3",
            )
        )
        tasks.append(asyncio.create_task(session.stop("third")))
        await asyncio.sleep(0)  # run 3's Stop is in the loop too
        if order == "stop_first":
            tasks.append(asyncio.create_task(fail()))
            await asyncio.sleep(0)
        if order != "sequential":
            hooks._succeed(first, first.latest, "Done.")  # run 1 ends: both go on
        await asyncio.gather(*tasks)
        await _settle()
        counted: dict[str, list[Any]] = {"run1": [], "run2": [], "run3": []}
        labels = {run1: "run1", run2: "run2", run3: "run3"}
        for name, data, value in _events(client):
            if name == "$ld:ai:tokens:input" and data.get("runId") in labels:
                counted[labels[data["runId"]]].append(value)
        return counted

    async def test_sequential_control(self, tmp_path: Path) -> None:
        counted = await self._run(tmp_path, "sequential")
        assert counted == {"run1": [10], "run2": [40], "run3": [300]}

    async def test_a_failed_runs_hook_that_started_first_does_not_count_the_next_runs_turns(
        self, tmp_path: Path
    ) -> None:
        """Overlap A: the failed run's read ran to the end of the transcript and took
        the next run's response, so run 3 counted nothing."""
        counted = await self._run(tmp_path, "hook_first")
        assert counted == {"run1": [10], "run2": [40], "run3": [300]}

    async def test_the_next_runs_stop_does_not_take_a_failed_runs_late_turn(
        self, tmp_path: Path
    ) -> None:
        """Overlap B: run 3's Stop swept first. Run 3's prompt superseded run 2, which
        waits for its own hook and so still counts its late response."""
        counted = await self._run(tmp_path, "stop_first")
        assert counted == {"run1": [10], "run2": [40], "run3": [300]}

    async def test_a_fallback_on_the_next_run_leaves_a_superseded_runs_late_turn(
        self, tmp_path: Path
    ) -> None:
        """The next prompt ended run 2 before its late response was written; run 3's
        release then reads the transcript to its end, which holds that response."""
        client = _client(_variation())
        options = await _resolve()
        hooks = options.hooks["Stop"][-1].hooks[0].__self__
        session = Session(options, tmp_path)
        for text, pid, uuid, parent in (
            ("two", "p2", "u2", None),
            ("three", "p3", "u3", "u2"),
        ):
            session.prompt_id = pid
            await session._ours("UserPromptSubmit")(
                session._input("UserPromptSubmit", prompt=text), None, {}
            )
            session.write(_linked(_user(text), uuid, parent))
        session.write(
            _linked(
                _assistant("m_r2", _text("late"), usage={"input_tokens": 40}),
                "a_r2",
                "u2",
            ),
            _linked(
                _assistant("m_r3", _text("third"), usage={"input_tokens": 300}),
                "a_r3",
                "u3",
            ),
        )
        (later,) = hooks._runs.values()
        later.run.unfinished()
        await _settle()
        assert self._helpers._inputs(client) == [300]

    async def test_max_turns_of_a_run_that_the_next_prompt_superseded_counts_nothing_of_the_next_run(
        self, tmp_path: Path
    ) -> None:
        """The max-turns check waits for an earlier run's final; the next prompt
        supersedes the run meanwhile, and the check gives up without counting."""
        client = _client(_variation())
        options = await _resolve(_code_options(max_turns=1))
        session = Session(options, tmp_path)
        await self._helpers._run_to_stop(session)  # run 1 waits for its final
        session.prompt_id = "p2"
        await session._ours("UserPromptSubmit")(
            session._input("UserPromptSubmit", prompt="two"), None, {}
        )
        session.write(_linked(_user("two"), "u2", "r1"))
        session.write(
            _linked(
                _assistant(
                    "m_r2", _tool_use("t2", "Read", {}), usage={"input_tokens": 40}
                ),
                "a_r2",
                "u2",
            )
        )
        await session.tool("Read", "t2", {}, "ok")  # the check starts, waits for run 1
        await asyncio.sleep(0)
        session.prompt_id = "p3"
        await session._ours("UserPromptSubmit")(
            session._input("UserPromptSubmit", prompt="three"), None, {}
        )
        session.write(_linked(_user("three"), "u3", "a_r2"))
        session.write(
            _linked(
                _assistant("m_r3", _text("third"), usage={"input_tokens": 300}),
                "a_r3",
                "u3",
            )
        )
        await session.stop("third")
        await _settle()
        assert self._helpers._inputs(client) == [10, 40, 300]

    async def test_max_turns_does_not_count_a_superseded_runs_late_response(
        self, tmp_path: Path, exporter: InMemorySpanExporter
    ) -> None:
        """Run 2's late response (40 in) is written after run 3's prompt, so it lies
        inside run 3's read range. With ``max_turns=2`` it must not count as a turn
        of run 3: run 3 has made one response of its own."""
        _client(_variation())
        options = await _resolve(_code_options(max_turns=2))
        session = Session(options, tmp_path)
        for text, pid, uuid, parent in (
            ("two", "p2", "u2", None),
            ("three", "p3", "u3", "u2"),
        ):
            session.prompt_id = pid
            await session._ours("UserPromptSubmit")(
                session._input("UserPromptSubmit", prompt=text), None, {}
            )
            session.write(_linked(_user(text), uuid, parent))
        session.write(
            _linked(
                _assistant("m_r2", _text("late"), usage={"input_tokens": 40}),
                "a_r2",
                "u2",
            ),
            _linked(
                _assistant(
                    "m_r3", _tool_use("t3", "Read", {}), usage={"input_tokens": 300}
                ),
                "a_r3",
                "u3",
            ),
        )
        await session.tool("Read", "t3", {}, "ok")  # run 3's one turn settles
        await _settle()
        errors = [s.attributes.get("error.type") for s in exporter.get_finished_spans()]
        assert "error_max_turns" not in errors
