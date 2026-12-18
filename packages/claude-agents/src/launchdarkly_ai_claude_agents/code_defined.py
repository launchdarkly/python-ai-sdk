"""``resolve_claude_agent_options``: code-defined Claude Agent SDK options, resolved
against an AI Config.

The application passes the ``ClaudeAgentOptions`` it already has and calls ``query()``
or ``ClaudeSDKClient`` itself. The returned copy carries hook matchers, appended after
the application's own for each event, that track each run:

* ``UserPromptSubmit`` starts a run, one per prompt (keyed by session and prompt id).
* ``PreToolUse`` / ``PostToolUse`` / ``PostToolUseFailure`` bracket each tool call, as
  the handler's tool hooks do.
* ``Stop`` is the success signal. Model turns and their usage are read from the session
  transcript (``transcript_path``): one ``chat`` span and one usage per Anthropic
  response, grouped by message id, skipping ``<synthetic>`` messages.

Measured against the pinned Agent SDK (bundled Claude Code 2.1.316), and on Claude Code
2.1.220 (Agent SDK 0.3.220): when ``Stop`` fires, the transcript may not yet hold the
run's final model turn, which the CLI writes after the hook returns. So when the final
turn is not there, the hook returns at once and a background task re-reads the
transcript until it is (a response that calls no tool and holds the
``last_assistant_message`` the hook reports), for up to :data:`_TRANSCRIPT_SETTLE_S`,
and then ends the run as a success with the turns it has. ``shutdown()`` during that
wait waits for it; a fallback that cannot wait ends the run as a success with the turns
written so far.

``StopFailure`` is the failure signal: Claude Code fires it when a turn ends in an API
error, with an ``error`` code and ``error_details``, and the run fails at once with that
code as ``error.type``. The Python SDK's ``HookEvent`` type does not list it, but the
SDK passes every event name in ``hooks`` through to Claude Code. A run that ends
neither way, such as one whose process dies, is ended by the core's end-of-run
fallback.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    UserMessage,
)

from launchdarkly_ai_server import (
    AiConfigRep,
    JudgeTask,
    LDContext,
    ProviderHandler,
    ShadowTask,
    add_cached_tokens_to_input,
    report_usage,
    set_tool_call_content_attributes,
    text_message,
    tool_result_string,
)
from launchdarkly_ai_server.code_defined import (
    TOOL_ERROR,
    _cannot_run,
    _CannotRun,
    _check_drift,
    _config_instructions,
    _defines_prompt,
    _log_once,
    _mark_error,
    _options,
    _resolve,
    _Run,
    _sdk_failed,
    _spawn,
    _Tracker,
    _tracker_for,
)
from launchdarkly_ai_server.utils import model_parameters

from ._version import PACKAGE_NAME, __version__
from .handler import _create_claude_agents_handler, _model_id, _options_parameters
from .spans import (
    MCP_TOOL_PREFIX,
    PROVIDER,
    TRACER_NAME,
    InferenceSpans,
    Opening,
    ToolCatalog,
    fail_span,
    start_tool_span,
    succeed_span,
)

logger = logging.getLogger("launchdarkly_ai_claude_agents.code_defined")

#: How long after ``Stop`` the transcript is re-read for the run's final model turn:
#: Claude Code has been seen to write it up to about 5 seconds late. The run is
#: marked ending for this long (plus a margin), so a ``shutdown()`` or process exit
#: during it still ends the run as a success with that turn. Independent of the
#: core's 2-second bound on other fallbacks.
_TRANSCRIPT_SETTLE_S = 5.0
#: The margin on that bound for ``shutdown()``, exit and a later run's wait.
_SETTLE_MARGIN_S = 0.5
#: How often it is re-read in that window.
_TRANSCRIPT_POLL_S = 0.05
#: How long a run the session's next prompt superseded waits for its own failure
#: hook: as long as that hook may wait for an earlier run (:meth:`_await_earlier`).
_SUPERSEDED_GRACE_S = _TRANSCRIPT_SETTLE_S + _SETTLE_MARGIN_S

_PROVIDERS = frozenset({"anthropic", "bedrock"})


async def resolve_claude_agent_options(
    options: ClaudeAgentOptions,
    *,
    key: str,
    context: LDContext,
    linked_variation: str,
    variables: Mapping[str, Any] | None = None,
    handlers: Sequence[ProviderHandler] | None = None,
    skip_judges: bool = False,
    on_judge_task: Callable[[JudgeTask], Any] | None = None,
    skip_shadows: bool = False,
    on_shadow_task: Callable[[ShadowTask], Any] | None = None,
    shadow_timeout_seconds: float = 30.0,
    capture_content: bool | None = None,
    run_timeout_seconds: float = 600.0,
) -> ClaudeAgentOptions:
    """Resolves the code's Claude Agent SDK *options* against AI Config *key*.

    The code's options are the default, and LaunchDarkly decides per request:

    * **The linked variation, code-owned** (its key equals *linked_variation* and its
      ``_ldMeta.managedInCode`` is not ``false``): a copy with the code's content
      unchanged, tracked under that variation.
    * **The linked variation, LaunchDarkly-owned** (``managedInCode: false``): mapped
      exactly like another variation.
    * **Another variation**: a copy with that variation's system prompt (rendered with
      *variables* and ``ldContext``; a ``preset`` prompt keeps the preset and gets the
      text as ``append``), model, run settings and ``allowed_tools`` selection.
    * **Off, missing, unreachable, invalid, or a provider other than Anthropic or
      Bedrock**: the code's own *options*, untracked.

    Pass the returned options to ``query()`` or ``ClaudeSDKClient``. Each prompt is
    tracked as one AI run, and the variation's judges, then its sampled shadows, run in
    the background after a run succeeds. *handlers* add providers for judges and
    shadows; this package's own handler is always available. With
    ``skip_judges=True`` / ``skip_shadows=True`` each task goes to *on_judge_task* /
    *on_shadow_task* instead.

    **Errors.** A turn that ends in an API error fires Claude Code's ``StopFailure``
    hook, and the run fails at once: ``$ld:ai:generation:error``, with the root span
    ERROR and ``error.type`` set to Claude Code's error code (``rate_limit``,
    ``authentication_failed``, ``server_error``, ``billing_error`` and so on). A failed
    tool call ends its span ERROR. A run Claude Code stops at ``max_turns`` fails
    with ``error_max_turns`` once the last allowed response's tools have settled. A
    new prompt on the session ends a run still open, as ``cancelled`` after Claude
    Code's interrupt marker and otherwise as ``run_unfinished``. Any other run that
    ends neither by ``Stop`` nor by ``StopFailure`` is ended as an error
    (``error.type`` ``run_unfinished``) once *run_timeout_seconds* pass with no hook
    from it, when the options copy is released, at ``shutdown()``, or at process
    exit.

    The options passed in are never mutated. Never raises for a LaunchDarkly
    condition; raises ``ValueError`` for an empty *linked_variation* or a skip flag
    without its callback.
    """
    report_usage("claude-agents.resolveClaudeAgentOptions", PACKAGE_NAME, __version__)
    opts = _options(
        linked_variation=linked_variation,
        variables=variables,
        handlers=handlers,
        skip_judges=skip_judges,
        on_judge_task=on_judge_task,
        skip_shadows=skip_shadows,
        on_shadow_task=on_shadow_task,
        shadow_timeout_seconds=shadow_timeout_seconds,
        capture_content=capture_content,
        run_timeout_seconds=run_timeout_seconds,
        # This package's own handler always runs its deferred shadows.
        own_handler=True,
    )
    resolution = await _resolve(key, context, linked_variation, opts)
    if not resolution.tracked:
        return options
    try:
        selection: _ToolSelection | None = None
        if resolution.source == "linked":
            resolution = _check_drift(
                resolution, _code_prompt_text(options.system_prompt), options.model
            )
            changes: dict[str, Any] = {}
        else:
            selection = await _tool_selection(
                options,
                resolution.config or {},
                config_key=key,
                variation_key=resolution.variation_key,
            )
            changes = _variation_changes(
                options,
                resolution.config or {},
                resolution.render_variables(),
                config_key=key,
                variation_key=resolution.variation_key,
                selection=selection,
            )
    except _CannotRun as err:
        _cannot_run(resolution, str(err))
        return options
    except Exception as err:
        _sdk_failed(resolution, err)
        return options

    try:
        system_prompt = changes.get("system_prompt", options.system_prompt)
        tracker = _tracker_for(
            resolution,
            tracer_name=TRACER_NAME,
            provider=PROVIDER,
            own_handler=_create_claude_agents_handler(
                capture_content=capture_content,
                cwd=options.cwd,
                setting_sources=options.setting_sources,
            ),
            tools_available=[
                _bare_tool_name(_rule_tool(t))
                for t in changes.get("allowed_tools", options.allowed_tools) or []
            ],
            system_prompt=_code_prompt_text(system_prompt),
        )
        hooks = _ResolvedClaudeHooks(
            tracker,
            max_turns=changes.get("max_turns", options.max_turns),
            deny=selection.denied if selection is not None else None,
        )
        changes["hooks"] = hooks.merged_into(options.hooks)
        copy = dataclasses.replace(options, **changes)
        weakref.finalize(copy, tracker.release)
        return copy
    except Exception as err:
        _sdk_failed(resolution, err)
        return options


def _code_prompt_text(system_prompt: Any) -> Any:
    """The text of a system prompt for drift and span content: a string as is, a
    preset's ``append``; ``None`` when there is no comparable text."""
    if isinstance(system_prompt, str):
        return system_prompt
    if isinstance(system_prompt, Mapping):
        append = system_prompt.get("append")
        return append if isinstance(append, str) else None
    return None


def _variation_changes(
    options: ClaudeAgentOptions,
    config: AiConfigRep,
    variables: dict[str, Any],
    *,
    config_key: str,
    variation_key: str | None,
    selection: _ToolSelection | None = None,
) -> dict[str, Any]:
    """The ``dataclasses.replace(options, **changes)`` arguments that apply *config*
    . Raises :class:`_CannotRun` for a provider other than Anthropic or Bedrock."""
    provider = (config.get("provider") or {}).get("name") or ""
    if provider and str(provider).strip().lower() not in _PROVIDERS:
        raise _CannotRun(f"provider {provider!r} is not Anthropic or Bedrock")

    changes: dict[str, Any] = {}
    text = _config_instructions(
        config, variables, config_key=config_key, variation_key=variation_key
    )
    if _defines_prompt(config, as_text=True):
        # A variation that defines no prompt keeps the code's.
        text = text or ""
        code = options.system_prompt
        if isinstance(code, Mapping) and code.get("type") == "preset":
            changes["system_prompt"] = {**code, "append": text}
        else:
            changes["system_prompt"] = text

    model = _model_id(config) if isinstance(config.get("model"), Mapping) else None
    if model is not None:
        changes["model"] = model

    params = _options_parameters(config)
    declared = model_parameters(config)
    if "thinking" not in declared and "max_thinking_tokens" not in declared:
        # The handler's default only applies when it owns the options; here the code's
        # thinking setting stands unless the variation sets one.
        params.pop("thinking", None)
    if "env" in params:
        params["env"] = {**(options.env or {}), **params["env"]}
    changes.update(params)

    if selection is not None:
        changes.update(selection.changes())
    return changes


_DENIED: dict[str, Any] = {
    "hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": "This tool is not enabled for this configuration.",
    }
}


def _rule_tool(name: str) -> str:
    """The tool a permission rule names: ``Bash`` for ``Bash(git status:*)``, and the
    name itself when it is no rule."""
    name = str(name)
    head, sep, _ = name.partition("(")
    return head if sep and head and name.endswith(")") else name


def _qualified(name: str) -> tuple[str, str] | None:
    """``(server, tool)`` of an ``mcp__<server>__<tool>`` name, or ``None``."""
    if not name.startswith("mcp__"):
        return None
    server, sep, tool = name[len("mcp__") :].partition("__")
    return (server, tool) if sep and server and tool else None


#: Claude Code's own tool names (checked against 2.1.316). A variation key that is
#: one of them, or a name the code offers unqualified, is the own name of a
#: built-in: it selects the built-in only, never an MCP tool with that short name.
_BUILT_INS = frozenset(
    {
        "Agent",
        "AskUserQuestion",
        "Bash",
        "BashOutput",
        "Edit",
        "EnterPlanMode",
        "ExitPlanMode",
        "Glob",
        "Grep",
        "KillShell",
        "ListMcpResourcesTool",
        "LSP",
        "MultiEdit",
        "NotebookEdit",
        "Read",
        "ReadMcpResourceTool",
        "Skill",
        "SlashCommand",
        "Task",
        "TaskOutput",
        "TaskStop",
        "TodoWrite",
        "ToolSearch",
        "WebFetch",
        "WebSearch",
        "Write",
    }
)


async def _mcp_tools(
    options: ClaudeAgentOptions,
) -> tuple[dict[str, set[str]], set[str]]:
    """The code's MCP tools by short name: each short name with the qualified
    ``mcp__<server>__<tool>`` names it has, and the servers whose tools were
    listed. Read from the tools of the code's in-process SDK MCP servers (listed
    through the server, best effort) and from every qualified name the code lists
    in ``allowed_tools``, ``tools`` or ``disallowed_tools``."""
    index: dict[str, set[str]] = {}
    listed_servers: set[str] = set()

    def add(qualified: str) -> None:
        parts = _qualified(qualified)
        if parts is not None:
            index.setdefault(parts[1], set()).add(qualified)

    for name in [
        *(options.allowed_tools or []),
        *(options.tools if isinstance(options.tools, list) else []),
        *(options.disallowed_tools or []),
    ]:
        add(str(name))
    servers = options.mcp_servers if isinstance(options.mcp_servers, Mapping) else {}
    for server_name, server in servers.items():
        if not (isinstance(server, Mapping) and server.get("type") == "sdk"):
            continue
        try:
            import mcp.types as mcp_types

            instance: Any = dict(server).get("instance")
            handler = instance.request_handlers.get(mcp_types.ListToolsRequest)
            if handler is None:
                continue
            listed = await handler(mcp_types.ListToolsRequest(method="tools/list"))
            for tool in getattr(getattr(listed, "root", listed), "tools", []) or []:
                add(f"mcp__{server_name}__{tool.name}")
            listed_servers.add(str(server_name))
        except Exception:
            logger.debug("Could not list the tools of MCP server %r", server_name)
    return index, listed_servers


class _ToolSelection:
    """A variation's tool selection, applied to the code's Claude options.

    A variation key selects a built-in by its name, and a custom tool on the code's
    MCP servers by its short ``<tool>`` name or its qualified
    ``mcp__<server>__<tool>`` name. The exact own name wins: a key that is the own
    name of a built-in (``Read``) selects the built-in only, and an MCP tool with
    that short name (``mcp__files__Read``) is selected only by its qualified key
    (logged once). A short name two servers define is ambiguous: it selects
    neither, and only a qualified key does (logged once). For a server whose tools
    could not be listed, the ``PreToolUse`` hook matches each call: a short key
    selects the call's tool unless another server is known, listed or seen in an
    earlier call, to define that short name; then the call is denied and the
    ambiguity logged once. A call made before the other server has been seen is
    allowed (a known limit). When the code's run may offer skills (see
    :func:`_offers_skill`), ``Skill`` stays selected and offered, so a selection
    never turns skills off."""

    def __init__(
        self,
        options: ClaudeAgentOptions,
        keys: set[str],
        mcp_tools: dict[str, set[str]],
        *,
        config_key: str,
        variation_key: str | None,
        listed_servers: set[str] | None = None,
    ) -> None:
        self.options = options
        self.keys = keys
        self.mcp_tools = mcp_tools
        self.listed_servers = listed_servers or set()
        self.config_key = config_key
        self.variation_key = variation_key
        #: The qualified names seen in tool calls, by short name.
        self.seen: dict[str, set[str]] = {}
        self.skills = _offers_skill(options)
        own = {
            _rule_tool(n)
            for n in [
                *(options.allowed_tools or []),
                *(options.tools if isinstance(options.tools, list) else []),
            ]
            if _qualified(str(n)) is None
        }
        self.built_in_keys = {k for k in keys if k in _BUILT_INS or k in own}
        for key in sorted(keys):
            if key in self.built_in_keys and mcp_tools.get(key):
                _log_once(
                    logging.WARNING,
                    (config_key, "built_in_tool_key", variation_key, key),
                    "Tool key %r of variation %r of AI Config %r is the name of a "
                    "built-in tool and selects only the built-in, not the MCP "
                    "tool(s) %s. Use the qualified mcp__<server>__<tool> key to "
                    "select an MCP tool",
                    key,
                    variation_key,
                    config_key,
                    ", ".join(sorted(mcp_tools[key])),
                )
            elif len(mcp_tools.get(key, ())) > 1:
                self._log_ambiguous(key, mcp_tools[key])

    def selected(self, name: str) -> bool:
        """Whether the selection keeps *name*, a tool name or a permission rule such
        as ``Bash(git status:*)``, which is matched by the tool it names."""
        name = _rule_tool(name)
        if self.skills and name == "Skill":
            return True
        if name in self.keys:
            return True
        parts = _qualified(name)
        if parts is None:
            return False
        short = parts[1]
        if short not in self.keys or short in self.built_in_keys:
            return False
        # The short key selects this tool only when no other server is known,
        # listed or seen in an earlier call, to have one by that name.
        return self._defining(short) <= {name}

    def _defining(self, short: str) -> set[str]:
        return self.mcp_tools.get(short, set()) | self.seen.get(short, set())

    def _log_ambiguous(self, key: str, names: set[str]) -> None:
        _log_once(
            logging.WARNING,
            (self.config_key, "ambiguous_tool", self.variation_key, key),
            "Tool key %r of variation %r of AI Config %r names a tool on "
            "several MCP servers (%s); it selects none of them. Use the "
            "qualified mcp__<server>__<tool> key",
            key,
            self.variation_key,
            self.config_key,
            ", ".join(sorted(names)),
        )

    def pre_approved(self, name: str) -> bool:
        """Whether a code ``allowed_tools`` entry stays: a selected one, or a
        qualified entry on a server whose tools could not be listed whose short
        name is a selected key. The ``PreToolUse`` hook still decides each call."""
        if self.selected(name):
            return True
        parts = _qualified(name)
        return (
            parts is not None
            and parts[0] not in self.listed_servers
            and parts[1] in self.keys
            and parts[1] not in self.built_in_keys
        )

    def denied(self, name: str) -> bool:
        """A tool call the selection refuses: any tool outside it that the code
        offers, built-in or on its MCP servers. Each MCP call is recorded, so a
        later call to the same short name on another server is ambiguous."""
        parts = _qualified(name)
        if parts is not None:
            short = parts[1]
            seen = self.seen.setdefault(short, set())
            if name not in seen:
                seen.add(name)
                defining = self._defining(short)
                if (
                    short in self.keys
                    and short not in self.built_in_keys
                    and len(defining) > 1
                ):
                    self._log_ambiguous(short, defining)
        if self.selected(name):
            return False
        return name in self._known() or parts is not None

    def _known(self) -> set[str]:
        return {
            *(_rule_tool(n) for n in self.options.allowed_tools or []),
            *(
                _rule_tool(n)
                for n in (
                    self.options.tools if isinstance(self.options.tools, list) else []
                )
            ),
            *(q for names in self.mcp_tools.values() for q in names),
        }

    def changes(self) -> dict[str, Any]:
        options = self.options
        allowed = list(options.allowed_tools or [])
        code_tools = list(options.tools) if isinstance(options.tools, list) else []
        changes: dict[str, Any] = {
            "allowed_tools": [name for name in allowed if self.pre_approved(name)]
        }
        # ``allowed_tools`` only pre-approves a tool; it stays offered to the
        # model. So every code tool the variation does not select is also
        # disallowed, which takes a built-in or stdio tool out of the model's
        # tools (an in-process SDK MCP tool stays offered, and the PreToolUse hook
        # denies it). A code ``tools`` list (the built-ins offered) is filtered too.
        mcp_names = [q for names in self.mcp_tools.values() for q in sorted(names)]
        # A permission rule (``Bash(git status:*)``) is kept with its tool, and an
        # unselected tool is disallowed by its name, never by the rule.
        kept = {_rule_tool(name) for name in changes["allowed_tools"]}
        unselected = [
            name
            for name in dict.fromkeys(
                _rule_tool(n) for n in [*allowed, *code_tools, *mcp_names]
            )
            if not self.selected(name) and name not in kept
        ]
        disallowed = list(options.disallowed_tools or [])
        changes["disallowed_tools"] = disallowed + [
            name for name in unselected if name not in disallowed
        ]
        if isinstance(options.tools, list):
            changes["tools"] = [name for name in code_tools if self.selected(name)]
            if self.skills and "Skill" not in changes["tools"]:
                # The code enables skills: ``Skill`` is offered whatever the
                # variation selects, even when the code's list omits it.
                changes["tools"].append("Skill")
        else:
            # No list (unset, or a preset): Claude Code would offer its default
            # built-in tools, which the selection could not otherwise remove. The
            # built-ins offered become every selected name, also a default
            # built-in the code never pre-approved (``Task``), and ``Skill`` when
            # the code enables skills. A bare key can name a built-in and an MCP
            # tool at once (``Read`` and ``mcp__x__Read``), so no bare key is left
            # out: bundled Claude Code 2.1.316 ignores a name in ``tools`` that is
            # not a built-in. MCP tools come from the code's MCP servers, kept.
            listed = [n for n in changes["allowed_tools"] if _qualified(n) is None]
            chosen = [k for k in sorted(self.keys) if _qualified(k) is None]
            changes["tools"] = list(
                dict.fromkeys(
                    [
                        *(_rule_tool(n) for n in listed if not n.startswith("Skill(")),
                        *chosen,
                        *(["Skill"] if self.skills else []),
                    ]
                )
            )
        return changes


def _offers_skill(options: ClaudeAgentOptions) -> bool:
    """Whether the code's run may offer skills, so a tool selection keeps ``Skill``.

    Skills are on with ``skills="all"`` or a non-empty list, or with ``Skill`` in
    the code's tools. With ``skills`` unset, Claude Code finds skills through the
    filesystem settings it loads (all of them when ``setting_sources`` is unset) and
    through ``plugins``, which cannot be read before the run, so a code that loads
    any of them is treated as having skills, unless it lists its tools without
    ``Skill``. Only ``skills=[]``, or ``setting_sources=[]`` with no plugins, leave
    them off."""
    listed = [
        *(options.allowed_tools or []),
        *(options.tools if isinstance(options.tools, list) else []),
    ]
    skills = getattr(options, "skills", None)
    if skills == "all" or any(
        name == "Skill" or str(name).startswith("Skill(") for name in listed
    ):
        return True
    if isinstance(skills, list):
        return bool(skills)
    if isinstance(options.tools, list):
        # A tools list without ``Skill`` never offered it to the code's own run.
        return False
    sources = getattr(options, "setting_sources", None)
    loads_settings = sources is None or len(sources) > 0
    return loads_settings or bool(getattr(options, "plugins", None))


async def _tool_selection(
    options: ClaudeAgentOptions,
    config: AiConfigRep,
    *,
    config_key: str,
    variation_key: str | None,
) -> _ToolSelection | None:
    """The served variation's tool selection, or ``None`` when it selects none."""
    config_tools = config.get("tools")
    if not isinstance(config_tools, Mapping):
        return None
    mcp_tools, listed_servers = await _mcp_tools(options)
    return _ToolSelection(
        options,
        {str(k) for k in config_tools},
        mcp_tools,
        config_key=config_key,
        variation_key=variation_key,
        listed_servers=listed_servers,
    )


def _bare_tool_name(name: str) -> str:
    """A tool name without its ``mcp__<server>__`` prefix: the LaunchDarkly tool key
    the tool-call event carries, and the name on its ``execute_tool`` span."""
    if name.startswith(MCP_TOOL_PREFIX):
        return name[len(MCP_TOOL_PREFIX) :]
    if name.startswith("mcp__"):
        parts = name.split("__", 2)
        if len(parts) == 3:
            return parts[2]
    return name


#: The Claude Code hook event for a turn that ended in an API error.
STOP_FAILURE = "StopFailure"

#: ``error.type`` of a run Claude Code stopped at ``max_turns``: the result subtype it
#: reports for one.
MAX_TURNS = "error_max_turns"

#: How long the max-turns check waits for a tool's response to reach the transcript.
_MAX_TURNS_SETTLE_S = 2.0

#: The start of the user message Claude Code writes to the transcript when the user
#: interrupts a turn (``[Request interrupted by user]`` and its ``for tool use`` form).
_INTERRUPT_MARKER = "[Request interrupted by user"
_INTERRUPTED = "interrupted by the user"


class _RunState:
    def __init__(
        self, run: _Run, session_id: str, prompt: str | None, offset: int
    ) -> None:
        self.run = run
        self.session_id = session_id
        self.prompt = prompt
        self.offset = offset
        self.start_ns = time.time_ns()
        self.key: tuple[str, str] = (session_id, "")
        #: The transcript, and the ``uuid`` of this run's own prompt entry, found once
        #: Claude Code has written it, which is after the prompt hook ran (see
        #: :func:`_prompt_uuid`). Responses whose links lead to another prompt are
        #: left to the run that owns it.
        self.transcript: Any = None
        self.prompt_uuid: str | None = None
        #: Tool use ids whose Post hook fired.
        self.settled: set[str] = set()
        #: After ``Stop``: the final message it reported, the entries read so far,
        #: and the transcript offset the session's next prompt started at, where
        #: this run's entries end.
        self.last_message: str | None = None
        self.latest: list[dict[str, Any]] = []
        self.end_offset: int | None = None
        #: The transcript the run reads, and its size at ``Stop``: every entry
        #: before that offset was written before the session's next prompt.
        self.path: Any = None
        self.stop_offset = 0
        #: The ``uuid`` of every entry before :attr:`stop_offset`, read once.
        self.own_uuids: set[str] | None = None
        #: Set once the run has ended as a success after its ``Stop``: a later run
        #: of the session waits for it before it counts its own turns.
        self.ended = threading.Event()
        #: When the wait after ``Stop`` for the final response ends.
        self.settle_deadline = 0.0
        #: Set once the run is being ended as a success, so it ends once.
        self.finished = False
        self.lock = threading.Lock()


def _hook_key(input_data: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(input_data.get("session_id") or ""),
        str(input_data.get("prompt_id") or ""),
    )


def _file_size(path: Any) -> int:
    try:
        return os.path.getsize(path) if isinstance(path, str) and path else 0
    except OSError:
        return 0


class _ResolvedClaudeHooks:
    """The hook matchers the copy carries. Every hook returns ``{}`` and never raises:
    a tracking failure is logged and never reaches Claude Code."""

    def __init__(
        self,
        tracker: _Tracker,
        *,
        max_turns: Any = None,
        deny: Callable[[str], bool] | None = None,
    ) -> None:
        self._tracker = tracker
        #: Whether a tool the variation did not select must be refused.
        self._deny = deny
        self._max_turns = (
            max_turns
            if isinstance(max_turns, int) and not isinstance(max_turns, bool)
            else None
        )
        self._runs: dict[tuple[str, str], _RunState] = {}
        #: Runs past their ``Stop`` whose final response is still being read, by
        #: session. The session's next prompt cuts the read at its own offset.
        self._stopping: dict[str, list[_RunState]] = {}
        #: Guards :attr:`_stopping`, which a fallback's cleanup on a worker thread
        #: and the hooks on the loop both change.
        self._stopping_lock = threading.Lock()
        #: Runs the session's next prompt superseded, kept open for a short grace
        #: so their own ``StopFailure`` or ``Stop`` can still count their late turns.
        #: At most one per session; each is ended by its hook, the next prompt, or
        #: the grace timer, whichever comes first.
        self._parked: dict[tuple[str, str], tuple[_RunState, Any, Any]] = {}
        #: Held while a run's turns are emitted (see :meth:`_emit_turns`).
        self._emit_lock = threading.Lock()
        #: Message ids already counted, per session, so a later prompt in the same
        #: session never counts an earlier one's turns.
        self._consumed: dict[str, set[str]] = {}

    def merged_into(self, user_hooks: Any) -> dict[Any, list[Any]]:
        """The user's hooks with this tracker's matcher appended to each event's list."""
        merged: dict[str, list[Any]] = {
            event: list(matchers) for event, matchers in (user_hooks or {}).items()
        }
        for event, hook in (
            ("UserPromptSubmit", self._user_prompt_submit),
            ("PreToolUse", self._pre_tool_use),
            ("PostToolUse", self._post_tool_use),
            ("PostToolUseFailure", self._post_tool_use_failure),
            ("Stop", self._stop),
            # Not in the Python SDK's ``HookEvent``, but the SDK forwards any event
            # name to Claude Code, which fires ``StopFailure`` when a turn ends in an
            # API error (checked against bundled Claude Code 2.1.316).
            (STOP_FAILURE, self._stop_failure),
        ):
            merged.setdefault(event, []).append(HookMatcher(hooks=[hook]))  # type: ignore[list-item]
        return merged

    def _state(self, input_data: Mapping[str, Any]) -> _RunState | None:
        key = _hook_key(input_data)
        state = self._runs.get(key)
        if state is None:
            # A run the next prompt parked is still open for its late hooks. Only
            # Stop, StopFailure, the grace timer or the next prompt claim it.
            parked = self._parked.get(key)
            state = parked[0] if parked is not None else None
        if state is not None and state.run.ended:
            self._runs.pop(key, None)
            return None
        return state

    async def _user_prompt_submit(
        self, input_data: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            key = _hook_key(input_data)
            if key in self._runs and not self._runs[key].run.ended:
                return {}
            path = input_data.get("transcript_path")
            offset = _file_size(path)
            prompt = input_data.get("prompt")
            prompt = prompt if isinstance(prompt, str) else None
            self._cut_stopping(key[0], path, offset)
            self._end_superseded(key[0], path)
            run = self._tracker.start_run()
            if run is None:
                return {}
            state = _RunState(run, key[0], prompt, offset)
            state.key = key
            state.transcript = path
            self._runs[key] = state
            # A fallback end (timeout, release, shutdown, exit) first reads the turns
            # the run completed, so its usage and chat spans are reported.
            run.before_end = lambda: self._read_completed(state, path)
            run.set_input(prompt)
        except Exception:
            logger.warning(
                "Code-defined tracking failed in UserPromptSubmit", exc_info=True
            )
        return {}

    def _cut_stopping(self, session_id: str, path: Any, offset: int) -> None:
        """The session's next prompt: a run still waiting after its ``Stop`` keeps
        only the entries before *offset*, which are the new run's from there on,
        plus its own final response if Claude Code writes that after the cut (see
        :func:`_final_past_cut`). It ends now when its entries are complete, and
        otherwise when its wait completes them or runs out."""
        with self._stopping_lock:
            waiting = list(self._stopping.get(session_id, ()))
        consumed = self._consumed.setdefault(session_id, set())
        for state in waiting:
            if state.finished or state.end_offset is not None:
                # Cut once, at the first next prompt: a later one never widens it.
                continue
            state.end_offset = offset
            entries, complete = _run_entries(path, state, state.last_message, consumed)
            if complete:
                self._succeed(state, entries, state.last_message)

    async def _await_earlier(self, session_id: str, own: _RunState | None) -> None:
        """Waits for the session's earlier runs still reading after their ``Stop``
        to end, each within its own bounded wait, before a later run counts its
        turns: an earlier run's late final response sits past the later run's
        offset. Bounded here too, in case a read failed midway."""
        deadline = time.monotonic() + _TRANSCRIPT_SETTLE_S + _SETTLE_MARGIN_S
        while True:
            with self._stopping_lock:
                waiting = [
                    s
                    for s in self._stopping.get(session_id, ())
                    if s is not own and not s.ended.is_set()
                ]
            if not waiting or time.monotonic() >= deadline:
                return
            await asyncio.sleep(_TRANSCRIPT_POLL_S)

    def _read_completed(self, state: _RunState, path: Any) -> None:
        """Reads the run's completed turns from the transcript once, for a fallback
        end. A plain file read: it never waits for Claude Code."""
        consumed = self._consumed.setdefault(state.session_id, set())
        self._emit_turns(state, _read_entries(path, state.offset), consumed)

    def _end_superseded(self, session_id: str, path: Any) -> None:
        """A new prompt on a session whose earlier run never ended: Claude Code moved
        on, so that run is over. Runs parked by an earlier prompt end now. A run still
        open is parked for :data:`_SUPERSEDED_GRACE_S` rather than ended: Claude Code
        does not wait for ``StopFailure``, so the failed run's hook, and the late
        response it counts, may come after this prompt. Its hook, or the grace, ends
        it (:meth:`_close_superseded`)."""
        for key in [k for k in self._parked if k[0] == session_id]:
            self._close_parked(key)
        for key, state in list(self._runs.items()):
            if key[0] != session_id:
                continue
            del self._runs[key]
            if state.run.ended:
                continue
            if any(_is_interrupt(e) for e in _read_entries(path, state.offset)):
                # Interrupted: Claude Code fires no failure hook, nothing to wait for.
                self._close_superseded(state, path)
                continue
            try:
                timer = asyncio.get_running_loop().call_later(
                    _SUPERSEDED_GRACE_S, self._close_parked, key
                )
            except RuntimeError:  # no loop: nothing will deliver the hook
                self._close_superseded(state, path)
                continue
            self._parked[key] = (state, path, timer)
            read_turns = state.run.before_end

            def release(key: tuple[str, str] = key, read: Any = read_turns) -> None:
                # A fallback end (shutdown, exit) ends the parked run itself: the
                # grace timer and the parked entry go with it.
                parked = self._parked.pop(key, None)
                if parked is not None:
                    parked[2].cancel()
                if read is not None:
                    read()

            state.run.before_end = release

    def _close_parked(self, key: tuple[str, str]) -> None:
        parked = self._parked.pop(key, None)
        if parked is not None:
            parked[2].cancel()
            self._close_superseded(parked[0], parked[1])

    def _take_parked(self, key: tuple[str, str]) -> _RunState | None:
        """The superseded run of *key* still waiting for its hook, no longer parked."""
        parked = self._parked.pop(key, None)
        if parked is None:
            return None
        parked[2].cancel()
        return None if parked[0].run.ended else parked[0]

    def _close_superseded(self, state: _RunState, path: Any) -> None:
        """Ends a superseded run that no hook claimed. It was cancelled when the
        transcript holds Claude Code's interrupt marker, and is otherwise
        unfinished."""
        session_id = state.session_id
        if state.run.ended:
            return
        state.run.before_end = None
        entries = _read_entries(path, state.offset)
        try:
            self._emit_turns(
                state, entries, self._consumed.setdefault(session_id, set())
            )
        except Exception:
            logger.debug("Could not read a superseded run's turns", exc_info=True)
        if any(_is_interrupt(entry) for entry in entries):
            state.run.fail(asyncio.CancelledError(), message=_INTERRUPTED)
        else:
            state.run.unfinished()

    def _settle_denied(self, input_data: Any, tool_use_id: str | None) -> None:
        """A denied call never runs, and Claude Code may fire no Post hook for it,
        so it is settled here: the max-turns check must not wait for it."""
        state = self._state(input_data)
        if state is None:
            return
        use_id = str(input_data.get("tool_use_id") or tool_use_id or "")
        state.settled.add(use_id)
        if self._max_turns is not None:
            _spawn(
                self._check_max_turns(state, input_data.get("transcript_path"), use_id)
            )

    async def _pre_tool_use(
        self, input_data: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            tool_name = str(input_data.get("tool_name") or "")
            if self._deny is not None and self._deny(tool_name):
                # Claude Code's ``disallowed_tools`` does not take an in-process SDK
                # MCP server's tools out of the model's tools, so the variation's
                # selection is enforced here. The app's own hooks ran first, and a
                # deny they return stands.
                self._settle_denied(input_data, tool_use_id)
                return _DENIED
        except Exception:
            logger.warning("Code-defined tool selection failed", exc_info=True)
        try:
            state = self._state(input_data)
            if state is None:
                return {}
            run = state.run
            name = _bare_tool_name(str(input_data.get("tool_name") or ""))
            use_id = str(input_data.get("tool_use_id") or tool_use_id or "")
            span = start_tool_span(name, use_id, run.parent)
            run.open_child(f"tool:{use_id}", span)
            run.tool_called(use_id, name, input_data.get("tool_input"))
            set_tool_call_content_attributes(
                span, run.capture, arguments=input_data.get("tool_input")
            )
        except Exception:
            logger.warning("Code-defined tracking failed in PreToolUse", exc_info=True)
        return {}

    def _finish_tool(
        self, input_data: Any, tool_use_id: str | None, error: str | None
    ) -> None:
        state = self._state(input_data)
        if state is None:
            return
        run = state.run
        use_id = str(input_data.get("tool_use_id") or tool_use_id or "")
        result = input_data.get("tool_response")
        run.tool_finished(
            use_id,
            result=None if error is not None else tool_result_string(result),
            error=error,
        )
        state.settled.add(use_id)
        if self._max_turns is not None:
            _spawn(
                self._check_max_turns(state, input_data.get("transcript_path"), use_id)
            )
        span = run.close_child(f"tool:{use_id}")
        if span is None:
            return
        if error is not None:
            # The tool failed: ERROR with ``tool_error`` and no result.
            _mark_error(span, RuntimeError(error), error_type=TOOL_ERROR)
            return
        try:
            set_tool_call_content_attributes(span, run.capture, result=result)
            succeed_span(span)
        except Exception as exc:
            fail_span(span, exc)
            raise

    async def _post_tool_use(
        self, input_data: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            self._finish_tool(input_data, tool_use_id, None)
        except Exception:
            logger.warning("Code-defined tracking failed in PostToolUse", exc_info=True)
        return {}

    async def _post_tool_use_failure(
        self, input_data: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            self._finish_tool(
                input_data,
                tool_use_id,
                str(input_data.get("error") or "tool call failed"),
            )
        except Exception:
            logger.warning(
                "Code-defined tracking failed in PostToolUseFailure", exc_info=True
            )
        return {}

    async def _stop(
        self, input_data: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            key = _hook_key(input_data)
            # A run the next prompt parked is claimed too: its own Stop may come after
            # that prompt, and its late turns count on it.
            state = self._runs.pop(key, None) or self._take_parked(key)
            if state is None or state.run.ended:
                return {}
            await self._await_earlier(state.session_id, state)
            if state.run.ended:
                return {}
            run = state.run
            run.signal()
            last = input_data.get("last_assistant_message")
            last = last if isinstance(last, str) else None
            path = input_data.get("transcript_path")
            entries = _read_entries(path, state.offset)
            consumed = self._consumed.setdefault(state.session_id, set())
            if _has_final_turn(entries, last, consumed):
                self._succeed(state, entries, last)
                return {}
            # Not awaited: the final turn may reach the transcript only after this
            # hook returns, and the hook must not delay Claude Code. A fallback in
            # the meantime ends the run as a success with the turns written so far,
            # and with those read so far if its own read outlasts the fallback's
            # wait. The session's next prompt ends it too.
            state.last_message = last
            state.latest = entries
            state.path = path
            state.stop_offset = _file_size(path)
            state.settle_deadline = time.monotonic() + _TRANSCRIPT_SETTLE_S
            with self._stopping_lock:
                self._stopping.setdefault(state.session_id, []).append(state)
            run.before_end = lambda: self._succeed(
                state, _read_until_complete(path, state, last, consumed), last
            )
            run.before_end_timeout = lambda: self._succeed(state, state.latest, last)
            run.ending(within=_TRANSCRIPT_SETTLE_S + _SETTLE_MARGIN_S)
            _spawn(self._finish_from_transcript(state, path, last))
        except Exception:
            logger.warning("Code-defined tracking failed in Stop", exc_info=True)
        return {}

    async def _check_max_turns(self, state: _RunState, path: Any, use_id: str) -> None:
        """Claude Code stops a run at ``max_turns`` with no hook: after the tools of
        the last allowed response, it ends with ``error_max_turns``. So when the
        transcript holds ``max_turns`` responses and every tool call of the last one
        has settled, the run fails with that code. Claude Code writes the transcript
        behind the hooks, so the read is retried until this tool's response is there,
        for up to :data:`_MAX_TURNS_SETTLE_S`."""
        assert self._max_turns is not None
        deadline = time.monotonic() + _MAX_TURNS_SETTLE_S
        try:
            while True:
                if state.run.ended:
                    return
                entries = _without_other_runs(state, _read_entries(path, state.offset))
                responses = _responses(entries, self._consumed.get(state.session_id))
                if any(use_id in tools for tools in responses.values()):
                    break
                if time.monotonic() >= deadline:
                    return
                await asyncio.sleep(_TRANSCRIPT_POLL_S)
            if len(responses) < self._max_turns:
                return
            last_tools = list(responses.values())[-1]
            if not last_tools or not last_tools <= state.settled:
                return
            await self._await_earlier(state.session_id, state)
            if state.run.ended or self._runs.get(state.key) is not state:
                return
            del self._runs[state.key]
            state.run.before_end = None
            consumed = self._consumed.setdefault(state.session_id, set())
            self._emit_turns(state, entries, consumed)
            state.run.fail(
                error_type=MAX_TURNS,
                message=f"Reached maximum number of turns ({self._max_turns})",
            )
        except Exception:
            logger.warning("Code-defined tracking failed at max turns", exc_info=True)

    async def _stop_failure(
        self, input_data: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        """Claude Code's ``StopFailure``: the turn ended in an API error. The run fails
        at once, with ``error.type`` set to Claude Code's error code (such as
        ``rate_limit``, ``authentication_failed`` or ``server_error``) and the turns it
        completed counted."""
        try:
            key = _hook_key(input_data)
            state = self._runs.pop(key, None) or self._take_parked(key)
            if state is None or state.run.ended:
                return {}
            await self._await_earlier(state.session_id, state)
            run = state.run
            run.before_end = None
            try:
                consumed = self._consumed.setdefault(state.session_id, set())
                entries = _read_entries(input_data.get("transcript_path"), state.offset)
                self._emit_turns(state, entries, consumed)
            except Exception:
                logger.debug("Could not read a failed run's transcript", exc_info=True)
            code = input_data.get("error")
            code = code if isinstance(code, str) and code else "unknown"
            details = input_data.get("error_details")
            run.fail(
                error_type=code,
                message=details if isinstance(details, str) and details else code,
            )
        except Exception:
            logger.warning("Code-defined tracking failed in StopFailure", exc_info=True)
        return {}

    async def _finish_from_transcript(
        self, state: _RunState, path: Any, last_message: str | None
    ) -> None:
        entries: list[dict[str, Any]] = []
        try:
            consumed = self._consumed.setdefault(state.session_id, set())
            entries = await _settled_entries(path, state, last_message, consumed)
        except Exception:
            logger.warning("Could not read the run's transcript", exc_info=True)
        if not state.run.ended:
            self._succeed(state, entries, last_message)

    def _succeed(
        self, state: _RunState, entries: list[dict[str, Any]], last_message: str | None
    ) -> None:
        """Ends the run as a success, with the turns in *entries* counted. Once: a
        fallback, the session's next prompt and the background read may race."""
        with state.lock:
            if state.finished:
                return
            state.finished = True
        run = state.run
        run.before_end = None
        run.before_end_timeout = None
        output = last_message
        try:
            consumed = self._consumed.setdefault(state.session_id, set())
            self._emit_turns(state, entries, consumed)
            if output is None:
                output = _final_text(entries)
        except Exception:
            logger.warning("Could not read the run's transcript", exc_info=True)
        run.succeed(output, judge_output=output is not None)
        # Only now, with its turns counted: a later run waiting for it, or leaving
        # its final out, sees it as waiting until then.
        state.ended.set()
        with self._stopping_lock:
            waiting = self._stopping.get(state.session_id)
            if waiting is not None and state in waiting:
                waiting.remove(state)
                if not waiting:
                    self._stopping.pop(state.session_id, None)

    def _emit_turns(
        self, state: _RunState, entries: list[dict[str, Any]], consumed: set[str]
    ) -> None:
        """Emits the chat spans and usage of the responses in *entries* not yet
        counted. Serialized: a fallback's cleanup on a worker thread and a hook on
        the loop may both read a run's turns, and *consumed* then counts each
        response once."""
        entries = _without_other_runs(state, entries)
        entries = self._without_earlier_finals(state, entries, consumed)
        with self._emit_lock:
            self._emit_turns_locked(state, entries, consumed)

    def _without_earlier_finals(
        self, state: _RunState, entries: list[dict[str, Any]], consumed: set[str]
    ) -> list[dict[str, Any]]:
        """*entries* without the final response of an earlier run of the session
        that is still waiting past its cut (:func:`_final_past_cut`). It sits after
        this run's offset, and every path that counts this run's turns, a fallback
        or a superseded run included, leaves it to that run."""
        with self._stopping_lock:
            waiting = [
                s
                for s in self._stopping.get(state.session_id, ())
                if s is not state and not s.ended.is_set() and s.end_offset is not None
            ]
        claimed: set[Any] = set()
        for earlier in waiting:
            final, _complete = _final_past_cut(
                earlier.path, earlier, earlier.last_message, consumed
            )
            claimed.update(e["message"].get("id") for e in final)
        if not claimed:
            return entries
        return [
            e
            for e in entries
            if not (
                e.get("type") == "assistant"
                and isinstance(e.get("message"), Mapping)
                and e["message"].get("id") in claimed
            )
        ]

    def _emit_turns_locked(
        self, state: _RunState, entries: list[dict[str, Any]], consumed: set[str]
    ) -> None:
        run = state.run
        config = self._tracker.resolution.config or {}
        inference = InferenceSpans(
            config,
            run.parent,
            run.capture,
            ToolCatalog(config.get("tools"), {}),
            Opening(
                system_instructions=self._tracker.system_prompt,
                messages=[text_message("user", state.prompt)] if state.prompt else [],
            ),
            start_ns=state.start_ns,
        )
        counted: set[str] = set()
        for entry in entries:
            message = entry.get("message")
            if not isinstance(message, Mapping) or entry.get("isSidechain"):
                continue
            at_ns = _timestamp_ns(entry.get("timestamp"))
            if entry.get("type") == "user" and isinstance(message.get("content"), list):
                inference.record(
                    UserMessage(content=message["content"], parent_tool_use_id=None),
                    at_ns,
                )
                continue
            if entry.get("type") != "assistant":
                continue
            message_id = message.get("id")
            if message.get("model") == "<synthetic>" or message_id in consumed:
                continue
            usage = (
                message.get("usage") if isinstance(message.get("usage"), dict) else {}
            )
            inference.record(
                AssistantMessage(
                    content=list(message.get("content") or []),
                    model=str(message.get("model") or ""),
                    parent_tool_use_id=None,
                    usage=usage,
                    message_id=message_id if isinstance(message_id, str) else None,
                    stop_reason=message.get("stop_reason"),
                    session_id=state.session_id or None,
                ),
                at_ns,
            )
            if isinstance(message_id, str) and message_id not in counted:
                counted.add(message_id)
                # One Anthropic response is several transcript entries that repeat
                # the same usage: count it once.
                run.add_usage(add_cached_tokens_to_input(usage or {}))
        consumed.update(counted)
        inference.finish()


async def _settled_entries(
    path: Any, state: _RunState, last_message: str | None, consumed: set[str]
) -> list[dict[str, Any]]:
    """The run's transcript entries, once its final turn is written, the session's
    next prompt has cut them, or the wait is over. Each read is kept on *state*, for
    a fallback that cannot wait."""
    deadline = state.settle_deadline or time.monotonic() + _TRANSCRIPT_SETTLE_S
    while True:
        entries, complete = _run_entries(path, state, last_message, consumed)
        if state.finished:
            return entries
        state.latest = entries
        if complete:
            return entries
        if time.monotonic() >= deadline:
            logger.debug(
                "The transcript did not show the run's final turn within %ss; "
                "tracking the turns it holds",
                _TRANSCRIPT_SETTLE_S,
            )
            return entries
        await asyncio.sleep(_TRANSCRIPT_POLL_S)


def _read_until_complete(
    path: Any, state: _RunState, last_message: str | None, consumed: set[str]
) -> list[dict[str, Any]]:
    """For a fallback during the wait after ``Stop``, on its worker thread: re-reads
    the run's entries until they are complete or the wait is over, keeping each read
    on *state* for a fallback that cannot wait that long."""
    while True:
        entries, complete = _run_entries(path, state, last_message, consumed)
        if state.finished:
            return entries
        state.latest = entries
        if complete or time.monotonic() >= state.settle_deadline:
            return entries
        time.sleep(_TRANSCRIPT_POLL_S)


def _run_entries(
    path: Any, state: _RunState, last_message: str | None, consumed: set[str]
) -> tuple[list[dict[str, Any]], bool]:
    """A run's transcript entries, and whether they are complete: up to the
    session's next prompt once it came (``end_offset``), plus the run's own final
    response when Claude Code wrote it after that prompt (:func:`_final_past_cut`).
    That response is counted on this run only, once per session."""
    entries = _read_entries(path, state.offset, state.end_offset)
    if _has_final_turn(entries, last_message, consumed):
        return entries, True
    if state.end_offset is None:
        return entries, False
    final, complete = _final_past_cut(path, state, last_message, consumed)
    return entries + final, complete


def _final_past_cut(
    path: Any, state: _RunState, last_message: str | None, consumed: set[str]
) -> tuple[list[dict[str, Any]], bool]:
    """The run's final response written after its cut, and whether the run's
    entries are now complete. Only the first response after the cut can be it.

    Attribution is by link only. Claude Code links each transcript entry to the one
    it follows (``parentUuid``). The first response after the cut is this run's
    when its chain reaches an entry written before this run's ``Stop``
    (:attr:`_RunState.stop_offset`), and the run is complete once its text is
    ``last_assistant_message``, so a response whose first block is thinking keeps
    the wait open. A response whose chain reaches the next prompt, or anything else,
    is the next run's, and this run's final will not come. A transcript without
    links is never guessed at: the run ends with its turns before the cut, and
    everything after the cut is the next run's."""
    assert state.end_offset is not None
    own = _own_uuids(state)
    if not own:
        logger.debug(
            "The transcript has no entry links; a run cut by the next prompt ends "
            "with its turns before that prompt"
        )
        return [], True
    responses: list[list[dict[str, Any]]] = []
    for entry in _assistants(_read_entries(path, state.end_offset), consumed):
        message_id = entry["message"].get("id")
        if responses and responses[-1][0]["message"].get("id") == message_id:
            responses[-1].append(entry)
        else:
            responses.append([entry])
    if not responses:
        return [], False
    if not any(_parent(group[0]) for group in responses):
        # Unlinked only when nothing after the cut carries a link.
        logger.debug(
            "The responses after the next prompt carry no entry links; a run cut by "
            "that prompt ends with its turns before it"
        )
        return [], True
    # The chain may pass through entries written after Stop and before the cut.
    chain = _read_entries(path, state.stop_offset)
    first: list[dict[str, Any]] | None = None
    for group in responses:
        if group[0]["message"].get("id") is None or not _parent(group[0]):
            # One unlinked response does not hide a linked final after it.
            continue
        if not _links_to(group[0], own, chain):
            # The next run's: this run's final will not come.
            return [], True
        first = group
        break
    if first is None:
        return [], False
    calls_tool = any(
        isinstance(block, Mapping) and block.get("type") == "tool_use"
        for entry in first
        for block in entry["message"].get("content") or []
    )
    text = "".join(_entry_text(entry) for entry in first)
    matches = (
        last_message is not None
        and not calls_tool
        and "".join(text.split()) == "".join(last_message.split())
    )
    return first, matches


def _prompt_uuid(path: Any, offset: int, prompt: str | None) -> str | None:
    """The ``uuid`` of the user prompt entry that starts the run: the first prompt
    entry at or after the hook's *offset* whose text is the hook's prompt. Claude
    Code writes it after the prompt hook ran (on a fresh session the transcript may
    not exist yet), so an identical prompt before *offset* belongs to an earlier
    run. ``None`` while it is not written, and then no response is attributed by
    link."""
    if prompt is None:
        return None
    for entry in _read_entries(path, offset):
        if _is_prompt(entry) and _entry_text(entry) == prompt:
            uuid = entry.get("uuid")
            if isinstance(uuid, str) and uuid:
                return uuid
    return None


def _without_other_runs(
    state: _RunState, entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """*entries* without the responses another run of the session owns: those whose
    ``parentUuid`` chain reaches a different user prompt than this run's own. A
    transcript read from a run's offset ends at the end of the file, so it holds
    the next prompt's responses too, and an earlier run's late ones; the hooks of
    two runs may read it in either order, and a response counted on the wrong run
    is gone for the right one. A chain that ends without reaching any prompt is
    never guessed at: the response stays."""
    if state.prompt_uuid is None:
        state.prompt_uuid = _prompt_uuid(state.transcript, state.offset, state.prompt)
    if state.prompt_uuid is None or not any(
        e.get("type") == "assistant" and _parent(e) for e in entries
    ):
        return entries
    by_uuid = {
        uuid: e
        for e in _read_entries(state.transcript, 0)
        if isinstance(uuid := e.get("uuid"), str) and uuid
    }

    def other_runs(entry: Mapping[str, Any]) -> bool:
        parent = _parent(entry)
        seen: set[str] = set()
        while parent is not None and parent not in seen:
            seen.add(parent)
            previous = by_uuid.get(parent)
            if previous is None:
                return False
            if _is_prompt(previous):
                return parent != state.prompt_uuid
            parent = _parent(previous)
        return False

    return [e for e in entries if not (e.get("type") == "assistant" and other_runs(e))]


def _own_uuids(state: _RunState) -> set[str]:
    """The ``uuid`` of every transcript entry written before the run's ``Stop``,
    read once: the next prompt, and every entry of the next run, come after it."""
    if state.own_uuids is None:
        state.own_uuids = {
            uuid
            for entry in _read_entries(state.path, 0, state.stop_offset)
            if isinstance(uuid := entry.get("uuid"), str) and uuid
        }
    return state.own_uuids


def _links_to(
    entry: Mapping[str, Any], own: set[str], after: list[dict[str, Any]]
) -> bool:
    """Whether *entry*'s ``parentUuid`` chain reaches one of *own*, the entries
    written before the run's ``Stop``. The chain is followed through the entries
    written since that ``Stop`` (*after*), before the cut and after it, and stops
    at a user prompt, which starts the next run, or at an entry it cannot find."""
    by_uuid = {
        uuid: e for e in after if isinstance(uuid := e.get("uuid"), str) and uuid
    }
    parent = entry.get("parentUuid")
    seen: set[str] = set()
    while isinstance(parent, str) and parent and parent not in seen:
        if parent in own:
            return True
        seen.add(parent)
        previous = by_uuid.get(parent)
        if previous is None or _is_prompt(previous):
            return False
        parent = previous.get("parentUuid")
    return False


def _parent(entry: Mapping[str, Any]) -> str | None:
    parent = entry.get("parentUuid")
    return parent if isinstance(parent, str) and parent else None


def _is_prompt(entry: Mapping[str, Any]) -> bool:
    """Whether *entry* is a user prompt: not a tool result Claude Code records as a
    user entry, nor context the CLI adds itself (``isMeta``) or a compaction
    summary (``isCompactSummary``)."""
    if entry.get("type") != "user":
        return False
    if entry.get("isMeta") is True or entry.get("isCompactSummary") is True:
        return False
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, list):
        return not any(
            isinstance(block, Mapping) and block.get("type") == "tool_result"
            for block in content
        )
    return True


def _read_entries(
    path: Any, offset: int, end: int | None = None
) -> list[dict[str, Any]]:
    """The transcript entries from *offset*, up to *end* when given."""
    if not isinstance(path, str) or not path:
        return []
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read() if end is None else handle.read(max(0, end - offset))
    except OSError:
        return []
    entries: list[dict[str, Any]] = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue  # a partially written last line
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def _is_interrupt(entry: Mapping[str, Any]) -> bool:
    return entry.get("type") == "user" and _entry_text(entry).lstrip().startswith(
        _INTERRUPT_MARKER
    )


def _responses(
    entries: list[dict[str, Any]], consumed: set[str] | None
) -> dict[str, set[str]]:
    """The run's Anthropic responses in order, by message id, each with the ids of
    its tool calls."""
    out: dict[str, set[str]] = {}
    for entry in _assistants(entries, consumed or set()):
        message = entry["message"]
        message_id = message.get("id")
        if not isinstance(message_id, str):
            continue
        tools = out.setdefault(message_id, set())
        for block in message.get("content") or []:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                tools.add(str(block.get("id") or ""))
    return out


def _entry_text(entry: Mapping[str, Any]) -> str:
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        return content
    return "".join(
        str(block.get("text") or "")
        for block in content or []
        if isinstance(block, Mapping) and block.get("type") == "text"
    )


def _assistants(
    entries: list[dict[str, Any]], consumed: set[str]
) -> list[dict[str, Any]]:
    out = []
    for entry in entries:
        message = entry.get("message")
        if (
            entry.get("type") == "assistant"
            and not entry.get("isSidechain")
            and isinstance(message, Mapping)
            and message.get("model") != "<synthetic>"
            and message.get("id") not in consumed
        ):
            out.append(entry)
    return out


def _has_final_turn(
    entries: list[dict[str, Any]], last_message: str | None, consumed: set[str]
) -> bool:
    """Whether the run's final response is in the transcript: its last response calls
    no tool and, when ``Stop`` gave the final message, holds all of its text, ignoring
    whitespace."""
    assistants = _assistants(entries, consumed)
    if not assistants:
        return False
    final_id = assistants[-1]["message"].get("id")
    final = [e for e in assistants if e["message"].get("id") == final_id]
    for entry in final:
        for block in entry["message"].get("content") or []:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                return False
    if last_message is None:
        return True
    text = "".join(_entry_text(e) for e in final)
    return "".join(text.split()) == "".join(last_message.split())


def _final_text(entries: list[dict[str, Any]]) -> str | None:
    for entry in reversed(_assistants(entries, set())):
        text = _entry_text(entry)
        if text:
            return text
    return None


def _timestamp_ns(value: Any) -> int | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return int(datetime.fromisoformat(value).timestamp() * 1_000_000_000)
    except ValueError:
        return None
