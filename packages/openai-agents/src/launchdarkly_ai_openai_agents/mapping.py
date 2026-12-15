"""The one mapping of an AI Config variation onto a code-defined ``Agent``.

Used by :func:`~launchdarkly_ai_openai_agents.resolve_openai_agent` on a served
variation that is not the linked one, by the native graph adapter's ``agents``
option, and by the offline handler built with ``create_openai_agents_handler(agent=...)``.
One function, so the three cannot drift apart.

The mapping copies the user's agent and replaces only what the variation defines:
``instructions``, ``model``, ``model_settings`` (merged field by field, the variation
winning) and, when the variation has ``tools``, which of the code's function tools
are offered. Everything else the user set stays: name, handoffs, guardrails, output
type, hosted tools, MCP servers and hooks.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
from collections.abc import Callable, Mapping
from typing import Any

from launchdarkly_ai_server import (
    AiConfigRep,
    NativeTool,
    is_function_tool,
    tool_result_string,
)
from launchdarkly_ai_server.code_defined import (
    _CannotRun,
    _config_instructions,
    _defines_prompt,
    _log_once,
)
from launchdarkly_ai_server.utils import model_parameters

from .handler import _model_settings_parameters

logger = logging.getLogger("launchdarkly_ai_openai_agents.code_defined")


def _build_config_tools(
    config_tools: Mapping[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
) -> list[Any]:
    """``FunctionTool``s for the config tools that have a function handler, built as
    the native graph builds node tools. A missing handler or a ``NativeTool``
    is never offered."""
    import importlib

    agents_mod = importlib.import_module("agents")
    # Not `agents.tool`, which is a submodule.
    FunctionTool = agents_mod.FunctionTool

    result = []
    for name, tool_cfg in config_tools.items():
        if not is_function_tool(tool_handlers.get(name), name):
            continue
        cfg = tool_cfg if isinstance(tool_cfg, Mapping) else {}

        # on_invoke_tool receives (ToolContext, json_args_str); decode and dispatch.
        async def _execute(_ctx: Any, args_str: str, _name: str = name) -> str:
            handler = tool_handlers.get(_name)
            if not handler or isinstance(handler, NativeTool):
                raise ValueError(f'No handler registered for tool "{_name}"')
            try:
                args = json.loads(args_str) if args_str else {}
            except (json.JSONDecodeError, ValueError):
                args = {}
            # Handlers may be sync or async; awaiting a plain return raises.
            result = handler(args)
            if inspect.isawaitable(result):
                result = await result
            return tool_result_string(result)

        result.append(
            FunctionTool(
                name=name,
                description=cfg.get("description", "") or "",
                params_json_schema=cfg.get("parameters")
                or {"type": "object", "properties": {}},
                on_invoke_tool=_execute,
                # Send the config's schema as given, like the TypeScript graph's `strict: false`.
                strict_json_schema=False,
            )
        )
    return result


def _provider_name(config: AiConfigRep) -> str:
    provider = config.get("provider") or {}
    name = provider.get("name") if isinstance(provider, Mapping) else None
    return name if isinstance(name, str) else ""


def _variation_changes(
    agent: Any,
    config: AiConfigRep,
    variables: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    *,
    config_key: str,
    variation_key: str | None,
) -> dict[str, Any]:
    """The ``agent.clone(**changes)`` arguments that apply *config* to *agent*.

    Raises :class:`_CannotRun` when the variation's provider is not OpenAI: this
    package has no route to another provider. The agent itself is never mutated."""
    import importlib

    agents_mod = importlib.import_module("agents")

    provider = _provider_name(config)
    if provider and provider.strip().lower() != "openai":
        raise _CannotRun(f"provider {provider!r} is not OpenAI")

    changes: dict[str, Any] = {}
    instructions = _config_instructions(
        config, variables, config_key=config_key, variation_key=variation_key
    )
    if _defines_prompt(config, as_text=True):
        # A code callable is replaced by the variation's string. A variation that
        # defines no prompt keeps the code's (§10.5).
        changes["instructions"] = instructions or ""

    model = config.get("model") or {}
    model_name = model.get("name") if isinstance(model, Mapping) else None
    if isinstance(model_name, str) and model_name.strip():
        changes["model"] = model_name

    if "max_turns" in model_parameters(config):
        logger.debug(
            "max_turns is a Runner.run argument the application owns; it is not applied"
        )
    params = _model_settings_parameters(config)
    if params:
        # The settings the clone would have had: `Agent.clone` resets settings that were
        # only the old model's implicit defaults when the model changes.
        base = (
            agent.clone(model=changes["model"]).model_settings
            if "model" in changes
            else agent.model_settings
        )
        changes["model_settings"] = base.resolve(agents_mod.ModelSettings(**params))

    config_tools = config.get("tools")
    if isinstance(config_tools, Mapping):
        changes["tools"] = _select_tools(
            agent,
            config_tools,
            tool_handlers,
            config_key=config_key,
            variation_key=variation_key,
        )
    return changes


def _select_tools(
    agent: Any,
    config_tools: Mapping[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    *,
    config_key: str,
    variation_key: str | None,
) -> list[Any]:
    """The code's tools a variation selects, by name.

    A code function tool is kept when the variation names it, with the variation's
    description; its schema and function are the code's. A tool that is not a
    function tool (a hosted tool, for example) is kept. A variation tool with no code
    tool is built from *tool_handlers*, or dropped with one warning."""
    import importlib

    FunctionTool = importlib.import_module("agents").FunctionTool

    selected: list[Any] = []
    code_names: set[str] = set()
    for tool in agent.tools or []:
        if not isinstance(tool, FunctionTool):
            selected.append(tool)
            continue
        code_names.add(tool.name)
        if tool.name not in config_tools:
            continue
        cfg = config_tools[tool.name]
        description = cfg.get("description") if isinstance(cfg, Mapping) else None
        if (
            isinstance(description, str)
            and description
            and description != tool.description
        ):
            tool = dataclasses.replace(tool, description=description)
        selected.append(tool)
    for name, cfg in config_tools.items():
        if name in code_names:
            continue
        built = _build_config_tools({name: cfg}, tool_handlers)
        if built:
            selected.extend(built)
            continue
        _log_once(
            logging.WARNING,
            (config_key, "tool_without_code", variation_key, name),
            "Variation %r of AI Config %r offers tool %r, which neither the agent nor "
            "tool_handlers implements; it is dropped",
            variation_key,
            config_key,
            name,
        )
    return selected
