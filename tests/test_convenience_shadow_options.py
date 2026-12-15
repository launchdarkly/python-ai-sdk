"""Each provider's convenience function passes the shadow options on to ``config()``."""

from __future__ import annotations

import importlib
from typing import Any

import pytest

CONTEXT = {"kind": "user", "key": "u1"}

#: Handler module to its convenience function. Each one calls ``_config()``.
HELPERS: dict[str, str] = {
    "launchdarkly_ai_claude_messages.handler": "claude_messages",
    "launchdarkly_ai_claude_agents.handler": "claude_agents",
    "launchdarkly_ai_openai_messages.handler": "openai_messages",
    "launchdarkly_ai_openai_agents.handler": "openai_agents",
    "launchdarkly_ai_langchain_messages.handler": "langchain_messages",
    "launchdarkly_ai_langchain_agents.handler": "langchain_agents",
    "launchdarkly_ai_litellm_messages.handler": "litellm_messages",
    "launchdarkly_ai_litellm_agents.handler": "litellm_agents",
    "launchdarkly_ai_opencode_agents.handler": "opencode_agents",
    "launchdarkly_ai_vercel_messages.handler": "vercel_messages",
    "launchdarkly_ai_vercel_agents.handler": "vercel_agents",
}


#: Arguments a convenience function needs before it reaches ``_config()``.
EXTRA: dict[str, dict[str, Any]] = {
    "opencode_agents": {"cwd": ".", "config": "opencode.json", "env": {}},
}


class _Instance:
    def invoke(self, *args: Any, **kwargs: Any) -> str:
        return "invoked"


@pytest.mark.parametrize(("module_name", "function"), HELPERS.items())
def test_convenience_function_passes_shadow_options(
    module_name: str, function: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module(module_name)
    seen: dict[str, Any] = {}

    def fake_config(**kwargs: Any) -> _Instance:
        seen.update(kwargs)
        return _Instance()

    monkeypatch.setattr(module, "_config", fake_config)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    result = getattr(module, function)(
        "flag",
        "hi",
        CONTEXT,
        shadow_timeout_seconds=12.5,
        skip_shadows=True,
        **EXTRA.get(function, {}),
    )
    assert result == "invoked"
    assert seen["shadow_timeout_seconds"] == 12.5
    assert seen["skip_shadows"] is True
