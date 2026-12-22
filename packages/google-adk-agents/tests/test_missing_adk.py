"""google-adk is not a declared dependency, so a missing install must fail with a clear error."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import launchdarkly_ai_google_adk_agents.handler as handler_mod
import launchdarkly_ai_google_adk_agents.native_graph as native_mod
from launchdarkly_ai_google_adk_agents.handler import (
    _create_google_adk_agents_handler,
)
from launchdarkly_ai_google_adk_agents.native_graph import to_adk_agents

CONFIG: dict[str, Any] = {
    "model": {"name": "gemini-2.5-flash"},
    "provider": {"name": "Google"},
    "instructions": "Be helpful.",
}
MESSAGE = "google-adk is required: install google-adk[extensions]>=2.9.2"


@pytest.fixture(autouse=True)
def _adk_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (handler_mod, native_mod):
        for name in ("LlmAgent", "InMemoryRunner", "FunctionTool"):
            monkeypatch.setattr(module, name, None)
    monkeypatch.setattr(handler_mod, "Gemini", None)


async def test_handler_without_adk_raises_a_clear_error() -> None:
    handler = _create_google_adk_agents_handler()
    with pytest.raises(RuntimeError, match=r"google-adk is required"):
        await handler(CONFIG, "hi")


async def test_handler_with_injected_model_but_no_adk_raises_a_clear_error() -> None:
    handler = _create_google_adk_agents_handler(model=object())
    with pytest.raises(RuntimeError, match=r"google-adk is required"):
        await handler(CONFIG, "hi")


async def test_stream_without_adk_raises_a_clear_error() -> None:
    handler = _create_google_adk_agents_handler()
    with pytest.raises(RuntimeError, match=r"google-adk is required"):
        stream = await handler.stream(CONFIG, "hi")
        async for _ in stream:
            pass


async def test_graph_without_adk_raises_a_clear_error() -> None:
    node = SimpleNamespace(
        key="root", config=CONFIG, meta={}, edges=[], is_terminal=True
    )
    graph = SimpleNamespace(enabled=True, key="g", root=node, get_node=lambda k: node)

    async def resolved() -> Any:
        return graph

    with pytest.raises(RuntimeError, match=r"google-adk is required"):
        await to_adk_agents(resolved(), {}).invoke("hi")
