"""The deprecated ``launchdarkly_ai_server.experimental.shadow_requests`` wrappers.

They delegate to core shadow requests and warn. Core behaviour is covered in
``test_shadows.py``.
"""

import asyncio
import logging
import pickle
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import launchdarkly_ai_server
import launchdarkly_ai_server.lifecycle as lifecycle_module
from launchdarkly_ai_server import ProviderHandler, ShadowTask, agui
from launchdarkly_ai_server import shadows as core
from launchdarkly_ai_server.experimental import shadow_requests as sr
from launchdarkly_ai_server.sdk_usage import reset_sdk_usage

CONTEXT = {"kind": "user", "key": "u1"}
FUTURE = int(time.time() * 1000) + 3_600_000


def _value() -> dict[str, Any]:
    return {
        "_ldMeta": {
            "enabled": True,
            "variationKey": "a",
            "version": 1,
            "mode": "messages",
        },
        "model": {"name": "gpt-4"},
        "provider": {"name": "TestProvider"},
        "instructions": "Be helpful.",
        "shadowConfiguration": {
            "shadows": {
                "fallthrough": [
                    {
                        "id": "shadow-1",
                        "variationKey": "b",
                        "samplingRate": 1.0,
                        "endsAt": FUTURE,
                    }
                ]
            },
            "variations": {
                "b": {
                    "_ldMeta": {
                        "enabled": True,
                        "variationKey": "b",
                        "version": 2,
                        "mode": "messages",
                    },
                    "model": {"name": "claude-x"},
                    "provider": {"name": "ShadowProvider"},
                    "instructions": "Shadow.",
                }
            },
        },
    }


def _client() -> MagicMock:
    c = MagicMock()
    c.track = MagicMock()
    c.flush = AsyncMock()
    c.close = AsyncMock()
    c.variation_detail = AsyncMock(
        return_value=SimpleNamespace(value=_value(), reason={"kind": "FALLTHROUGH"})
    )
    lifecycle_module._set_client_for_testing(c)
    return c


class _Recorder:
    def __init__(self, provider: str, output: str = "ok") -> None:
        self.calls = 0
        self._output = output
        self.handler = ProviderHandler(
            fn=self._fn,  # type: ignore[arg-type]
            provides_for=(provider, "messages"),
        )

    async def _fn(self, *args: Any) -> dict[str, Any]:
        self.calls += 1
        return {"output": self._output, "usage": {"input_tokens": 1}}


def _usage(client: MagicMock) -> list[str]:
    return [
        c[0][2].get("helper")
        for c in client.track.call_args_list
        if c[0][0] == "$ld:ai:sdk:usage"
    ]


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    lifecycle_module._reset_for_testing()
    reset_sdk_usage()
    yield
    lifecycle_module._reset_for_testing()


def test_names_are_the_core_types() -> None:
    with pytest.deprecated_call():
        assert sr.ShadowTask is launchdarkly_ai_server.ShadowTask
    with pytest.deprecated_call():
        assert sr.ShadowResult is launchdarkly_ai_server.ShadowResult


def test_importing_shadow_task_warns() -> None:
    with pytest.deprecated_call(match="Import ShadowTask from launchdarkly_ai_server"):
        from launchdarkly_ai_server.experimental.shadow_requests import (
            ShadowTask as Deprecated,
        )
    assert Deprecated is launchdarkly_ai_server.ShadowTask


def test_importing_shadow_result_warns() -> None:
    with pytest.deprecated_call(
        match="Import ShadowResult from launchdarkly_ai_server"
    ):
        from launchdarkly_ai_server.experimental.shadow_requests import (
            ShadowResult as Deprecated,
        )
    assert Deprecated is launchdarkly_ai_server.ShadowResult


def test_other_missing_names_raise_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        sr.missing  # noqa: B018


def test_shadow_config_warns() -> None:
    with pytest.deprecated_call(match="next major release"):
        sr.shadow_config(key="flag")


async def test_shadow_config_runs_shadows_like_config() -> None:
    client = _client()
    a, b = _Recorder("TestProvider", "real answer"), _Recorder("ShadowProvider")
    with pytest.deprecated_call():
        caller = sr.shadow_config(key="flag", handler=[a.handler, b.handler])
    response = await caller.invoke("hi", CONTEXT)
    await core._wait_for_shadows_for_testing()
    assert response.response == "real answer"
    assert response.shadow_tasks is None
    assert b.calls == 1
    assert _usage(client) == ["client.config.invoke"]


async def test_on_task_receives_the_tasks_and_nothing_runs() -> None:
    _client()
    a, b = _Recorder("TestProvider"), _Recorder("ShadowProvider")
    tasks: list[ShadowTask] = []
    with pytest.deprecated_call():
        caller = sr.shadow_config(
            key="flag", handler=[a.handler, b.handler], on_task=tasks.append
        )
    response = await caller.invoke("hi", CONTEXT)
    await core._wait_for_shadows_for_testing()
    assert [t.shadow_request_id for t in tasks] == ["shadow-1"]
    assert response.shadow_tasks is None
    assert b.calls == 0


async def test_on_task_receives_stream_tasks() -> None:
    client = _client()
    a, b = _Recorder("TestProvider"), _Recorder("ShadowProvider")
    tasks: list[ShadowTask] = []
    with pytest.deprecated_call():
        caller = sr.shadow_config(
            key="flag", handler=[a.handler, b.handler], on_task=tasks.append
        )
    events = [e async for e in caller.stream("hi", CONTEXT)]
    assert "shadow_tasks" not in events[-1]
    assert [t.shadow_request_id for t in tasks] == ["shadow-1"]
    assert b.calls == 0
    assert _usage(client) == ["client.config.stream"]


async def test_on_task_receives_agui_stream_tasks() -> None:
    _client()
    a, b = _Recorder("TestProvider"), _Recorder("ShadowProvider")
    tasks: list[ShadowTask] = []
    with pytest.deprecated_call():
        caller = sr.shadow_config(
            key="flag", handler=[a.handler, b.handler], on_task=tasks.append
        )
    async for _ in agui.stream(caller, "hi", CONTEXT):
        pass
    assert len(tasks) == 1
    assert b.calls == 0


async def test_on_task_errors_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    _client()

    def explode(task: ShadowTask) -> None:
        raise RuntimeError("queue full")

    with pytest.deprecated_call():
        caller = sr.shadow_config(
            key="flag",
            handler=[
                _Recorder("TestProvider").handler,
                _Recorder("ShadowProvider").handler,
            ],
            on_task=explode,
        )
    with caplog.at_level(logging.WARNING, logger=sr.logger.name):
        response = await caller.invoke("hi", CONTEXT)
    assert response.response == "ok"
    assert any("on_task" in m for m in caplog.messages)


@pytest.mark.parametrize("timeout_s", [0, -1, float("inf"), float("nan")])
def test_shadow_config_checks_the_timeout(timeout_s: float) -> None:
    with pytest.deprecated_call(), pytest.raises(ValueError, match="shadow_timeout_s"):
        sr.shadow_config(key="flag", shadow_timeout_s=timeout_s)


class _Slow:
    """A shadow handler that sleeps past any test deadline and records how long it
    ran before it was cancelled."""

    def __init__(self) -> None:
        self.elapsed: list[float] = []
        self.handler = ProviderHandler(
            fn=self._fn,  # type: ignore[arg-type]
            provides_for=("ShadowProvider", "messages"),
        )

    async def _fn(self, *args: Any) -> dict[str, Any]:
        start = time.monotonic()
        try:
            await asyncio.sleep(5)
        finally:
            self.elapsed.append(time.monotonic() - start)
        return {"output": "late", "usage": {}}


def _shadow_errors(client: MagicMock) -> int:
    return sum(
        1
        for c in client.track.call_args_list
        if c[0][0] == "$ld:ai-shadow:generation:error"
    )


async def test_shadow_timeout_s_times_out_like_config_shadow_timeout_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines: list[float] = []
    with_deadline = core._with_deadline

    def record(handler: ProviderHandler, deadline_s: float) -> ProviderHandler:
        deadlines.append(deadline_s)
        return with_deadline(handler, deadline_s)

    monkeypatch.setattr(core, "_with_deadline", record)

    wrapper_client, wrapper_slow = _client(), _Slow()
    with pytest.deprecated_call():
        wrapper = sr.shadow_config(
            key="flag",
            handler=[_Recorder("TestProvider").handler, wrapper_slow.handler],
            shadow_timeout_s=0.05,
        )
    await wrapper.invoke("hi", CONTEXT)
    await core._wait_for_shadows_for_testing()

    config_client, config_slow = _client(), _Slow()
    await launchdarkly_ai_server.config(
        key="flag",
        handler=[_Recorder("TestProvider").handler, config_slow.handler],
        shadow_timeout_seconds=0.05,
    ).invoke("hi", CONTEXT)
    await core._wait_for_shadows_for_testing()

    assert deadlines == [0.05, 0.05]
    assert _shadow_errors(wrapper_client) == _shadow_errors(config_client) == 1
    (wrapper_elapsed,) = wrapper_slow.elapsed
    (config_elapsed,) = config_slow.elapsed
    assert abs(wrapper_elapsed - config_elapsed) < 0.04


async def test_pickled_experimental_task_loads_as_the_core_task() -> None:
    """A task pickled by the released experimental ``ShadowTask``, which stored
    ``timeout_s``, loads as the core class and runs."""
    _client()
    b = _Recorder("ShadowProvider")
    response = await launchdarkly_ai_server.config(
        key="flag",
        handler=[_Recorder("TestProvider").handler, b.handler],
        skip_shadows=True,
    ).invoke("hi", CONTEXT)
    task = response.shadow_tasks[0]

    class Released:
        pass

    Released.__module__ = sr.__name__
    Released.__qualname__ = "ShadowTask"
    old = Released()
    old.__dict__.update(vars(task))
    old.__dict__["timeout_s"] = old.__dict__.pop("timeout_seconds")
    # Bound for the dump only, so pickle records the experimental path.
    sr.ShadowTask = Released  # type: ignore[misc]
    try:
        data = pickle.dumps(old)
    finally:
        del sr.ShadowTask

    with pytest.deprecated_call(match="Import ShadowTask"):
        restored = pickle.loads(data)
    assert type(restored) is launchdarkly_ai_server.ShadowTask
    assert restored == task
    assert not hasattr(restored, "timeout_s")
    result = await launchdarkly_ai_server.run_shadow(restored, [b.handler])
    assert result.error is None


async def test_run_shadow_delegates_to_core_and_warns() -> None:
    client = _client()
    a, b = _Recorder("TestProvider"), _Recorder("ShadowProvider")
    response = await launchdarkly_ai_server.config(
        key="flag", handler=[a.handler, b.handler], skip_shadows=True
    ).invoke("hi", CONTEXT)
    with pytest.deprecated_call(match="launchdarkly_ai_server.run_shadow"):
        result = await sr.run_shadow(response.shadow_tasks[0], [b.handler])
    assert result.error is None
    assert b.calls == 1
    assert "client.runShadow" in _usage(client)
    assert not [h for h in _usage(client) if h.startswith("experimental.")]
