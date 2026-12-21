"""Bearer-token isolation and reentrancy tests for the Bedrock messages handler.

These use real boto3 clients with a ``before-send`` hook, so no request goes on the wire.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.awsrequest import AWSPreparedRequest, AWSResponse

from launchdarkly_ai_bedrock_messages import create_bedrock_messages_handler
from launchdarkly_ai_bedrock_messages import handler as handler_module

BASE_CONFIG: dict[str, Any] = {
    "model": {"name": "anthropic.claude-3-haiku-20240307-v1:0"},
    "provider": {"name": "Bedrock"},
    "instructions": "Be concise.",
}

BODY = json.dumps(
    {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }
).encode()


class _Raw:
    def stream(self, **_kwargs: object) -> Iterator[bytes]:
        yield BODY


def _canned() -> AWSResponse:
    return AWSResponse(
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        200,
        {"Content-Type": "application/json"},
        _Raw(),
    )


class _Wire:
    """Records each outgoing Authorization header; holds the first request until released."""

    def __init__(self) -> None:
        self.authorizations: list[str] = []
        self.a_on_wire = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()

    def before_send(
        self, request: AWSPreparedRequest, **_kwargs: object
    ) -> AWSResponse:
        auth = request.headers.get("Authorization", b"")
        text = auth.decode() if isinstance(auth, bytes) else str(auth)
        with self._lock:
            self.authorizations.append(text)
            first = len(self.authorizations) == 1
        if first:
            self.a_on_wire.set()
            self.release.wait(timeout=10)
        return _canned()


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> _Wire:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDBCALLER")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-b")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    recorder = _Wire()

    # Keyless handlers build clients through the module-level default session; bearer-mode
    # handlers build their own session. Record both, and intercept so nothing goes on the wire.
    session = boto3.Session()
    session.events.register("before-send.bedrock-runtime", recorder.before_send)
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", session)

    real_session = boto3.Session

    def recording_session(*args: Any, **kwargs: Any) -> Any:
        created = real_session(*args, **kwargs)
        inner = kwargs.get("botocore_session")
        if inner is not None:
            inner.register("before-send.bedrock-runtime", recorder.before_send)
        return created

    monkeypatch.setattr(boto3, "Session", recording_session)
    return recorder


async def _wait_for(event: threading.Event) -> None:
    while not event.is_set():
        await asyncio.sleep(0.01)


HANDLER_A_TOKEN = "tok-A"


class TestBearerIsolation:
    async def test_keyless_handler_does_not_pick_up_in_flight_bearer_token(
        self, wire: _Wire
    ) -> None:
        """While a bearer-mode call is in flight, a client built without explicit
        credentials must not inherit the outer call's bearer token."""
        handler_a = create_bedrock_messages_handler(
            api_key=HANDLER_A_TOKEN, region="us-east-1"
        )
        handler_b = create_bedrock_messages_handler(region="us-east-1")

        with patch.dict("sys.modules", {"aioboto3": None}):
            task_a = asyncio.create_task(handler_a(BASE_CONFIG, "hi"))
            try:
                await asyncio.wait_for(_wait_for(wire.a_on_wire), timeout=10)
                await asyncio.wait_for(handler_b(BASE_CONFIG, "hi"), timeout=10)
            finally:
                wire.release.set()
                await task_a

        handler_a_sent, handler_b_sent = wire.authorizations
        assert handler_a_sent == f"Bearer {HANDLER_A_TOKEN}"

        handler_b_used_handler_a_token = HANDLER_A_TOKEN in handler_b_sent
        assert not handler_b_used_handler_a_token, (
            f"handler B has no api_key, but it called Bedrock with handler A's token: {handler_b_sent!r}"
        )


class TestBearerLockReentrancy:
    async def test_tool_invoking_another_api_key_handler_does_not_deadlock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A tool executed inside a bearer-mode handler call that invokes another
        api_key Bedrock handler must complete, not wait forever on the lock its
        own outer call holds."""
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        tool_turn: dict[str, Any] = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"toolUse": {"name": "t", "toolUseId": "1", "input": {}}}
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        }

        def turn(text: str) -> dict[str, Any]:
            return {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": text}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            }

        outer = MagicMock()
        outer.converse = MagicMock(side_effect=[tool_turn, turn("done")])
        inner = MagicMock()
        inner.converse = MagicMock(return_value=turn("inner"))
        clients = iter([outer, inner])

        async def tool(_args: dict[str, Any]) -> str:
            return (
                await create_bedrock_messages_handler(api_key="k2")(BASE_CONFIG, "x")
            )["output"]

        config: dict[str, Any] = {
            **BASE_CONFIG,
            "tools": {
                "t": {
                    "name": "t",
                    "description": "nested",
                    "parameters": {"type": "object", "properties": {}},
                }
            },
        }
        lock = getattr(handler_module, "_BEARER_ENV_LOCK", None)
        bearer_session = MagicMock()
        bearer_session.return_value.client = MagicMock(
            side_effect=lambda *a, **k: next(clients)
        )
        try:
            with (
                patch.dict("sys.modules", {"aioboto3": None}),
                patch("boto3.client", side_effect=lambda *a, **k: next(clients)),
                patch("boto3.Session", bearer_session),
            ):
                result = await asyncio.wait_for(
                    create_bedrock_messages_handler(api_key="k1")(
                        config, "hi", {"t": tool}
                    ),
                    timeout=2,
                )
            assert result["output"] == "done"
        finally:
            if lock is not None and lock.locked():
                lock.release()
