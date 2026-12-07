"""Exercise the message POST and SSE timeout contract with synthetic HTTP."""

import asyncio
import json
from contextlib import aclosing
from pathlib import Path

import httpx
import pytest

from launchdarkly_ai_opencode_agents import create_opencode_handler
from launchdarkly_ai_opencode_agents import server as server_mod


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_message_post_timeout_must_be_finite_and_positive(
    tmp_path: Path, timeout: float
) -> None:
    with pytest.raises(ValueError, match="message_timeout_seconds"):
        create_opencode_handler(
            cwd=tmp_path,
            config=tmp_path / "opencode.json",
            env={},
            message_timeout_seconds=timeout,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["default", "extended", "caller_deadline"])
async def test_message_post_timeout_during_active_sse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    progress_consumed = asyncio.Event()
    post_finished = asyncio.Event()
    requests = []
    events = []
    original_client = httpx.AsyncClient

    class EventStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            frames = [
                {
                    "type": "message.updated",
                    "properties": {
                        "sessionID": "ses",
                        "info": {"id": "m1", "role": "assistant"},
                    },
                },
                {
                    "type": "message.part.delta",
                    "properties": {
                        "sessionID": "ses",
                        "messageID": "m1",
                        "partID": "p1",
                        "field": "text",
                        "delta": "progress",
                    },
                },
            ]
            for frame in frames:
                yield f"data: {json.dumps(frame)}\n\n".encode()
            await post_finished.wait()
            yield b'data: {"type":"session.idle","properties":{"sessionID":"ses"}}\n\n'

        async def aclose(self):
            events.append("sse_closed")

    async def respond(request):
        path = request.url.path
        requests.append(path)
        if path == "/event":
            assert request.extensions["timeout"]["read"] is None
            return httpx.Response(200, stream=EventStream())
        if path == "/session":
            return httpx.Response(200, json={"id": "ses"})
        if path == "/session/ses/abort":
            events.append("aborted")
            return httpx.Response(200)
        assert path == "/session/ses/message"
        await progress_consumed.wait()
        try:
            if mode == "caller_deadline":
                await asyncio.Future()
            # MockTransport leaves timeout enforcement to the mock. Model a
            # response arriving after 2s without a real sleep or read race.
            read_timeout = request.extensions["timeout"]["read"]
            if read_timeout < 2:
                raise httpx.ReadTimeout("synthetic POST read timeout", request=request)
            assert request.extensions["timeout"] == {
                "read": 3.0,
                "connect": 30.0,
                "write": 30.0,
                "pool": 30.0,
            }
            post_finished.set()
            return httpx.Response(200)
        except asyncio.CancelledError:
            events.append("post_cancelled")
            raise

    def client(**kwargs):
        return original_client(transport=httpx.MockTransport(respond), **kwargs)

    def fake_spawn():
        class Process:
            password = "synthetic"

            async def start(self):
                return "http://opencode.test"

            async def stop(self):
                events.append("process_stopped")

        return Process()

    monkeypatch.setattr(server_mod, "MESSAGE_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", client)
    options = {} if mode == "default" else {"message_timeout_seconds": 3.0}
    handler = create_opencode_handler(
        cwd=tmp_path, config=tmp_path / "opencode.json", env={}, **options
    )
    monkeypatch.setattr(type(handler._serve), "spawn", lambda self: fake_spawn())

    async def consume(deadline=None):
        async with aclosing(await handler.stream({}, "fixture", None, None)) as stream:
            async for event in stream:
                if event["type"] == "TEXT_MESSAGE_CONTENT":
                    events.append("chunk")
                    progress_consumed.set()
                    if deadline is not None:
                        deadline.reschedule(asyncio.get_running_loop().time())
                if event["type"] == "done":
                    assert event["output"] == "progress"
                    events.append("done")

    async with asyncio.timeout(3):
        if mode == "default":
            with pytest.raises(httpx.ReadTimeout, match="synthetic POST read timeout"):
                await consume()
            assert events == ["chunk", "sse_closed", "aborted", "process_stopped"]
        elif mode == "caller_deadline":
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(None) as deadline:
                    await consume(deadline)
            assert "post_cancelled" in events
            assert events[-2:] == ["aborted", "process_stopped"]
        else:
            await consume()
            assert events == ["chunk", "sse_closed", "done", "process_stopped"]
    assert requests[:3] == ["/event", "/session", "/session/ses/message"]
