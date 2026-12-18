"""One OpenCode session per call, over the stable HTTP API.

``GET /event`` is opened before ``POST /session/{id}/message``. The message
route is the stable API. ``/api/session/{id}/prompt`` is not used: that preview
route rejects the amazon-bedrock provider. The base URL is the loopback server
this process just started. It is not a caller argument.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

import httpx

from launchdarkly_ai_server.utils import bedrock_model_id

from .process import SERVER_USERNAME

# After the message POST returns, keep reading until this session's
# ``session.idle``. A quiet bus ends the turn only after this fallback, so a
# late ``message.updated`` is not dropped the way a 50 ms drain dropped it.
DRAIN_FALLBACK_SECONDS = 5.0
# Session create and abort. The message POST blocks for the whole turn, so
# its timeout is longer, and still finite.
HTTP_TIMEOUT_SECONDS = 30.0
MESSAGE_TIMEOUT_SECONDS = 600.0

ModelResolver = Callable[[dict[str, Any]], tuple[str, str]]


class OpenCodeHTTPError(RuntimeError):
    """The OpenCode server rejected a session or message call.

    ``status_code`` is the HTTP status of the rejected call, when there was one, so a
    failed span carries ``http.response.status_code``."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def default_model(config: dict[str, Any]) -> tuple[str, str]:
    """Map an AI Config model onto an OpenCode provider id and model id.

    A ``provider/model`` name is split, and a ``bedrock/`` prefix becomes
    OpenCode's ``amazon-bedrock`` provider id. Otherwise Bedrock and Gemini use
    OpenCode's provider ids, and any other provider name is lowercased. An
    ``amazon-bedrock`` model id gets ``model.region`` as its cross-region
    inference-profile prefix.
    """
    model = config.get("model")
    model = model if isinstance(model, dict) else {}
    name = model.get("name")
    name = name if isinstance(name, str) else ""
    provider = (
        config.get("provider") if isinstance(config.get("provider"), dict) else {}
    )
    provider_name = provider.get("name") if isinstance(provider, dict) else ""
    provider_name = provider_name if isinstance(provider_name, str) else ""
    if "/" in name:
        provider_id, model_id = name.split("/", 1)
        if provider_id.lower() == "bedrock":
            provider_id = "amazon-bedrock"
    else:
        mapped = {"Bedrock": "amazon-bedrock", "Gemini": "google"}
        provider_id, model_id = mapped.get(provider_name, provider_name.lower()), name
    if provider_id == "amazon-bedrock":
        model_id = bedrock_model_id(model_id, model.get("region"))
    return provider_id, model_id


async def session_events(
    *,
    base_url: str,
    password: str,
    parameters: Mapping[str, Any],
    prompt: str,
    system: str | None,
    provider_id: str,
    model_id: str,
    agent: str | None,
    session_ids: list[str],
    permission: list[dict[str, str]] | None = None,
    message_timeout_seconds: float | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Open one session and yield its bus events.

    The handler owns the HTTP client. ``base_url`` is the ``opencode serve``
    this call started. ``password`` is the secret that start set on the child,
    sent as basic auth with username ``opencode``. Callers do not supply a
    client or a transport. The event stream is opened before the message post.
    The post runs concurrently with the read. This session's ``session.idle`` ends the
    turn. A failed message POST raises without waiting for another bus
    frame. Leaving early cancels the post and aborts the session.

    *permission* is sent as the session's own ``permission`` ruleset
    (``Session.CreateInput.permission``). ``Permission.merge`` appends it
    after the agent's static config permission and ``Permission.disabled``
    resolves the *last* matching rule, so this always wins over whatever the
    opencode.json agent config says: the catalog this call is offering is
    authoritative, not the host's static default.
    """
    http = httpx.AsyncClient(
        auth=(SERVER_USERNAME, password),
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    base = base_url.rstrip("/")
    post: asyncio.Task[httpx.Response] | None = None
    session_id: str | None = None
    succeeded = False
    try:
        async with http.stream(
            "GET",
            f"{base}/event",
            timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS, read=None),
        ) as sse:
            sse.raise_for_status()
            session_body = {"permission": permission} if permission else None
            created = await http.post(
                f"{base}/session",
                json=session_body,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            if created.status_code >= 400:
                raise OpenCodeHTTPError(
                    f"POST /session -> {created.status_code}",
                    status_code=created.status_code,
                )
            session_id = _session_id(created.json())
            session_ids.append(session_id)
            # Forwarded parameters go first, so the handler's own fields always win.
            body: dict[str, Any] = {
                **parameters,
                "parts": [{"type": "text", "text": prompt}],
                "model": {"providerID": provider_id, "modelID": model_id},
            }
            if system:
                body["system"] = system
            if agent:
                body["agent"] = agent
            post = asyncio.create_task(
                http.post(
                    f"{base}/session/{session_id}/message",
                    json=body,
                    timeout=httpx.Timeout(
                        HTTP_TIMEOUT_SECONDS,
                        read=MESSAGE_TIMEOUT_SECONDS
                        if message_timeout_seconds is None
                        else message_timeout_seconds,
                    ),
                )
            )
            async for event in _read_until_done(sse, post, session_id):
                yield event
            response = await post
            if response.status_code >= 400:
                raise OpenCodeHTTPError(
                    f"POST /session/{session_id}/message -> {response.status_code}",
                    status_code=response.status_code,
                )
            succeeded = True
    finally:
        if not succeeded and session_id is not None:
            if post is not None and not post.done():
                post.cancel()
                try:
                    await post
                except BaseException:
                    pass
            try:
                await http.post(
                    f"{base}/session/{session_id}/abort",
                    timeout=HTTP_TIMEOUT_SECONDS,
                )
            except Exception:
                pass
        await http.aclose()


async def register_mcp_bridge(
    *, base_url: str, password: str, name: str, url: str, token: str, timeout_ms: int
) -> None:
    """``POST /mcp``: attaches a remote MCP server to the running instance.

    Per-call, not per-session: the route adds the server to the instance
    (``MCP.add``), so this must run before the session's message is posted,
    not before the session itself — there is no per-session MCP attachment.
    """
    base = base_url.rstrip("/")
    async with httpx.AsyncClient(
        auth=(SERVER_USERNAME, password), timeout=HTTP_TIMEOUT_SECONDS
    ) as http:
        response = await http.post(
            f"{base}/mcp",
            json={
                "name": name,
                "config": {
                    "type": "remote",
                    "url": url,
                    "headers": {"Authorization": f"Bearer {token}"},
                    "oauth": False,
                    "timeout": timeout_ms,
                },
            },
        )
        if response.status_code >= 400:
            raise OpenCodeHTTPError(
                f"POST /mcp -> {response.status_code}",
                status_code=response.status_code,
            )
        # HTTP 200 is the status map MCP.add stored, not a connection. The
        # route returns that map keyed by server name; a server whose status
        # is anything but "connected" is not callable.
        try:
            reported = response.json()
        except ValueError as exc:
            raise OpenCodeHTTPError(
                "POST /mcp returned a body that is not JSON"
            ) from exc
        entry = reported.get(name) if isinstance(reported, dict) else None
        state = entry.get("status") if isinstance(entry, dict) else None
        if state != "connected":
            raise OpenCodeHTTPError(
                f"POST /mcp registered {name!r} but its status is {state!r}"
            )


async def disconnect_mcp_bridge(*, base_url: str, password: str, name: str) -> None:
    """``POST /mcp/{name}/disconnect``, best-effort.

    Swallows every error: this runs from a ``finally``, after the turn is
    already done, and the opencode process this call started (or shares) is
    about to be told to stop regardless of whether this succeeds.
    """
    base = base_url.rstrip("/")
    try:
        async with httpx.AsyncClient(
            auth=(SERVER_USERNAME, password), timeout=HTTP_TIMEOUT_SECONDS
        ) as http:
            await http.post(f"{base}/mcp/{name}/disconnect")
    except httpx.HTTPError:
        pass


async def _read_until_done(
    response: httpx.Response,
    post: asyncio.Task[httpx.Response],
    session_id: str,
) -> AsyncGenerator[dict[str, Any], None]:
    """Read the bus until this session is idle, or the message POST fails.

    The next SSE line is raced against the post task. A status of 400 or
    higher raises immediately, even when ``/event`` stays open. After the
    post returns successfully, reading continues until this session's
    ``session.idle`` or ``DRAIN_FALLBACK_SECONDS`` of silence. An idle event
    with no session id does not end the turn.
    """
    lines = response.aiter_lines()
    line_task: asyncio.Task[str | None] | None = None
    try:
        while True:
            if post.done():
                _raise_if_message_failed(post, session_id)
            if line_task is None:
                line_task = asyncio.create_task(_next_line(lines))
            waiting: set[asyncio.Task[Any]] = {line_task}
            if not post.done():
                waiting.add(post)
            finished, _pending = await asyncio.wait(
                waiting,
                timeout=DRAIN_FALLBACK_SECONDS if post.done() else None,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not finished:
                return
            if post in finished:
                _raise_if_message_failed(post, session_id)
            if line_task not in finished:
                continue
            line = line_task.result()
            line_task = None
            if line is None:
                return
            event = _parse_frame(line)
            if event is None:
                continue
            yield event
            if (
                event.get("type") == "session.idle"
                and _frame_session(event) == session_id
            ):
                return
    finally:
        # Cancel and await before the caller closes GET /event. A bare cancel
        # leaves this read running into the closed stream. The quiet-bus
        # return and a failed message POST both leave it pending.
        if line_task is not None and not line_task.done():
            line_task.cancel()
        if line_task is not None:
            try:
                await line_task
            except asyncio.CancelledError:
                pass


async def _next_line(lines: Any) -> str | None:
    try:
        line = await lines.__anext__()
    except StopAsyncIteration:
        return None
    return line if isinstance(line, str) else None


def _raise_if_message_failed(
    post: asyncio.Task[httpx.Response], session_id: str
) -> None:
    response = post.result()
    if response.status_code >= 400:
        raise OpenCodeHTTPError(
            f"POST /session/{session_id}/message -> {response.status_code}",
            status_code=response.status_code,
        )


def _session_id(body: object) -> str:
    if isinstance(body, dict):
        raw = body.get("id")
        if isinstance(raw, str) and raw:
            return raw
        data = body.get("data")
        if isinstance(data, dict):
            nested = data.get("id")
            if isinstance(nested, str) and nested:
                return nested
    raise OpenCodeHTTPError("session create returned no id")


def _parse_frame(line: str) -> dict[str, Any] | None:
    text = line.strip()
    if text.startswith("data:"):
        text = text[5:].lstrip()
    if not text or text[0] != "{":
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _frame_session(event: dict[str, Any]) -> str | None:
    properties = event.get("properties")
    if not isinstance(properties, dict):
        return None
    raw = properties.get("sessionID")
    return raw if isinstance(raw, str) and raw else None
