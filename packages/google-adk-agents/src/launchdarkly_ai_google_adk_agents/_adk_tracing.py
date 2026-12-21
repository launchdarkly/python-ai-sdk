"""Keeps ADK's own spans (scope ``gcp.vertex.agent``) out of the handler's runs.

The handler already exports ``chat`` and ``execute_tool`` spans, so ADK's own ``invocation``,
``call_llm``, ``generate_content`` and ``execute_tool`` spans would put every model turn and
tool call in the trace twice. ADK has no switch to turn them off, and every ADK module binds
the same tracer object at import, so setting ``tracing.tracer`` alone is not enough.

Instead a proxy replaces that object everywhere it is held. It hands out no-op spans only while
a handler run is being iterated (see :func:`suppressed`), so ADK use outside the handler keeps
its spans. The proxy stays installed once added and is a pass-through whenever the flag is off.

ponytail: proven on google-adk 2.9.2. If a later ADK builds its tracer some other way, spans
reappear (the tests catch it); nothing breaks.
"""

from __future__ import annotations

import contextvars
import sys
from collections.abc import AsyncIterator
from typing import Any

from opentelemetry import trace

_SUPPRESS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ld_adk_suppress_spans", default=False
)


class _GatedTracer(trace.Tracer):
    """Delegates to the original ADK tracer, or to a no-op tracer while suppressing."""

    def __init__(self, original: Any) -> None:
        self.original = original
        self._noop = trace.NoOpTracer()

    def _current(self) -> Any:
        return self._noop if _SUPPRESS.get() else self.original

    def start_span(self, *args: Any, **kwargs: Any) -> Any:
        return self._current().start_span(*args, **kwargs)

    def start_as_current_span(self, *args: Any, **kwargs: Any) -> Any:
        return self._current().start_as_current_span(*args, **kwargs)


def _install() -> None:
    try:
        from google.adk.telemetry import tracing
    except ImportError:  # google-adk absent or too old: nothing to suppress
        return
    original = getattr(tracing, "tracer", None)
    if original is None or isinstance(original, _GatedTracer):
        return
    proxy = _GatedTracer(original)
    for name, module in list(sys.modules.items()):
        if not name.startswith("google.adk") or module is None:
            continue
        for attr, value in list(vars(module).items()):
            if value is original:
                setattr(module, attr, proxy)


async def suppressed(events: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Yields *events* with ADK's spans off while each step runs, not while the caller holds an event."""
    _install()
    iterator = events.__aiter__()
    try:
        while True:
            token = _SUPPRESS.set(True)
            try:
                event = await iterator.__anext__()
            except StopAsyncIteration:
                return
            finally:
                _SUPPRESS.reset(token)
            yield event
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            token = _SUPPRESS.set(True)
            try:
                await close()
            finally:
                _SUPPRESS.reset(token)
