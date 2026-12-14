"""
Shadow requests (deprecated).

Shadow requests are core: ``config().invoke()`` and ``config().stream()`` run the
shadows of the matched rule or fallthrough, ``config(..., skip_shadows=True)`` returns
them as ``shadow_tasks``, and ``run_shadow``, ``ShadowTask`` and ``ShadowResult`` are
exported from ``launchdarkly_ai_server``. The names here delegate to core, warn with a
``DeprecationWarning``, and will be removed in the next major release. Importing
``ShadowTask`` or ``ShadowResult`` from here warns too and gives the root class.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import TYPE_CHECKING, Any

from .. import types as _types
from ..client import ConfigInstance
from ..shadows import _check_timeout
from ..shadows import run_shadow as _core_run_shadow
from ..types import (
    LDContext,
    NativeTool,
    ProviderHandler,
    ProviderResponse,
    StreamEvent,
)

if TYPE_CHECKING:
    # Resolved by __getattr__ at run time, so that importing them warns.
    from ..types import ShadowResult, ShadowTask

__all__ = ["ShadowResult", "ShadowTask", "run_shadow", "shadow_config"]

logger = logging.getLogger("launchdarkly_ai_server.experimental.shadow_requests")


def _deprecated(name: str, replacement: str) -> None:
    warnings.warn(
        f"launchdarkly_ai_server.experimental.shadow_requests.{name} is deprecated "
        f"and will be removed in the next major release. {replacement}",
        DeprecationWarning,
        stacklevel=3,
    )


_MOVED_TYPES = ("ShadowResult", "ShadowTask")


if not TYPE_CHECKING:
    # Hidden from type checkers, which would otherwise accept any attribute name.

    def __getattr__(name: str) -> Any:
        """Warns on access to ``ShadowTask`` and ``ShadowResult`` and returns the
        root class, so ``shadow_requests.ShadowTask is launchdarkly_ai_server.ShadowTask``."""
        if name in _MOVED_TYPES:
            _deprecated(name, f"Import {name} from launchdarkly_ai_server.")
            return getattr(_types, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def shadow_config(
    *,
    key: str,
    handler: ProviderHandler | list[ProviderHandler] | None = None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
    registry: Any = None,
    skip_judges: bool = False,
    shadow_timeout_s: float = 30.0,
    on_task: Callable[[ShadowTask], None] | None = None,
) -> ConfigInstance:
    """
    Deprecated: use ``config()``, which runs shadows itself.

    Without *on_task* this is ``config()``. With *on_task*, it is
    ``config(..., skip_shadows=True)`` that hands each ``shadow_tasks`` entry to
    *on_task*. *shadow_timeout_s* is the deprecated name of ``config()``'s
    ``shadow_timeout_seconds`` and is passed on as that.
    """
    _deprecated(
        "shadow_config",
        "Use launchdarkly_ai_server.config(), which runs shadows itself, and "
        "skip_shadows=True in place of on_task.",
    )
    _check_timeout(shadow_timeout_s, "shadow_timeout_s")
    return _ShadowConfigInstance(
        key=key,
        handler=handler,
        tool_handlers=tool_handlers,
        registry=registry,
        skip_judges=skip_judges,
        skip_shadows=on_task is not None,
        shadow_timeout_seconds=shadow_timeout_s,
        on_task=on_task,
    )


async def run_shadow(task: ShadowTask, handlers: list[ProviderHandler]) -> ShadowResult:
    """Deprecated: use ``launchdarkly_ai_server.run_shadow``."""
    _deprecated("run_shadow", "Use launchdarkly_ai_server.run_shadow().")
    return await _core_run_shadow(task, handlers)


class _ShadowConfigInstance(ConfigInstance):
    """``config()``'s instance, reporting usage as ``config()`` does, that hands
    shadow tasks to *on_task* instead of returning them."""

    def __init__(
        self,
        *,
        on_task: Callable[[ShadowTask], None] | None,
        **config_args: Any,
    ) -> None:
        super().__init__(**config_args)
        self._on_task = on_task

    async def _invoke(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> ProviderResponse[Any]:
        response = await super()._invoke(user_input, context, variables, history)
        self._hand_over(response.shadow_tasks)
        response.shadow_tasks = None
        return response

    async def _judge_stream(
        self,
        sink: dict[str, Any],
        done: dict[str, Any],
        user_input: str | None,
        context: LDContext,
    ) -> dict[str, Any]:
        judge_results = await super()._judge_stream(sink, done, user_input, context)
        self._hand_over(sink.pop("shadow_tasks", None))
        return judge_results

    async def _stream_events(
        self,
        user_input: str | None,
        context: LDContext,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        async for event in super()._stream_events(
            user_input, context, variables, history
        ):
            if event.get("type") == "done":
                event.pop("shadow_tasks", None)
            yield event

    def _hand_over(self, tasks: list[ShadowTask] | None) -> None:
        if self._on_task is None:
            return
        for task in tasks or []:
            try:
                self._on_task(task)
            except Exception:
                logger.warning(
                    "The shadow requests on_task callback failed", exc_info=True
                )
