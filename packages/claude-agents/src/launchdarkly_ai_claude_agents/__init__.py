"""LaunchDarkly AI SDK - integration for Claude agents.

See https://launchdarkly.com/docs for usage.
"""

from launchdarkly_ai_server import register_ai_sdk_package

from . import native_graph  # noqa: F401
from ._version import PACKAGE_NAME, __version__
from .builtins import (
    ClaudeBash,
    ClaudeEdit,
    ClaudeGlob,
    ClaudeGrep,
    ClaudeNotebookEdit,
    ClaudeRead,
    ClaudeTodoWrite,
    ClaudeWebFetch,
    ClaudeWebSearch,
    ClaudeWrite,
)
from .code_defined import resolve_claude_agent_options
from .graph import claude_graph
from .handler import (
    claude_agents,
    create_claude_agents_handler,
)
from .native_graph import ClaudeNativeGraphOptions, to_claude_agents
from .skills import create_claude_agents_skills_handler

__all__ = [
    "ClaudeBash",
    "ClaudeEdit",
    "ClaudeGlob",
    "ClaudeGrep",
    "ClaudeNativeGraphOptions",
    "ClaudeNotebookEdit",
    "ClaudeRead",
    "ClaudeTodoWrite",
    "ClaudeWebFetch",
    "ClaudeWebSearch",
    "ClaudeWrite",
    "claude_agents",
    "claude_graph",
    "create_claude_agents_handler",
    "create_claude_agents_skills_handler",
    "resolve_claude_agent_options",
    "to_claude_agents",
]

register_ai_sdk_package(PACKAGE_NAME, __version__)
