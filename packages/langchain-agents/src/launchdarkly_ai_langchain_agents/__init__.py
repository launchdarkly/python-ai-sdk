"""LaunchDarkly AI SDK - integration for LangChain agents.

See https://launchdarkly.com/docs for usage.
"""

from launchdarkly_ai_server import register_ai_sdk_package

from ._version import PACKAGE_NAME, __version__
from .code_defined import LangChainResolvedPrompt, resolve_langchain_prompt
from .graph import langchain_graph
from .handler import create_langchain_agents_handler, langchain_agents
from .native_graph import LangChainNativeGraphOptions, to_lang_graph

__all__ = [
    "LangChainNativeGraphOptions",
    "LangChainResolvedPrompt",
    "create_langchain_agents_handler",
    "langchain_agents",
    "langchain_graph",
    "resolve_langchain_prompt",
    "to_lang_graph",
]

register_ai_sdk_package(PACKAGE_NAME, __version__)
