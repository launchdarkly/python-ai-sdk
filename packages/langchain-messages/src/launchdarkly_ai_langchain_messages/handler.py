from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from launchdarkly_ai_server import (
    AiConfigRep,
    LDContext,
    NativeTool,
    ProviderHandler,
    SpanMessage,
    SpanMessagePart,
    SpanUsage,
    _config,
    _create_handler,
    _report_spent_usage,
    compose_history,
    create_run_usage,
    end_span_once,
    end_unfinished_spans,
    image_block_to_url,
    is_content_blocks,
    is_function_tool,
    lang_chain_content_text,
    lang_chain_finish_reasons,
    lang_chain_span_messages,
    lang_chain_span_usage,
    number_or_zero,
    parse_template,
    report_usage,
    set_input_content_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    tool_result_string,
    validate_max_retries,
)
from launchdarkly_ai_server.agui import TurnEmitter
from launchdarkly_ai_server.lifecycle import effective_capture_content
from launchdarkly_ai_server.parameter_forwarding import select_forwarded_parameters
from launchdarkly_ai_server.utils import bedrock_model_id, model_parameters

from ._version import PACKAGE_NAME, __version__
from .spans import (
    fail_span,
    finish_model_span,
    finish_root_span,
    mark_ok,
    parent_context_of,
    start_model_span,
    start_root_span,
    start_tool_span,
    succeed_span,
    to_tool_definitions,
)

#: Handler-owned, per model class. The handler always sets the model itself, and each
#: class exposes that one constructor field under two names (the field and its alias), so a
#: config value for either must never be forwarded: it would collide with the model the
#: handler resolves, or override it. ``ChatGoogleGenerativeAI`` has no alias for it.
_CHAT_OPENAI_OWNED_KEYS = frozenset({"model", "model_name"})
_CHAT_ANTHROPIC_OWNED_KEYS = frozenset({"model", "model_name"})
_CHAT_BEDROCK_CONVERSE_OWNED_KEYS = frozenset({"model", "model_id"})
_CHAT_GOOGLE_GENERATIVE_AI_OWNED_KEYS = frozenset({"model"})

#: LangChain's own runtime fields, shared by every chat model class: caching, callbacks, rate
#: limiting, tracing tags and metadata, streaming mode, message format, and token counting. They
#: configure how LangChain runs the model in this process, not the model request, and several are
#: objects or callables a config cannot express. Never forwarded.
_LANGCHAIN_RUNTIME_KEYS = frozenset(
    {
        "cache",
        "callbacks",
        "custom_get_token_ids",
        "disable_streaming",
        "metadata",
        "name",
        "output_version",
        "profile",
        "rate_limiter",
        "streaming",
        "tags",
        "verbose",
    }
)

#: Every key ``ChatOpenAI`` accepts (field names plus pydantic aliases), classified by hand into
#: exactly one of: forwarded (below), handler-owned (``model``, always overwritten by the
#: resolved model name, see ``_model_constructor_kwargs``), or excluded (below).
#: ``TestChatOpenAIAcceptsExactlyTheseKeys`` in this package's tests asserts this classification
#: stays exhaustive as the SDK's own pydantic model changes.
#:
#: This is the cross-SDK list for LangChain ChatOpenAI.
#: ``reasoning_effort`` and ``seed`` are marked not supported in TypeScript there: the JS
#: ``ChatOpenAI`` takes them only as per-call options, while this handler sets them on the
#: constructor, which has a field for each. ``reasoning_effort`` is the Chat Completions field and
#: does not switch ``ChatOpenAI`` to the Responses API the way ``reasoning`` does.
_CHAT_OPENAI_FORWARDED_KEYS = frozenset(
    {
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "max_completion_tokens",
        "max_tokens",
        "n",
        "presence_penalty",
        "reasoning_effort",
        "seed",
        "service_tier",
        "stop",
        "stop_sequences",
        "temperature",
        "top_logprobs",
        "top_p",
        "verbosity",
    }
)

#: Forwarded keys whose value must be an object. A config value of any other type is malformed
#: and dropped rather than passed to ``ChatOpenAI``.
_CHAT_OPENAI_MAPPING_KEYS = frozenset({"logit_bias"})

#: Accepted by ``ChatOpenAI`` but never forwarded, and why:
#: * ``api_key``, ``openai_api_key``, ``organization``, ``openai_organization``: credentials.
#: * ``base_url``, ``openai_api_base``, ``openai_proxy``: where requests go.
#: * ``client``, ``async_client``, ``root_client``, ``root_async_client``, ``http_client``,
#:   ``http_async_client``, ``http_socket_options``: raw HTTP client objects/settings.
#: * ``default_headers``, ``default_query``, ``extra_body``, ``model_kwargs``: raw request
#:   injection. ``model_kwargs`` is merged straight into the request payload, so it would carry
#:   ``extra_headers``/``extra_query`` or any other excluded key past this list.
#: * ``max_retries``, ``request_timeout``, ``timeout``, ``stream_chunk_timeout``: retries and
#:   timeouts.
#: * ``use_responses_api``, ``use_previous_response_id``, ``include``, ``reasoning``,
#:   ``truncation``, ``context_management``: API-shape switch. Each one makes ``ChatOpenAI`` call
#:   the Responses API instead of Chat Completions, which changes the API and response shape the
#:   handler gets back. ``truncation``, ``context_management`` and ``use_previous_response_id``
#:   also lean on server-side conversation state.
#: * ``store``, ``prompt_cache_options``: data retention. They decide whether the request is kept
#:   on the server, and how long its prompt cache lives.
#: * ``prompt_cache_key``: on the cross-SDK list, marked not supported in Python, because
#:   ``ChatOpenAI`` has no such constructor field (it takes it only per call). It is not in the set
#:   below because ``ChatOpenAI`` does not accept it at all, which the drift test requires of every
#:   listed key.
#: * ``stream_usage``, ``include_response_headers``, ``disabled_params``, ``tiktoken_model_name``:
#:   runtime wiring. They change what the handler gets back and how usage is reported to it.
#: * Everything in :data:`_LANGCHAIN_RUNTIME_KEYS`.
#:
#: Named for the drift test and for review, not read at runtime: the forwarded list above already
#: leaves these out, so nothing needs to subtract them again.
_CHAT_OPENAI_EXCLUDED_KEYS = _LANGCHAIN_RUNTIME_KEYS | {
    "api_key",
    "openai_api_key",
    "organization",
    "openai_organization",
    "base_url",
    "openai_api_base",
    "openai_proxy",
    "client",
    "async_client",
    "root_client",
    "root_async_client",
    "http_client",
    "http_async_client",
    "http_socket_options",
    "default_headers",
    "default_query",
    "extra_body",
    "model_kwargs",
    "max_retries",
    "request_timeout",
    "timeout",
    "stream_chunk_timeout",
    "stream_usage",
    "include_response_headers",
    "disabled_params",
    "tiktoken_model_name",
    "use_responses_api",
    "use_previous_response_id",
    "include",
    "reasoning",
    "truncation",
    "context_management",
    "store",
    "prompt_cache_options",
}

#: Every key ``ChatAnthropic`` accepts (field names plus pydantic aliases), classified the same way
#: as :data:`_CHAT_OPENAI_FORWARDED_KEYS`. ``TestChatAnthropicAcceptsExactlyTheseKeys`` in this
#: package's tests asserts this classification stays exhaustive.
#:
#: This is the cross-SDK list for LangChain ChatAnthropic.
#: ``max_tokens_to_sample`` is renamed to ``max_tokens`` before this list applies, and a
#: ``max_tokens`` the config also set wins. ``stop`` is renamed to ``stop_sequences`` the same way, and
#: a ``stop_sequences`` the config also set wins (see :data:`_CHAT_ANTHROPIC_RENAMES`).
#: ``output_config`` keeps only its ``effort`` (see :func:`_rebuild_anthropic_output_config`).
_CHAT_ANTHROPIC_FORWARDED_KEYS = frozenset(
    {
        "betas",
        "effort",
        "max_tokens",
        "max_tokens_to_sample",
        "output_config",
        "stop",
        "stop_sequences",
        "temperature",
        "thinking",
        "top_k",
        "top_p",
    }
)

#: Forwarded keys whose value must be an object. A config value of any other type is malformed
#: and dropped rather than passed to ``ChatAnthropic``.
_CHAT_ANTHROPIC_MAPPING_KEYS = frozenset({"output_config", "thinking"})

#: Alias to the name it is renamed to before forwarding. ``ChatAnthropic`` takes both spellings
#: of the one field, so passing both would leave which one wins to pydantic.
_CHAT_ANTHROPIC_RENAMES = {
    "max_tokens_to_sample": "max_tokens",
    "stop": "stop_sequences",
}

#: The ``thinking`` variants the Anthropic Messages API takes, each mapped to its required and
#: optional sub-keys. ``ChatAnthropic`` sends ``thinking`` as written, so one with no ``type``, an
#: unknown ``type``, or an ``enabled`` type without ``budget_tokens`` is dropped rather than sent
#: for the API to reject, and other sub-keys are removed. The same shapes as the Claude Messages
#: handler's.
_ANTHROPIC_THINKING_SHAPES: Mapping[str, tuple[frozenset[str], frozenset[str]]] = {
    "enabled": (frozenset({"budget_tokens"}), frozenset({"display"})),
    "adaptive": (frozenset(), frozenset({"display"})),
    "disabled": (frozenset(), frozenset()),
}


def _rebuild_anthropic_thinking(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Rebuilds a forwarded ``thinking`` from :data:`_ANTHROPIC_THINKING_SHAPES`, or drops it."""
    if "thinking" not in kwargs:
        return kwargs
    thinking = kwargs.pop("thinking")
    kind = thinking.get("type")
    if not isinstance(kind, str) or kind not in _ANTHROPIC_THINKING_SHAPES:
        return kwargs
    required, optional = _ANTHROPIC_THINKING_SHAPES[kind]
    if any(thinking.get(key) is None for key in required):
        return kwargs
    kwargs["thinking"] = {
        "type": kind,
        **{
            k: thinking[k]
            for k in sorted(required | optional)
            if thinking.get(k) is not None
        },
    }
    return kwargs


def _rebuild_anthropic_output_config(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keeps only ``effort`` of a forwarded ``output_config``, and drops an ``output_config``
    whose ``effort`` is missing or not a string.

    ``output_config.format`` is Anthropic's structured-output schema. The handler owns structured
    output through the config's ``outputFormat`` (``with_structured_output``), and ``ChatAnthropic``
    sends a constructor ``output_config`` on every request, so a ``format`` here would make the
    reply follow a second, possibly different, schema. It is always removed, as is any other
    sub-key. The same rule as the Claude Messages handler's.
    """
    if "output_config" in kwargs:
        effort = kwargs.pop("output_config").get("effort")
        if isinstance(effort, str):
            kwargs["output_config"] = {"effort": effort}
    return kwargs


def _rebuild_gemini_parameters(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Applies the Gemini table's value rules to forwarded ``ChatGoogleGenerativeAI`` kwargs.

    ``thinking_level`` is kept only when it is one of :data:`_GEMINI_THINKING_LEVELS`, ignoring
    case, and is sent in lower case. ``thinking_budget`` is kept only as a whole number, and is
    dropped when a ``thinking_level`` is kept, since the Gemini API rejects a request that sets
    both. ``media_resolution`` is kept only when it is one of :data:`_GEMINI_MEDIA_RESOLUTIONS`,
    ignoring case, and is sent in upper case.
    """
    level = kwargs.pop("thinking_level", None)
    if isinstance(level, str) and level.lower() in _GEMINI_THINKING_LEVELS:
        kwargs["thinking_level"] = level.lower()
        kwargs.pop("thinking_budget", None)
    if "thinking_budget" in kwargs:
        budget = kwargs["thinking_budget"]
        if isinstance(budget, bool) or not isinstance(budget, int):
            del kwargs["thinking_budget"]
    resolution = kwargs.pop("media_resolution", None)
    if isinstance(resolution, str) and resolution.upper() in _GEMINI_MEDIA_RESOLUTIONS:
        kwargs["media_resolution"] = resolution.upper()
    return kwargs


def _gemini_api_key_kwargs() -> dict[str, Any]:
    """The Gemini API key, read from the environment only, never from ``model.parameters``.

    ``GOOGLE_API_KEY`` is used when it is set and not empty, and ``ChatGoogleGenerativeAI`` reads
    it itself. Otherwise ``GEMINI_API_KEY`` is passed to the class explicitly: the class falls back
    to it only when ``GOOGLE_API_KEY`` is absent, and takes an empty ``GOOGLE_API_KEY`` over it.
    With neither set the run fails here, before any request is sent.
    """
    if os.environ.get("GOOGLE_API_KEY"):
        return {}
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        return {"google_api_key": gemini_key}
    raise ValueError(
        "Using Gemini models requires an API key. Set GOOGLE_API_KEY or GEMINI_API_KEY."
    )


#: Accepted by ``ChatAnthropic`` but never forwarded, and why:
#: * ``anthropic_api_key``, ``api_key``: credentials (field plus alias).
#: * ``anthropic_api_url``, ``base_url``, ``anthropic_proxy``: where requests go.
#: * ``inference_geo``: the region inference runs in, which decides where data is processed.
#: * ``context_management``: server-side state. It has the server clear or compact earlier
#:   context.
#: * ``default_headers``, ``model_kwargs``: raw request injection. ``model_kwargs`` is merged
#:   straight into the request, so it would carry any excluded key past this list.
#: * ``mcp_servers``: attaches remote MCP servers, which then receive the conversation.
#: * ``reuse_last_container``: reuses server-side container state from an earlier request, not
#:   a model setting.
#: * ``container``: the server-side code execution container a request runs in or reuses, and
#:   the skills loaded into it. Server-side state, as Claude Messages ``container`` is.
#: * ``reasoning_effort``: the field ``effort`` is an alias of. The setting is forwarded under
#:   the cross-SDK name ``effort``; this spelling is not on the list.
#: * ``user_profile_id``: attribution. It names the party a request is made on behalf of, and
#:   switches ``ChatAnthropic`` to the beta client with the ``user-profiles`` beta.
#: * ``default_request_timeout``, ``timeout``, ``max_retries``: timeouts and retries.
#: * ``stream_usage``: how usage is reported back to the handler.
#: * Everything in :data:`_LANGCHAIN_RUNTIME_KEYS`.
#:
#: Named for the drift test and for review, not read at runtime.
_CHAT_ANTHROPIC_EXCLUDED_KEYS = _LANGCHAIN_RUNTIME_KEYS | {
    "anthropic_api_key",
    "api_key",
    "anthropic_api_url",
    "base_url",
    "anthropic_proxy",
    "inference_geo",
    "context_management",
    "default_headers",
    "model_kwargs",
    "mcp_servers",
    "reuse_last_container",
    "container",
    "reasoning_effort",
    "user_profile_id",
    "default_request_timeout",
    "timeout",
    "max_retries",
    "stream_usage",
}

#: Every key ``ChatBedrockConverse`` accepts (field names plus pydantic aliases), classified the
#: same way as :data:`_CHAT_OPENAI_FORWARDED_KEYS`. ``langchain-aws`` is not a dependency of this
#: package (Bedrock support is opt-in, see ``_make_default_chat_model``), so
#: ``TestChatBedrockConverseAcceptsExactlyTheseKeys`` in this package's tests skips itself when it
#: is not installed rather than asserting nothing.
#:
#: This is the cross-SDK list for LangChain ChatBedrockConverse.
#: ``reasoning_effort``, ``stop`` and ``stop_sequences`` are marked not supported in TypeScript
#: there: the JS ``ChatBedrockConverse`` takes stop sequences only as a per-call option and has no
#: reasoning effort field, while this class has constructor fields for both. ``stop`` is renamed to
#: ``stop_sequences`` before this list applies, and a ``stop_sequences`` the config also set wins
#: (see :data:`_CHAT_BEDROCK_CONVERSE_RENAMES`).
_CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS = frozenset(
    {
        "max_tokens",
        "performance_config",
        "reasoning_effort",
        "service_tier",
        "stop",
        "stop_sequences",
        "temperature",
        "top_p",
    }
)

#: Forwarded keys whose value must be an object. A config value of any other type is malformed
#: and dropped rather than passed to ``ChatBedrockConverse``.
_CHAT_BEDROCK_CONVERSE_MAPPING_KEYS = frozenset({"performance_config"})

#: Alias to the name it is renamed to before forwarding. ``stop`` is the pydantic alias of
#: ``stop_sequences``, and ``ChatBedrockConverse`` rejects a call that passes both spellings.
_CHAT_BEDROCK_CONVERSE_RENAMES = {"stop": "stop_sequences"}

#: Accepted by ``ChatBedrockConverse`` but never forwarded, and why:
#: * ``bedrock_api_key``, ``api_key``, ``aws_access_key_id``, ``aws_secret_access_key``,
#:   ``aws_session_token``, ``credentials_profile_name``: credentials.
#: * ``endpoint_url``, ``base_url``, ``region_name``: where requests go, and the region, which
#:   decides where data is processed.
#: * ``client``, ``bedrock_client``, ``config``: raw boto3/botocore client objects and config.
#: * ``default_headers``, ``additional_model_request_fields``: raw request injection.
#:   ``additional_model_request_fields`` is passed into the request body unfiltered.
#: * ``max_retries``, ``timeout``: retries and timeouts.
#: * ``base_model_id``, ``base_model``, ``provider``: which model the handler is talking to, the
#:   same identity as ``model_id`` (handler-owned).
#: * ``additional_model_response_field_paths``, ``raw_blocks``, ``supports_tool_choice_values``:
#:   the response shape and tool-calling behaviour the handler relies on.
#: * ``guardrails``, ``guardrail_config``, ``guard_last_turn_only``: safety configuration.
#: * ``request_metadata``: identity and attribution. It tags the request for whoever reads the
#:   invocation logs.
#: * ``system``: prompt content beyond instructions. It adds system prompt blocks on top of the
#:   config's own instructions.
#: * ``output_config``: API-shape switch. Its only use is Bedrock's JSON schema output format, the
#:   structured output the handler owns through the config's ``outputFormat``. Set on the
#:   constructor, it is sent on every request, including the forced tool call the handler's
#:   ``with_structured_output`` makes, so the two would constrain the reply at once.
#: * Everything in :data:`_LANGCHAIN_RUNTIME_KEYS`.
#:
#: Named for the drift test and for review, not read at runtime.
_CHAT_BEDROCK_CONVERSE_EXCLUDED_KEYS = _LANGCHAIN_RUNTIME_KEYS | {
    "bedrock_api_key",
    "api_key",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "credentials_profile_name",
    "endpoint_url",
    "base_url",
    "region_name",
    "client",
    "bedrock_client",
    "config",
    "default_headers",
    "additional_model_request_fields",
    "max_retries",
    "timeout",
    "base_model_id",
    "base_model",
    "provider",
    "additional_model_response_field_paths",
    "raw_blocks",
    "supports_tool_choice_values",
    "guardrails",
    "guardrail_config",
    "guard_last_turn_only",
    "request_metadata",
    "system",
    "output_config",
}

#: Every key ``ChatGoogleGenerativeAI`` accepts (field names plus pydantic aliases), classified the
#: same way as :data:`_CHAT_OPENAI_FORWARDED_KEYS`. ``langchain-google-genai`` is not a dependency
#: of this package (Gemini support is opt-in, see ``_make_default_chat_model``), so
#: ``TestChatGoogleGenerativeAIAcceptsExactlyTheseKeys`` in this package's tests skips itself when
#: it is not installed rather than asserting nothing.
#:
#: This is the cross-SDK list for LangChain ChatGoogleGenerativeAI, and
#: ``LANGCHAIN_CHAT_GOOGLE_GENERATIVE_AI`` in ``tests/forwarding_spec.py`` holds the same keys.
#: Two keys are another spelling of a listed key and are renamed before this list applies, with
#: the listed key winning when the config also set it (see
#: :data:`_CHAT_GOOGLE_GENERATIVE_AI_RENAMES`): ``max_tokens`` becomes ``max_output_tokens`` and
#: ``stop`` becomes ``stop_sequences``. ``thinking_level``, ``thinking_budget`` and
#: ``media_resolution`` are then checked by :func:`_rebuild_gemini_parameters`.
_CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS = frozenset(
    {
        "frequency_penalty",
        "max_output_tokens",
        "max_tokens",
        "media_resolution",
        "presence_penalty",
        "seed",
        "stop",
        "stop_sequences",
        "temperature",
        "thinking_budget",
        "thinking_level",
        "top_k",
        "top_p",
    }
)

#: Other spelling to the table key it is renamed to before forwarding. Each pair is the field and
#: alias of one ``ChatGoogleGenerativeAI`` field, so passing both would leave which one wins to
#: pydantic. ``stop_sequences`` wins over ``stop`` here, as on every other route.
_CHAT_GOOGLE_GENERATIVE_AI_RENAMES = {
    "max_tokens": "max_output_tokens",
    "stop": "stop_sequences",
}

#: The ``thinking_level`` values Gemini takes, compared ignoring case and sent in lower case,
#: which is the spelling of ``reasoning_effort``, the Python class's field for it.
_GEMINI_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high", "xhigh"})

#: The ``media_resolution`` values Gemini takes, compared ignoring case and sent in upper case.
_GEMINI_MEDIA_RESOLUTIONS = frozenset(
    {"MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH"}
)

#: The model a Gemini config with an empty ``model.name`` runs on, in every SDK.
_GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"

#: Accepted by ``ChatGoogleGenerativeAI`` but never forwarded, and why:
#: * ``google_api_key``, ``api_key``, ``credentials``: credentials (field plus alias, and the
#:   Google auth credentials object).
#: * ``base_url``, ``client_options``, ``api_version``: where requests go.
#: * ``vertexai``, ``project``, ``location``: which backend and Google Cloud project serve the
#:   request, and the region, which decides where data is processed.
#: * ``client``, ``client_args``: raw genai client objects and HTTP client settings.
#: * ``additional_headers``, ``default_metadata``, ``default_metadata_input``, ``model_kwargs``:
#:   raw request injection. ``model_kwargs`` is merged into the request, so it would carry any
#:   excluded key past this list.
#: * ``max_retries``, ``retries``, ``timeout``, ``request_timeout``: retries and timeouts.
#: * ``response_mime_type``, ``response_schema``: API-shape switch. They are Gemini's
#:   structured-output settings, and the handler owns structured output through the config's
#:   ``outputFormat`` (``with_structured_output``). Set on the constructor, they would apply to
#:   every request and constrain the reply a second time.
#: * ``response_modalities``, ``image_config``: API-shape switch. They ask for image or audio
#:   output, which the handler does not read.
#: * ``n``, ``candidate_count``: response shape. The handler reads one reply, so extra candidates
#:   are billed output the handler never returns.
#: * ``reasoning_effort``: the Python field behind ``thinking_level``. The cross-SDK table names
#:   only ``thinking_level``, which is forwarded under its own name, so the field name is dropped.
#: * ``include_thoughts``, ``thinking_config``: response shape. ``include_thoughts`` puts the
#:   model's thought summaries into the reply content the handler returns, and ``thinking_config``
#:   is the raw form that can carry it. The flat ``thinking_budget`` and ``thinking_level`` above
#:   cover the model settings it holds.
#: * ``convert_system_message_to_human``: runtime wiring. It changes how the handler's own messages
#:   are mapped onto the request.
#: * ``safety_settings``: safety configuration.
#: * ``labels``: identity and attribution. They tag the request in Google Cloud billing reports.
#: * ``cached_content``: server-side state. It points the request at context cached on the server.
#: * Everything in :data:`_LANGCHAIN_RUNTIME_KEYS`.
#:
#: Named for the drift test and for review, not read at runtime.
_CHAT_GOOGLE_GENERATIVE_AI_EXCLUDED_KEYS = _LANGCHAIN_RUNTIME_KEYS | {
    "google_api_key",
    "api_key",
    "credentials",
    "base_url",
    "client_options",
    "api_version",
    "vertexai",
    "project",
    "location",
    "client",
    "client_args",
    "additional_headers",
    "default_metadata",
    "default_metadata_input",
    "model_kwargs",
    "max_retries",
    "retries",
    "timeout",
    "request_timeout",
    "response_mime_type",
    "response_schema",
    "response_modalities",
    "image_config",
    "n",
    "candidate_count",
    "reasoning_effort",
    "include_thoughts",
    "thinking_config",
    "convert_system_message_to_human",
    "safety_settings",
    "labels",
    "cached_content",
}


def _build_tools(
    config_tools: dict[str, Any], tool_handlers: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {}),
            },
        }
        for name, tool in config_tools.items()
        # Only a config tool with a function handler is offered: a missing handler or a
        # NativeTool never reaches the model.
        if is_function_tool(tool_handlers.get(name), name)
    ]


def _to_langchain_content(content: Any) -> Any:
    """Maps LD-canonical content blocks to LangChain multimodal content parts.
    String content passes through so text-only callers keep plain strings."""
    if not is_content_blocks(content):
        return content if content is not None else ""

    parts: list[dict[str, Any]] = []
    for block in content:
        if block.get("type") == "text":
            parts.append({"type": "text", "text": block.get("text", "")})
        elif block.get("type") == "image":
            parts.append(
                {"type": "image_url", "image_url": {"url": image_block_to_url(block)}}
            )
    return parts


def _build_messages(
    config: AiConfigRep,
    user_input: str,
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
) -> list[Any]:
    """Builds a list of LangChain message objects."""
    import importlib

    msgs_mod = importlib.import_module("langchain_core.messages")
    SystemMessage = msgs_mod.SystemMessage
    HumanMessage = msgs_mod.HumanMessage
    AIMessage = msgs_mod.AIMessage

    messages: list[Any] = []
    config_messages: list[dict[str, Any]] = []

    if config.get("messages"):
        system_msgs = [m for m in config["messages"] if m.get("role") == "system"]
        conv_msgs = [m for m in config["messages"] if m.get("role") != "system"]
        if system_msgs:
            messages.append(
                SystemMessage(
                    parse_template(
                        "\n".join(m["content"] for m in system_msgs), variables
                    )
                )
            )
        for msg in conv_msgs:
            content = msg.get("content", "")
            if isinstance(content, str):
                content = parse_template(content, variables)
            if msg.get("role") in ("user", "assistant"):
                config_messages.append({"role": msg["role"], "content": content})
    elif config.get("instructions"):
        messages.append(
            SystemMessage(parse_template(config["instructions"], variables))
        )

    def append_turn(turn: dict[str, Any]) -> None:
        content = _to_langchain_content(turn.get("content"))
        if turn.get("role") == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))

    if history:
        for turn in compose_history(
            history=history, user_input=user_input, config_messages=config_messages
        ):
            append_turn(turn)
        return messages

    for turn in config_messages:
        append_turn(turn)

    # Preserve the no-history behaviour: an empty input still produces a human
    # message when the config carries no trailing user turn, so an empty history
    # array stays identical to omitting history entirely.
    last_non_system = next(
        (m for m in reversed(messages) if getattr(m, "type", "") != "system"), None
    )
    if getattr(last_non_system, "type", "") != "human":
        messages.append(HumanMessage(user_input or ""))
    return messages


def _merge_stream_chunk(gathered: Any, chunk: Any) -> Any:
    """Fold one streamed chunk into the turn the way LangChain does.

    ``AIMessageChunk.tool_calls`` is parsed from that chunk alone. Keeping only
    the last chunk drops every earlier parallel call and every argument slice
    that chunk did not repeat. Addition merges chunks by index.
    """
    if gathered is None:
        return chunk
    try:
        return gathered + chunk
    except TypeError:
        return chunk


def _assistant_output_messages(
    content: Any, tool_calls: list[Any] | None
) -> list[SpanMessage]:
    """One assistant reply as a canonical output message, tool calls included.

    Built as a duck-typed stand-in rather than a real ``AIMessage``, matching the TypeScript
    handler's ``assistantOutput``: :func:`lang_chain_span_messages` only reads ``_get_type()``,
    ``content`` and ``tool_calls``, so constructing a real message here would be extra ceremony for
    fields nothing downstream reads.
    """
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    msg._get_type = lambda: "ai"
    _, messages = lang_chain_span_messages([msg])
    return messages


def _with_get_type(msg: Any) -> Any:
    """Adapts one LangChain message to the interface the client's ``lang_chain_span_messages``
    narrows on.

    Works around a version-skew bug in the shared client helper rather than fixing it there:
    ``lang_chain_span_messages`` reads a message's role off ``_get_type()``, which older LangChain
    releases exposed as the canonical accessor. The ``langchain-core`` release this package
    actually depends on replaced it with a plain ``type`` field and dropped the method entirely, so
    every real ``SystemMessage``/``HumanMessage``/``AIMessage`` reaching the client helper
    unmodified is misclassified as role ``user`` with no error raised: ``getattr(raw,
    '_get_type', None)`` returns ``None`` for a missing attribute rather than raising, and the
    caller has no way to tell "the method is absent" from "this message really has no type".
    Reported in this package's TELEMETRY-CONTRACT.md report rather than patched in
    ``packages/client``, which is out of scope for this change.
    """
    if callable(getattr(msg, "_get_type", None)):
        return msg
    msg_type = getattr(msg, "type", None)
    shim = SimpleNamespace(
        content=getattr(msg, "content", None),
        tool_calls=getattr(msg, "tool_calls", None),
        tool_call_id=getattr(msg, "tool_call_id", None),
    )
    shim._get_type = lambda: msg_type
    return shim


def _span_messages(messages: list[Any]) -> tuple[str | None, list[SpanMessage]]:
    """``lang_chain_span_messages``, after adapting each message. See :func:`_with_get_type`."""
    return lang_chain_span_messages([_with_get_type(m) for m in messages])


def _is_coroutine(fn: Any) -> bool:
    return asyncio.iscoroutinefunction(fn)


_MAX_STEPS = 10


def _resolved_model_name(config: AiConfigRep, fallback_name: str = "") -> str:
    """Bedrock ``model.region`` is an inference-profile prefix, prepended once."""
    model = config.get("model") or {}
    name = str(model.get("name") or fallback_name)
    provider = str((config.get("provider") or {}).get("name") or "").lower()
    if provider != "bedrock":
        return name
    return bedrock_model_id(name, model.get("region"))


def _config_for_model_call(config: AiConfigRep) -> AiConfigRep:
    """Shallow copy with a resolved Bedrock model name. Does not mutate *config*."""
    resolved = _resolved_model_name(config)
    model = dict(config.get("model") or {})
    if model.get("name") == resolved:
        return config
    return {**config, "model": {**model, "name": resolved}}


def _model_constructor_kwargs(
    config: AiConfigRep,
    fallback_name: str,
    forwarded_keys: frozenset[str],
    *,
    mapping_keys: frozenset[str] = frozenset(),
    renames: Mapping[str, str] | None = None,
    max_retries: int | None = None,
) -> dict[str, Any]:
    params = model_parameters(config)
    for alias, name in (renames or {}).items():
        if alias in params:
            value = params.pop(alias)
            params.setdefault(name, value)
    parameters = select_forwarded_parameters(
        params, forwarded_keys, mapping_keys=mapping_keys
    )
    parameters["model"] = _resolved_model_name(config, fallback_name)
    # From the handler's options, never from model.parameters, which excludes it above. Set only
    # when given, so an omitted value keeps each chat model's own default.
    if max_retries is not None:
        parameters["max_retries"] = max_retries
    return parameters


def _is_model_factory(llm: Any) -> bool:
    """LangChain models are callable, so ``callable`` is not enough to spot a factory."""
    return callable(llm) and not hasattr(llm, "invoke") and not hasattr(llm, "ainvoke")


def _make_default_chat_model(
    config: AiConfigRep, importlib: Any, max_retries: int | None = None
) -> Any:
    """
    Instantiate the appropriate LangChain chat model based on ``config.provider.name``.
    Falls back to ``ChatOpenAI`` when the provider is not recognised.
    Requires the matching ``langchain-<provider>`` integration package to be installed.
    ``model.parameters`` are filtered to that class's forwarded list first. ``tools`` is never on
    that list, since tools are bound separately from ``config["tools"]``. *max_retries*, when set,
    is passed to whichever class is built.
    """
    provider = ((config.get("provider") or {}).get("name") or "openai").lower()
    if provider == "anthropic":
        try:
            lc_anthropic = importlib.import_module("langchain_anthropic")
        except ImportError as exc:
            raise ImportError(
                "Using Anthropic models requires langchain-anthropic. "
                'Install it with: pip install "launchdarkly-ai-langchain-messages[anthropic]"'
            ) from exc
        return lc_anthropic.ChatAnthropic(
            **_rebuild_anthropic_output_config(
                _rebuild_anthropic_thinking(
                    _model_constructor_kwargs(
                        config,
                        "claude-3-5-sonnet-20241022",
                        _CHAT_ANTHROPIC_FORWARDED_KEYS,
                        mapping_keys=_CHAT_ANTHROPIC_MAPPING_KEYS,
                        renames=_CHAT_ANTHROPIC_RENAMES,
                        max_retries=max_retries,
                    )
                )
            )
        )
    if provider == "bedrock":
        try:
            lc_aws = importlib.import_module("langchain_aws")
        except ImportError as exc:
            raise ImportError(
                "Using Bedrock models requires langchain-aws. "
                'Install it with: pip install "launchdarkly-ai-langchain-messages[aws]"'
            ) from exc
        return lc_aws.ChatBedrockConverse(
            **_model_constructor_kwargs(
                config,
                "",
                _CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS,
                mapping_keys=_CHAT_BEDROCK_CONVERSE_MAPPING_KEYS,
                renames=_CHAT_BEDROCK_CONVERSE_RENAMES,
                max_retries=max_retries,
            )
        )
    if provider == "gemini":
        try:
            lc_google = importlib.import_module("langchain_google_genai")
        except ImportError as exc:
            raise ImportError(
                "Using Gemini models requires langchain-google-genai. "
                'Install it with: pip install "launchdarkly-ai-langchain-messages[google]"'
            ) from exc
        return lc_google.ChatGoogleGenerativeAI(
            **_rebuild_gemini_parameters(
                _model_constructor_kwargs(
                    config,
                    _GEMINI_DEFAULT_MODEL,
                    _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS,
                    renames=_CHAT_GOOGLE_GENERATIVE_AI_RENAMES,
                    # ChatGoogleGenerativeAI's max_retries is the genai client's total attempt
                    # count, first request included, and it reads 0 as "use the Google default".
                    # One more than the retry count keeps max_retries=0 meaning no retries, as it
                    # does for the other classes.
                    max_retries=None if max_retries is None else max_retries + 1,
                )
            ),
            **_gemini_api_key_kwargs(),
        )
    lc_openai = importlib.import_module("langchain_openai")
    return lc_openai.ChatOpenAI(
        **_model_constructor_kwargs(
            config,
            "gpt-4o",
            _CHAT_OPENAI_FORWARDED_KEYS,
            mapping_keys=_CHAT_OPENAI_MAPPING_KEYS,
            max_retries=max_retries,
        )
    )


async def _resolve_base_model(
    config: AiConfigRep, llm: Any, importlib: Any, max_retries: int | None = None
) -> Any:
    invocation = _config_for_model_call(config)
    if llm is None:
        return _make_default_chat_model(invocation, importlib, max_retries)
    if _is_model_factory(llm):
        model = llm(invocation)
        if asyncio.iscoroutine(model):
            return await model
        return model
    return llm


async def _run_structured_turn(
    base_model: Any,
    config: AiConfigRep,
    messages: list[Any],
    output_format: dict[str, Any],
    parent: Any,
    *,
    capture_content: bool,
    run_usage: Any,
) -> Any:
    """Runs one structured-output turn under its own ``chat`` child span. Returns the parsed value.

    Used both for the outputFormat-only path and for the final turn of a tool loop that also has an
    outputFormat, mirroring the TypeScript handler's ``runStructuredTurn``.
    """
    model_span = start_model_span(config, parent)
    # Held so the `finally` below can end it. `except Exception` never sees an asyncio.CancelledError,
    # which is a BaseException, so a timeout or a task.cancel() would otherwise strand this span.
    open_model_span: Any = model_span
    # Everything that touches this span stays inside one guard, the input write included. Serialising
    # conversation content raises on anything that is not JSON-serialisable, and a raise out here
    # would leave the chat span open: this path has no `finally` that could recover it.
    try:
        if capture_content:
            system_instructions, span_messages = _span_messages(messages)
            set_input_content_attributes(
                model_span,
                capture_content,
                system_instructions=system_instructions,
                messages=span_messages,
            )
        structured_model = base_model.with_structured_output(
            output_format, include_raw=True
        )
        result = await structured_model.ainvoke(messages)

        raw: Any = (
            result.get("raw")
            if isinstance(result, dict)
            else getattr(result, "raw", None)
        )
        raw_usage = getattr(raw, "usage_metadata", None) or {}
        # Accumulated before anything that can raise. The provider has already billed this turn, so a
        # later content failure must not report the run as having spent less than it did.
        run_usage.add(lang_chain_span_usage(raw_usage))

        parsed: Any = (
            result.get("parsed")
            if isinstance(result, dict)
            else getattr(result, "parsed", None)
        )
        if capture_content:
            set_output_content_attributes(
                model_span,
                capture_content,
                [
                    SpanMessage(
                        role="assistant",
                        parts=[
                            SpanMessagePart(
                                type="text",
                                content=parsed
                                if isinstance(parsed, str)
                                else json.dumps(parsed),
                            )
                        ],
                    )
                ],
            )
        finish_model_span(
            model_span,
            config,
            lang_chain_span_usage(raw_usage) or SpanUsage(),
            lang_chain_finish_reasons(raw),
        )
        open_model_span = None
    except Exception as exc:
        fail_span(model_span, exc)
        open_model_span = None
        raise
    finally:
        # Not an `except`: the whole point is the unwind an `except Exception` cannot see. A
        # cancelled turn still leaves its span exportable, ended ERROR with error.type cancelled.
        end_unfinished_spans(open_model_span)
    return parsed


def create_langchain_messages_handler(
    llm: Any = None,
    *,
    providers: Sequence[str] | None = None,
    capture_content: bool | None = None,
    max_retries: int | None = None,
) -> ProviderHandler:
    """
    Creates a ``ProviderHandler`` for LangChain (chat models).
    Requires ``langchain-openai`` or another LangChain integration to be installed.
    Pass *llm* as a chat model instance, or as a function ``(config) -> model`` that is
    called after flag evaluation so ``model.parameters`` can be applied unchanged. Omit
    to default to ``ChatOpenAI`` / ``ChatAnthropic`` / ``ChatBedrockConverse`` /
    ``ChatGoogleGenerativeAI`` constructed at call time from the config's provider, model name
    and parameters.

    Set *capture_content* to put prompts, model output, tool arguments and tool results on the
    emitted spans. ``None`` (the default) reads the process-wide default at invocation,
    which is on until ``configure`` turns it off. ``True`` or ``False`` overrides that default
    for this handler. Conversation content is PII. An explicit ``False`` emits only metadata,
    meaning models, token counts, timings and tool names.

    *providers* limits which ``config.provider.name`` values this wildcard accepts.
    Omit it to match every provider. Names must match the config exactly, for example
    ``["Bedrock"]``.

    Set *max_retries* to change how many times the default chat model retries a failed request (a
        rate limit, a timeout, a 5xx) before the error reaches the handler. It is passed to the
        ``ChatOpenAI``, ``ChatAnthropic``, ``ChatBedrockConverse`` or ``ChatGoogleGenerativeAI`` the
        handler builds. ``ChatGoogleGenerativeAI`` counts attempts rather than retries, so it gets
        *max_retries* + 1. ``None`` (the default) leaves that class's own default in place, which is
        2 for OpenAI and Anthropic. Raise
        it when many calls share one rate-limit window, as an evaluation run with many concurrent
        workers does: two retries is thin when a whole batch hits the same window at once. It cannot
        be combined with *llm*, because the handler does not build that model: set ``max_retries`` on
        the model instead. Raises ``TypeError`` or ``ValueError`` when it is not a non-negative int.
    """
    report_usage(
        "langchain-messages.createLangChainMessagesHandler", PACKAGE_NAME, __version__
    )
    return _create_langchain_messages_handler(
        llm,
        providers=providers,
        capture_content=capture_content,
        max_retries=max_retries,
    )


def _create_langchain_messages_handler(
    llm: Any = None,
    *,
    providers: Sequence[str] | None = None,
    capture_content: bool | None = None,
    max_retries: int | None = None,
) -> ProviderHandler:
    """Non-reporting :func:`create_langchain_messages_handler`, used by this package's wrappers."""
    max_retries = validate_max_retries(max_retries)
    # Refused rather than ignored: the handler never constructs a model it is given, so the value
    # would go nowhere and the caller would believe their retries had been raised.
    if llm is not None and max_retries is not None:
        raise ValueError(
            "max_retries applies only to the default chat model. Set max_retries on the model "
            "passed as llm instead."
        )
    content_override = capture_content

    async def _call_impl(
        config: AiConfigRep,
        user_input: str = "",
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # None follows configure(); an explicit bool overrides it. Read when the call runs.
        capture_content = effective_capture_content(content_override)
        import importlib

        th = tool_handlers or {}
        vs = variables or {}

        span = start_root_span(config, vs, capture_content=capture_content)
        parent = parent_context_of(span)
        # Cleared by whichever path ends the root, so the `finally` can tell an open root from a
        # closed one without asking the span. A mock span answers `is_recording()` truthily, and the
        # test suites are built on mock spans.
        open_root_span: Any = span

        initial_messages = _build_messages(config, user_input, vs, history)

        # Outside the try, so the failure path can still report the spend of the turns that
        # completed before it.
        run_usage = create_run_usage()
        try:
            # Inside the guard, because serialising the prompt raises on anything that is not
            # JSON-serialisable and a raise out here would leave the root open: never ended, never
            # exported, and the run gone from AI Config Monitoring with the feature_flag event on it.
            if capture_content:
                system_instructions, span_messages = _span_messages(initial_messages)
                set_input_content_attributes(
                    span,
                    capture_content,
                    system_instructions=system_instructions,
                    messages=span_messages,
                )
            base_model = await _resolve_base_model(config, llm, importlib, max_retries)

            tool_defs = _build_tools(config.get("tools") or {}, tool_handlers or {})
            # A tool name in a model response is untrusted: resolve it only against what was
            # offered.
            offered = {tool["function"]["name"] for tool in tool_defs}
            output_format = config.get("outputFormat")

            # CASE 1: outputFormat only, no tools -> withStructuredOutput (all providers).
            # LangChain cannot apply with_structured_output and bind_tools to the same model.
            if output_format and not tool_defs:
                parsed = await _run_structured_turn(
                    base_model,
                    config,
                    initial_messages,
                    output_format,
                    parent,
                    capture_content=capture_content,
                    run_usage=run_usage,
                )
                # Behind the flag, because set_output_content_attributes is a no-op without it and
                # json.dumps is not: serialising an object it refuses turned a successful run into a
                # raised TypeError for a caller who had asked for no content at all.
                if capture_content:
                    output_str = (
                        parsed if isinstance(parsed, str) else json.dumps(parsed)
                    )
                    set_output_content_attributes(
                        span,
                        capture_content,
                        [
                            SpanMessage(
                                role="assistant",
                                parts=[
                                    SpanMessagePart(type="text", content=output_str)
                                ],
                            )
                        ],
                    )
                finish_root_span(span, config, run_usage.total)
                succeed_span(span)
                open_root_span = None
                return {
                    "output": parsed,
                    "usage": {
                        "input_tokens": run_usage.total.input,
                        "output_tokens": run_usage.total.output,
                    },
                }

            # CASE 2: tools present -> agentic loop, then withStructuredOutput for the final
            # response when outputFormat is set.
            provider_name = str(
                (config.get("provider") or {}).get("name") or "openai"
            ).lower()
            is_openai = provider_name == "openai"

            # For OpenAI models with both outputFormat and tools: bind response_format so the
            # final text response is structured JSON. The client layer parses the returned string.
            #
            # When this binding applies, the tool loop's own final reply is already structured, so
            # the structured follow-up turn below must not run: it would discard that reply, bill a
            # second turn, and leave the two strategies fighting over the same output.
            format_is_bound = False
            bound_model = base_model
            if output_format and tool_defs and is_openai:
                format_is_bound = True
                bound_model = base_model.bind(
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "output",
                            "schema": output_format,
                            "strict": False,
                        },
                    }
                )

            tool_model = bound_model.bind_tools(tool_defs) if tool_defs else bound_model
            tool_definitions = to_tool_definitions(tool_defs)
            conversation_messages = list(initial_messages)
            output: Any = ""
            steps = 0

            msgs_mod = importlib.import_module("langchain_core.messages")
            ToolMessage = msgs_mod.ToolMessage

            # Held so the `finally` below can end whatever is still open. `except Exception` never
            # sees an asyncio.CancelledError, which is a BaseException, so a timeout or a
            # task.cancel() would otherwise strand every span this loop opened.
            open_model_span: Any = None
            open_tool_span: Any = None
            try:
                while True:
                    model_span = start_model_span(config, parent)
                    open_model_span = model_span
                    # Every write to this span lives inside the guard, the input one included.
                    # Serialising conversation content raises on anything that is not
                    # JSON-serialisable, and a raise out here would leave the chat span open: the
                    # blocking path has no `finally` that could recover it.
                    try:
                        if capture_content:
                            system_instructions, span_messages = _span_messages(
                                conversation_messages
                            )
                            set_input_content_attributes(
                                model_span,
                                capture_content,
                                system_instructions=system_instructions,
                                messages=span_messages,
                                tool_definitions=tool_definitions,
                            )
                        response = await tool_model.ainvoke(conversation_messages)

                        usage = getattr(response, "usage_metadata", None) or {}
                        # Accumulated before anything that can raise, the same way the structured
                        # turn does it. The provider has already billed this turn, so a later
                        # content failure must not report the run as having spent less than it did.
                        run_usage.add(lang_chain_span_usage(usage))
                        tool_calls = getattr(response, "tool_calls", None) or []
                        if capture_content:
                            set_output_content_attributes(
                                model_span,
                                capture_content,
                                _assistant_output_messages(
                                    response.content, tool_calls
                                ),
                            )
                        finish_model_span(
                            model_span,
                            config,
                            lang_chain_span_usage(usage) or SpanUsage(),
                            lang_chain_finish_reasons(response),
                        )
                        open_model_span = None
                    except Exception as exc:
                        fail_span(model_span, exc)
                        open_model_span = None
                        raise

                    if not tool_calls:
                        # Only when response_format was not already bound above. Anthropic and any
                        # other non-OpenAI provider reach the model through this second turn, because
                        # binding response_format is an OpenAI-only mechanism.
                        if output_format and not format_is_bound:
                            output = await _run_structured_turn(
                                base_model,
                                config,
                                conversation_messages,
                                output_format,
                                parent,
                                capture_content=capture_content,
                                run_usage=run_usage,
                            )
                        else:
                            output = lang_chain_content_text(response.content)
                        break

                    if steps >= _MAX_STEPS:
                        raise RuntimeError(
                            f"Tool loop exceeded the maximum number of steps ({_MAX_STEPS})"
                        )
                    steps += 1

                    conversation_messages.append(response)

                    tool_results: list[Any] = []
                    for tc in tool_calls:
                        tool_span = start_tool_span(
                            tc["name"], tc.get("id") or tc["name"], parent
                        )
                        open_tool_span = tool_span
                        set_tool_call_content_attributes(
                            tool_span, capture_content, arguments=tc.get("args")
                        )
                        try:
                            handler_fn = (
                                th.get(tc["name"]) if tc["name"] in offered else None
                            )
                            if not handler_fn or not callable(handler_fn):
                                raise ValueError(
                                    f'No handler registered for tool "{tc["name"]}"'
                                )
                            result_val = (
                                await handler_fn(tc["args"])
                                if _is_coroutine(handler_fn)
                                else handler_fn(tc["args"])
                            )
                            # Inside the try on purpose. Serialising a tool result can raise, most
                            # easily when capture_content is on and the result is not
                            # JSON-serialisable, and a raise out here would leave this span open:
                            # nothing else knows it exists.
                            set_tool_call_content_attributes(
                                tool_span, capture_content, result=result_val
                            )
                            succeed_span(tool_span)
                            open_tool_span = None
                        except Exception as exc:
                            fail_span(tool_span, exc, error_type="tool_error")
                            open_tool_span = None
                            raise
                        tool_results.append(
                            ToolMessage(
                                tool_call_id=tc.get("id") or tc["name"],
                                content=tool_result_string(result_val),
                            )
                        )
                    conversation_messages.extend(tool_results)
            finally:
                # Not an `except`: the whole point is the unwind an `except Exception` cannot see. A
                # cancelled turn still leaves its spans exportable, ended ERROR with error.type
                # cancelled.
                end_unfinished_spans(open_tool_span, open_model_span)

            # Behind the flag, because set_output_content_attributes is a no-op without it and
            # json.dumps is not. With tools and an outputFormat on a non-OpenAI provider the output
            # here is the parsed object, so serialising one json.dumps refuses turned a successful
            # run into a raised TypeError for a caller who had asked for no content at all. The
            # outputFormat-only path above already guards the same work the same way.
            if capture_content:
                output_str = output if isinstance(output, str) else json.dumps(output)
                set_output_content_attributes(
                    span,
                    capture_content,
                    [
                        SpanMessage(
                            role="assistant",
                            parts=[SpanMessagePart(type="text", content=output_str)],
                        )
                    ],
                )
            finish_root_span(span, config, run_usage.total)
            succeed_span(span)
            open_root_span = None
            return {
                "output": output,
                "usage": {
                    "input_tokens": run_usage.total.input,
                    "output_tokens": run_usage.total.output,
                },
            }
        except Exception as exc:
            # The turns that completed were billed, and the root is the only span a config-scoped
            # cost query can find them on.
            if run_usage.reported:
                finish_root_span(span, config, run_usage.total)
            fail_span(span, exc)
            open_root_span = None
            raise
        finally:
            # Not an `except`: asyncio.CancelledError is a BaseException, so a timeout or a
            # task.cancel() never reaches the clause above. Without this the root is stranded, and
            # the root is the only span carrying the feature_flag event and the launchdarkly.*
            # attributes, so the whole run would vanish from AI Config Monitoring rather than show as
            # incomplete.
            if open_root_span is not None and run_usage.reported:
                # The turns that completed were billed, the same reason the failure path reports
                # them.
                finish_root_span(open_root_span, config, run_usage.total)
            if run_usage.reported:
                # config() tracks these tokens only when the run failed or was cancelled.
                _report_spent_usage(vs, run_usage.total)
            end_unfinished_spans(open_root_span)

    def _stream_impl(
        config: AiConfigRep,
        user_input: str = "",
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        return _stream_gen(
            llm,
            config,
            user_input,
            tool_handlers or {},
            variables or {},
            history,
            capture_content=effective_capture_content(content_override),
            max_retries=max_retries,
        )

    return _create_handler(
        ("*", "messages"),
        _call_impl,  # type: ignore[arg-type]
        _stream_impl,  # type: ignore[arg-type]
        capture_content=content_override,
        providers=providers,
    )


def _rebuilt_turn_content(gathered: Any, accumulated_content: str) -> Any:
    """The content of an assistant turn rebuilt from streamed chunks.

    Text blocks that carry provider metadata, such as the thought signature
    ``langchain-google-genai`` keeps in a text block's ``extras``, stay as blocks so the next turn
    sends the metadata back. Otherwise the turn is the accumulated text. Text that streamed as plain
    strings before the first block arrived is kept as a text block of its own.
    """
    blocks = getattr(gathered, "content", None)
    if not isinstance(blocks, list):
        return accumulated_content
    text_blocks = [
        {"type": "text", "text": block} if isinstance(block, str) else block
        for block in blocks
        if isinstance(block, str)
        or (isinstance(block, dict) and block.get("type") == "text")
    ]
    if not any(block.get("extras") for block in text_blocks):
        return accumulated_content
    return [
        {key: value for key, value in block.items() if key != "index"}
        for block in text_blocks
    ]


async def _stream_gen(
    llm: Any,
    config: AiConfigRep,
    user_input: str,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    *,
    capture_content: bool = False,
    max_retries: int | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Streams the run, emitting the same span tree as the blocking path.

    A consumer that breaks out of ``async for``, or raises inside the loop body, makes this
    generator run its ``finally`` without ever entering ``except``: ``GeneratorExit`` inherits from
    ``BaseException``, so ``except Exception`` does not see it. Without the cleanup in ``finally``
    the root span is never ended, so it is never exported, and the whole run disappears from AI
    Config Monitoring along with the ``feature_flag`` event it carries.

    ``ended`` stops the success, failure and abandonment paths from ending the same span twice.

    ``open_chunk_stream`` holds LangChain's own ``astream`` generator, closed by hand in the same
    ``finally``. LangChain's ``BaseChatModel.astream`` is itself an async generator that awaits
    ``run_manager.on_llm_error(...)`` inside a ``except BaseException`` block, the same shape that
    makes ``claude_agent_sdk``'s generator unsafe to abandon bare: a consumer breaking out of this
    generator leaves that inner one suspended mid-await with nothing to resume it until Python's
    garbage collector finalizes it, which can raise rather than clean up quietly. Calling
    ``aclose()`` on it here, on the same object the loop was iterating, drives that cleanup
    immediately instead of leaving it to GC.
    """
    import importlib

    span = start_root_span(config, variables, capture_content=capture_content)
    parent = parent_context_of(span)

    initial_messages = _build_messages(config, user_input, variables, history)

    tool_defs = _build_tools(config.get("tools") or {}, tool_handlers or {})
    # A tool name in a model response is untrusted: resolve it only against what was offered.
    offered = {tool["function"]["name"] for tool in tool_defs}
    tool_definitions = to_tool_definitions(tool_defs)
    conversation_messages = list(initial_messages)
    full_output: Any = ""
    steps = 0
    emitter = TurnEmitter(capture_content=capture_content)

    ended: set[int] = set()
    open_model_span: Any = None
    # Tracked for the same reason as the model span: a BaseException raised while a tool runs skips
    # `except Exception` entirely, and `finally` is then the only code that can close this span.
    open_tool_span: Any = None
    open_chunk_stream: Any = None
    # Outside the try, so the failure and abandonment paths can still report the spend.
    run_usage = create_run_usage()

    msgs_mod = importlib.import_module("langchain_core.messages")
    AIMessage = msgs_mod.AIMessage
    ToolMessage = msgs_mod.ToolMessage

    # Distinguishes the two teardown reasons. A consumer that stops reading abandoned the
    # stream; a CancelledError means something cancelled the run, usually a timeout, and the
    # consumer chose nothing. The blocking path already tells these apart.
    cancelled = False
    try:
        # Inside the guard, because serialising the prompt raises on anything that is not
        # JSON-serialisable. A raise out here would leave the root open with the `finally` never
        # entered, so the run would vanish from AI Config Monitoring along with its feature_flag
        # event.
        if capture_content:
            system_instructions, span_messages = _span_messages(initial_messages)
            set_input_content_attributes(
                span,
                capture_content,
                system_instructions=system_instructions,
                messages=span_messages,
            )
        # Inside the guard too, so a missing optional package or Gemini API key fails the run and
        # ends the root with ERROR instead of raising before the root exists.
        base_model = await _resolve_base_model(config, llm, importlib, max_retries)
        tool_model = base_model.bind_tools(tool_defs) if tool_defs else base_model
        while True:
            model_span = start_model_span(config, parent)
            open_model_span = model_span

            accumulated_content = ""
            gathered: Any = None
            tool_chunk_ids: dict[int, str] = {}
            seen_call_ids: list[str] = []
            # The cache breakdown has to be accumulated alongside the scalars. LangChain reports it
            # per chunk in `usage_metadata.input_token_details`, and synthesizing a usage bag
            # without it would make the streaming span emit `cache_read = 0` where the blocking path
            # emits the real figure: a zero that reads as "no cached tokens" rather than "not
            # reported".
            turn_usage = SpanUsage()
            # Carried forward chunk by chunk for the same reason as the cache breakdown above: only
            # the terminal chunk reports it, and dropping it would make the streaming span omit a
            # finish reason where the blocking path emits the real one.
            finish_reasons: list[str] | None = None
            usage_reported = False

            try:
                # Inside the guard, so a serialisation failure fails this chat span. Outside it, the
                # raise reached the outer `finally` with `open_model_span` still set and the span was
                # ended as abandoned, which reads as a consumer walking away rather than a failure.
                if capture_content:
                    system_instructions, span_messages = _span_messages(
                        conversation_messages
                    )
                    set_input_content_attributes(
                        model_span,
                        capture_content,
                        system_instructions=system_instructions,
                        messages=span_messages,
                        tool_definitions=tool_definitions,
                    )
                chunk_stream = tool_model.astream(conversation_messages)
                open_chunk_stream = chunk_stream
                async for chunk in chunk_stream:
                    text = lang_chain_content_text(chunk.content)
                    if text:
                        for rich in emitter.text(text):
                            yield rich
                        accumulated_content += text
                    for piece in getattr(chunk, "tool_call_chunks", None) or []:
                        piece_name = (
                            piece.get("name")
                            if isinstance(piece, dict)
                            else getattr(piece, "name", None)
                        )
                        piece_id = (
                            piece.get("id")
                            if isinstance(piece, dict)
                            else getattr(piece, "id", None)
                        )
                        piece_index = (
                            piece.get("index")
                            if isinstance(piece, dict)
                            else getattr(piece, "index", None)
                        )
                        piece_args = (
                            piece.get("args")
                            if isinstance(piece, dict)
                            else getattr(piece, "args", None)
                        )
                        # Later chunks often omit id. They carry an index, or,
                        # when only one call is open, just the args slice.
                        if isinstance(piece_id, str) and piece_id:
                            if piece_id not in seen_call_ids:
                                seen_call_ids.append(piece_id)
                            if isinstance(piece_index, int):
                                tool_chunk_ids[piece_index] = piece_id
                        elif (
                            isinstance(piece_index, int)
                            and piece_index in tool_chunk_ids
                        ):
                            piece_id = tool_chunk_ids[piece_index]
                        elif len(seen_call_ids) == 1:
                            piece_id = seen_call_ids[0]
                        if (
                            isinstance(piece_name, str)
                            and piece_name
                            and isinstance(piece_id, str)
                            and piece_id
                        ):
                            for rich in emitter.tool_start(piece_id, piece_name):
                                yield rich
                        if (
                            isinstance(piece_id, str)
                            and piece_id
                            and isinstance(piece_args, str)
                            and piece_args
                        ):
                            for rich in emitter.tool_args(piece_id, piece_args):
                                yield rich
                    usage = getattr(chunk, "usage_metadata", None)
                    if usage:
                        usage_reported = True
                        details = usage.get("input_token_details") or {}
                        turn_usage.input += number_or_zero(usage.get("input_tokens"))
                        turn_usage.output += number_or_zero(usage.get("output_tokens"))
                        turn_usage.cache_read += number_or_zero(
                            details.get("cache_read")
                        )
                        turn_usage.cache_creation += number_or_zero(
                            details.get("cache_creation")
                        )
                    gathered = _merge_stream_chunk(gathered, chunk)
                    finish_reasons = lang_chain_finish_reasons(chunk) or finish_reasons
                open_chunk_stream = None
            except Exception as exc:
                # The tracker matters here: the outer `except` also fails `open_model_span`, which
                # still points at this span because the line that clears it is unreachable on this
                # path.
                fail_span(model_span, exc, ended)
                open_model_span = None
                raise

            # The already-mapped figures, not a bag rebuilt from them: this path summed the chunks
            # into a SpanUsage to begin with, so re-parsing its own output would be a round trip
            # whose only effect is another chance to disagree with itself.
            #
            # Only when a chunk actually carried usage. Adding unconditionally marks the run as
            # having reported, so a later failure or abandonment writes all-zero totals on the root
            # and claims the run cost nothing, which is the one thing `reported` exists to prevent.
            # The blocking path gets this for free, because lang_chain_span_usage returns None for a
            # bag the provider never filled.
            #
            # Before the content write, and before the span finish, because the provider has already
            # billed these tokens: a content failure is our problem and must not report the run as
            # having spent less than it did.
            run_usage.add(turn_usage if usage_reported else None)
            accumulated_tool_calls = [
                tc
                for tc in (getattr(gathered, "tool_calls", None) or [])
                if isinstance(tc, dict) and tc.get("name")
            ]

            # Inside a guard for the same reason as the blocking path: a raise while serialising
            # completion content would otherwise leave this span for `finally` to end as abandoned,
            # which reads as a consumer who walked away rather than as the failure it is.
            try:
                if capture_content:
                    set_output_content_attributes(
                        model_span,
                        capture_content,
                        _assistant_output_messages(
                            accumulated_content, accumulated_tool_calls
                        ),
                    )
                # finish_model_span ends the span. Clearing open_model_span is what stops the
                # `finally` from ending it a second time.
                finish_model_span(model_span, config, turn_usage, finish_reasons)
                open_model_span = None
            except Exception as exc:
                fail_span(model_span, exc, ended)
                open_model_span = None
                raise

            if not accumulated_tool_calls:
                for rich in emitter.end_text():
                    yield rich
                # A chunk can open a call that never becomes a complete tool
                # call. Close it before the turn ends, or the client keeps it
                # open across RUN_FINISHED.
                for rich in emitter.fail_open():
                    yield rich
                full_output = (full_output or "") + accumulated_content
                break

            if steps >= _MAX_STEPS:
                raise RuntimeError(
                    f"Tool loop exceeded the maximum number of steps ({_MAX_STEPS})"
                )
            steps += 1

            full_output = (full_output or "") + accumulated_content
            for tc in accumulated_tool_calls:
                call_id = str(tc.get("id") or tc["name"])
                for rich in emitter.tool_start(call_id, str(tc["name"])):
                    yield rich
                for rich in emitter.tool_end(call_id, arguments=tc.get("args")):
                    yield rich
            for rich in emitter.end_text():
                yield rich
            # Keep the gathered chunk's metadata. langchain-google-genai holds each function call's
            # thought signature in additional_kwargs, and a text part's in its content block, and
            # Gemini 3 rejects the next turn without them.
            assistant_msg = AIMessage(
                content=_rebuilt_turn_content(gathered, accumulated_content),
                tool_calls=accumulated_tool_calls,
                additional_kwargs=dict(
                    getattr(gathered, "additional_kwargs", None) or {}
                ),
                response_metadata=dict(
                    getattr(gathered, "response_metadata", None) or {}
                ),
            )
            conversation_messages.append(assistant_msg)

            tool_results: list[Any] = []
            for tc in accumulated_tool_calls:
                tool_span = start_tool_span(
                    tc["name"], tc.get("id") or tc["name"], parent
                )
                open_tool_span = tool_span
                set_tool_call_content_attributes(
                    tool_span, capture_content, arguments=tc.get("args")
                )
                try:
                    handler_fn = (
                        (tool_handlers or {}).get(tc["name"])
                        if tc["name"] in offered
                        else None
                    )
                    if not handler_fn or not callable(handler_fn):
                        raise ValueError(
                            f'No handler registered for tool "{tc["name"]}"'
                        )
                    result_val = (
                        await handler_fn(tc["args"])
                        if _is_coroutine(handler_fn)
                        else handler_fn(tc["args"])
                    )
                    # Inside the try on purpose. Serialising a tool result can raise, most easily
                    # when capture_content is on and the result is not JSON-serialisable, and a
                    # raise out here would leave this span open: nothing else knows it exists.
                    set_tool_call_content_attributes(
                        tool_span, capture_content, result=result_val
                    )
                    succeed_span(tool_span)
                    open_tool_span = None
                except Exception as exc:
                    fail_span(tool_span, exc, ended, error_type="tool_error")
                    open_tool_span = None
                    raise
                # Cleared on both paths that end the span, and deliberately not in a `finally`:
                # a `finally` would also clear it for a BaseException, which is the one case where
                # the span is still open and the outer `finally` is the only thing left to close it.
                for rich in emitter.tool_result(
                    str(tc.get("id") or tc["name"]), result_val
                ):
                    yield rich
                tool_results.append(
                    ToolMessage(
                        tool_call_id=tc.get("id") or tc["name"],
                        content=tool_result_string(result_val),
                    )
                )
            # Chunks can start a call the gathered message then omits. The
            # calls we ran are already closed; this finishes the rest.
            for rich in emitter.fail_open():
                yield rich
            conversation_messages.extend(tool_results)

        full_output_str = (
            full_output if isinstance(full_output, str) else json.dumps(full_output)
        )
        # Guarded like every equivalent site on the blocking path. The helper is a no-op without
        # capture, but building the SpanMessage is not, and a caller who turned content capture off
        # should not pay for a transcript nobody will read. `full_output_str` itself stays outside
        # the guard: the done event below returns it whatever the capture setting is.
        if capture_content:
            set_output_content_attributes(
                span,
                capture_content,
                [
                    SpanMessage(
                        role="assistant",
                        parts=[SpanMessagePart(type="text", content=full_output_str)],
                    )
                ],
            )
        finish_root_span(span, config, run_usage.total)
        mark_ok(span)
        end_span_once(span, ended)

        yield {
            "type": "done",
            "output": full_output_str,
            "usage": {
                "input_tokens": run_usage.total.input,
                "output_tokens": run_usage.total.output,
            },
        }

    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception as exc:
        if run_usage.reported:
            finish_root_span(span, config, run_usage.total)
        fail_span(span, exc, ended)
        for rich in emitter.end_text():
            yield rich
        for rich in emitter.fail_open():
            yield rich
        raise
    finally:
        # A no-op on the success and failure paths, because both already ended their spans through
        # `ended` and already drove `chunk_stream` to completion. On abandonment this is the only
        # chance to close the tree, to close LangChain's own generator, and to report what the
        # completed turns already cost. An abandoned or cancelled span ends ERROR with error.type
        # cancelled, matching the $ld:ai:generation:error config() tracks for the same run.
        # Spans first, and the vendor generator after. aclose() can raise, and doing it first would
        # take the whole teardown with it: the root would never end, never export, and the run would
        # vanish from AI Config Monitoring along with the feature_flag event this block exists to
        # protect. Its own failure is not worth losing the trace over, so it is contained.
        # Tool span first: it is a child, and a reader following the tree should not meet a closed
        # parent above an open child.
        if open_tool_span is not None:
            end_span_once(open_tool_span, ended, abandoned=True, cancelled=cancelled)
        if open_model_span is not None:
            end_span_once(open_model_span, ended, abandoned=True, cancelled=cancelled)
        if span is not None and id(span) not in ended and run_usage.reported:
            finish_root_span(span, config, run_usage.total)
        if run_usage.reported:
            # config() tracks these tokens only when the run failed, was cancelled or was
            # abandoned.
            _report_spent_usage(variables, run_usage.total)
        end_span_once(span, ended, abandoned=True, cancelled=cancelled)
        if open_chunk_stream is not None:
            try:
                await open_chunk_stream.aclose()
            except Exception:  # pragma: no cover - best-effort vendor teardown
                pass


def langchain_messages(
    config_key: str,
    user_input: str,
    context: LDContext,
    llm: Any = None,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper: creates a handler and calls config(...).invoke()."""
    # Lifted out of kwargs: capture_content, providers, and max_retries configure the handler, variables belong
    # to the invocation. Leaving them in would pass them to config(), which takes none of them, so a
    # caller asking for content on spans got a TypeError instead of content.
    report_usage("langchain-messages.langchainMessages", PACKAGE_NAME, __version__)
    variables = kwargs.pop("variables", None)
    capture_content = kwargs.pop("capture_content", None)
    providers = kwargs.pop("providers", None)
    max_retries = kwargs.pop("max_retries", None)
    return _config(
        key=config_key,
        handler=_create_langchain_messages_handler(
            llm,
            providers=providers,
            capture_content=capture_content,
            max_retries=max_retries,
        ),
        **kwargs,
    ).invoke(user_input, context, variables=variables)
