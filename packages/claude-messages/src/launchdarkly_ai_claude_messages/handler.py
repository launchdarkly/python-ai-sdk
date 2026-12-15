from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

from launchdarkly_ai_server import (
    AiConfigRep,
    LDContext,
    NativeTool,
    ProviderHandler,
    SpanMessage,
    SpanMessagePart,
    _config,
    _create_handler,
    _report_spent_usage,
    compose_history,
    content_to_text,
    end_span_once,
    end_unfinished_spans,
    is_content_blocks,
    is_function_tool,
    parse_template,
    report_usage,
    set_input_content_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    to_semconv_finish_reason,
    tool_result_string,
    validate_max_retries,
)
from launchdarkly_ai_server.agui import TurnEmitter
from launchdarkly_ai_server.lifecycle import effective_capture_content
from launchdarkly_ai_server.parameter_forwarding import select_forwarded_parameters
from launchdarkly_ai_server.utils import model_parameters

from ._version import PACKAGE_NAME, __version__
from .spans import (
    RawRunUsage,
    fail_span,
    finish_model_span,
    finish_root_span,
    mark_ok,
    parent_context_of,
    raw_usage_of,
    start_model_span,
    start_root_span,
    start_tool_span,
    succeed_span,
    to_span_messages,
    to_span_parts,
    to_tool_definitions,
)

#: Every key ``AsyncMessages.create``/``.stream`` accept, classified by hand into exactly one of:
#: forwarded (below), handler-owned (``model``, ``messages``, ``system``, ``tools``, set by each
#: call site itself), or excluded (below). ``TestMessagesCreateAcceptsExactlyTheseKeys`` /
#: ``TestMessagesStreamAcceptsExactlyTheseKeys`` in this package's tests assert this
#: classification stays exhaustive as the SDK's own signatures change.
#:
#: This is the cross-SDK list for Claude Messages. A top-level
#: ``effort`` is also accepted and moved into ``output_config.effort`` before this list applies
#: (see :func:`_rename_effort_to_output_config`), ``output_config`` keeps only its ``effort`` (see
#: :func:`_rebuild_output_config`), and ``max_tokens`` defaults to 1024. The same list
#: serves ``invoke`` and ``stream`` (both read :func:`_forwarded_parameters`), so one config behaves
#: the same whichever is called.
_MESSAGES_FORWARDED_KEYS = frozenset(
    {
        "cache_control",
        "max_tokens",
        "output_config",
        "service_tier",
        "stop_sequences",
        "temperature",
        "thinking",
        "tool_choice",
        "top_k",
        "top_p",
    }
)

#: Forwarded keys that ``anthropic`` 1.0 removed from ``messages.create``/``.stream`` (a ``TypeError``
#: if passed as keyword arguments). The API still honours them for models that predate the change,
#: and ``extra_body`` is merged into the request JSON as-is on every ``anthropic`` release, so
#: :func:`_forwarded_parameters` sends them there rather than branching on the installed version.
_MESSAGES_SAMPLING_KEYS = frozenset({"temperature", "top_k", "top_p"})

#: Forwarded keys whose value must be an object. A config value of any other type is malformed
#: and dropped rather than passed to the API.
_MESSAGES_MAPPING_KEYS = frozenset(
    {"cache_control", "output_config", "thinking", "tool_choice"}
)

#: The typed objects among the forwarded keys, as the ``anthropic`` SDK declares them: for each
#: key, each ``type`` the API knows, mapped to that variant's required and optional sub-keys
#: (``ThinkingConfigParam``, ``ToolChoiceParam``, ``CacheControlEphemeralParam``). A value whose
#: ``type`` is missing or unknown, or that lacks a required sub-key, is dropped; any other sub-key
#: is removed. The API rejects all of these, so passing them through would only fail the request.
_TYPED_OBJECT_SHAPES: Mapping[
    str, Mapping[str, tuple[frozenset[str], frozenset[str]]]
] = {
    "thinking": {
        "enabled": (frozenset({"budget_tokens"}), frozenset({"display"})),
        "adaptive": (frozenset(), frozenset({"display"})),
        "disabled": (frozenset(), frozenset()),
    },
    "tool_choice": {
        "auto": (frozenset(), frozenset({"disable_parallel_tool_use"})),
        "any": (frozenset(), frozenset({"disable_parallel_tool_use"})),
        "tool": (frozenset({"name"}), frozenset({"disable_parallel_tool_use"})),
        "none": (frozenset(), frozenset()),
    },
    "cache_control": {
        "ephemeral": (frozenset(), frozenset({"ttl"})),
    },
}


def _rebuild_typed_object(
    value: Mapping[str, Any],
    shapes: Mapping[str, tuple[frozenset[str], frozenset[str]]],
) -> dict[str, Any] | None:
    """*value* with only the sub-keys its ``type`` takes, or ``None`` when the type is not in
    *shapes* or a required sub-key is missing."""
    kind = value.get("type")
    if not isinstance(kind, str) or kind not in shapes:
        return None
    required, optional = shapes[kind]
    if any(value.get(key) is None for key in required):
        return None
    return {
        "type": kind,
        **{
            k: value[k] for k in sorted(required | optional) if value.get(k) is not None
        },
    }


def _rebuild_typed_objects(params: dict[str, Any]) -> dict[str, Any]:
    """Rebuilds each forwarded typed object with :func:`_rebuild_typed_object`, dropping the ones
    that are malformed. Runs after :func:`select_forwarded_parameters`, so every value here is
    already a mapping."""
    for key, shapes in _TYPED_OBJECT_SHAPES.items():
        if key in params:
            rebuilt = _rebuild_typed_object(params.pop(key), shapes)
            if rebuilt is not None:
                params[key] = rebuilt
    return params


#: Accepted by the API but never forwarded, and why:
#: * ``stream``: runtime wiring. The handler chooses blocking vs. streaming itself, not via a kwarg.
#: * ``output_format``: API-shape switch. Only ``.stream`` accepts it, so forwarding it would make
#:   ``invoke`` and ``stream`` behave differently. Structured output is handler-owned through the
#:   config's ``outputFormat``, which is also why only ``effort`` of ``output_config`` is
#:   forwarded.
#: * ``inference_geo``: data location. The region inference runs in decides where data is
#:   processed.
#: * ``container``: server-side state. It selects container state carried over from another
#:   request, not a model setting.
#: * ``metadata``, ``user_profile_id``: identity and attribution. They say who the request is for,
#:   or attribute it to a party other than the caller.
#: * ``timeout``, ``extra_headers``, ``extra_query``, ``extra_body``: client/connection
#:   configuration (a request timeout, raw HTTP overrides), never a config-controlled setting.
#:
#: Named for the drift test and for review, not read at runtime: the forwarded list above already
#: leaves these out, so nothing needs to subtract them again.
_MESSAGES_EXCLUDED_KEYS = frozenset(
    {
        "stream",
        "output_format",
        "inference_geo",
        "container",
        "metadata",
        "user_profile_id",
        "timeout",
        "extra_headers",
        "extra_query",
        "extra_body",
        # Added after anthropic 0.113: a per-request diagnostics opt-in, a header that picks the
        # workspace for a credential, and an inference speed (price/latency) mode. None of them
        # shapes what the model generates.
        "diagnostics",
        "speed",
        "workspace_id",
    }
)


def _rebuild_output_config(params: dict[str, Any]) -> dict[str, Any]:
    """Keeps only ``effort`` of a forwarded ``output_config``, and drops an ``output_config``
    whose ``effort`` is missing or not a string.

    ``output_config.format`` is Anthropic's structured-output schema. The handler owns structured
    output through the config's ``outputFormat`` (see ``_build_messages``), so a ``format`` here
    would make the reply follow a second, possibly different, schema. It is always removed, as is
    any other sub-key.
    """
    if "output_config" in params:
        effort = params.pop("output_config").get("effort")
        if isinstance(effort, str):
            params["output_config"] = {"effort": effort}
    return params


def _rename_effort_to_output_config(params: dict[str, Any]) -> dict[str, Any]:
    """Moves a top-level ``effort`` into ``output_config.effort``, the shape the Anthropic Messages
    API actually accepts (there is no top-level ``effort`` parameter).

    An ``output_config`` the config itself already set wins: if it carries its own string
    ``effort``, the top-level one is dropped rather than overwriting it. Only ``effort`` of the
    merged ``output_config`` is forwarded in the end (see :func:`_rebuild_output_config`). This
    handler does not itself set ``output_config`` (structured output goes through a system-prompt
    instruction instead, see ``_build_messages``).
    """
    effort = params.pop("effort", None)
    if effort is None:
        return params
    existing = params.get("output_config")
    if isinstance(existing, dict) and isinstance(existing.get("effort"), str):
        return params
    params["output_config"] = {
        **(existing if isinstance(existing, dict) else {}),
        "effort": effort,
    }
    return params


def _forwarded_parameters(config: AiConfigRep) -> dict[str, Any]:
    """The config's ``model.parameters`` that reach ``messages.create``/``.stream``: ``effort``
    moved into ``output_config``, then only :data:`_MESSAGES_FORWARDED_KEYS`, with malformed
    object values dropped, typed objects rebuilt (see :data:`_TYPED_OBJECT_SHAPES`), and
    ``output_config`` narrowed to ``effort`` (see :func:`_rebuild_output_config`). ``invoke`` and
    ``stream`` both call this, so they forward the same keys. The sampling keys
    (:data:`_MESSAGES_SAMPLING_KEYS`) come back inside ``extra_body``, not as top-level keys.
    """
    params = _rebuild_output_config(
        _rebuild_typed_objects(
            select_forwarded_parameters(
                _rename_effort_to_output_config(model_parameters(config)),
                _MESSAGES_FORWARDED_KEYS,
                mapping_keys=_MESSAGES_MAPPING_KEYS,
            )
        )
    )
    sampling = {k: params.pop(k) for k in _MESSAGES_SAMPLING_KEYS & params.keys()}
    if sampling:
        params["extra_body"] = sampling
    return params


def _build_tools(
    config_tools: dict[str, Any], tool_handlers: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "description": tool.get("description", ""),
            "input_schema": tool.get("parameters", {}),
        }
        for name, tool in config_tools.items()
        # Only a config tool with a function handler is offered: a missing handler or a
        # NativeTool never reaches the model.
        if is_function_tool(tool_handlers.get(name), name)
    ]


def _anthropic_content(content: Any) -> str | list[dict[str, Any]]:
    """Map LaunchDarkly-canonical content to Anthropic message content."""
    if not is_content_blocks(content):
        return content if isinstance(content, str) else ""

    blocks: list[dict[str, Any]] = []
    for block in content:
        if block.get("type") == "text":
            blocks.append({"type": "text", "text": block.get("text", "")})
        elif block.get("type") == "image":
            source = block.get("source", {})
            if source.get("type") == "url":
                mapped_source = {"type": "url", "url": source.get("url", "")}
            else:
                mapped_source = {
                    "type": "base64",
                    "media_type": source.get("media_type", ""),
                    "data": source.get("data", ""),
                }
            blocks.append({"type": "image", "source": mapped_source})
    return blocks


def _template_content(content: Any, variables: dict[str, Any]) -> Any:
    """Apply templates to text content without parsing structured blocks."""
    return parse_template(content, variables) if isinstance(content, str) else content


def _anthropic_blocks(content: Any) -> list[dict[str, Any]]:
    """Normalize Anthropic message content to a list of content blocks."""
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": content}] if content else []


def _merge_adjacent_same_role(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge consecutive same-role turns into one multi-block message.

    Anthropic's Messages API requires strictly alternating user/assistant roles.
    Composed history can place an image-only user turn immediately before the
    appended ``user_input`` question, which would otherwise send two consecutive
    user turns and be rejected. Merging keeps both as a single user message.
    """
    merged: list[dict[str, Any]] = []
    for message in messages:
        if merged and merged[-1]["role"] == message["role"]:
            merged[-1]["content"] = _anthropic_blocks(
                merged[-1]["content"]
            ) + _anthropic_blocks(message.get("content"))
        else:
            merged.append({"role": message["role"], "content": message.get("content")})
    return merged


def _build_messages(
    config: AiConfigRep,
    user_input: str | None,
    variables: dict[str, Any],
    *,
    include_output_format: bool = True,
    history: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Returns (messages, system_prompt)."""
    system: str | None = None
    config_messages: list[dict[str, Any]] = []

    if config.get("messages"):
        system_msgs = [m for m in config["messages"] if m.get("role") == "system"]
        conv_msgs = [m for m in config["messages"] if m.get("role") != "system"]
        if system_msgs:
            system = parse_template(
                "\n".join(content_to_text(m.get("content", "")) for m in system_msgs),
                variables,
            )
        for msg in conv_msgs:
            config_messages.append(
                {
                    "role": msg["role"],
                    "content": _anthropic_content(
                        _template_content(msg.get("content", ""), variables)
                    ),
                }
            )
    elif config.get("instructions"):
        system = parse_template(config["instructions"], variables)

    if history:
        composed = compose_history(
            history=history,
            user_input=user_input,
            config_messages=config_messages,
        )
        messages = _merge_adjacent_same_role(
            [
                {
                    "role": msg["role"],
                    "content": _anthropic_content(msg.get("content", "")),
                }
                for msg in composed
                if msg.get("role") in ("user", "assistant")
            ]
        )
    else:
        messages = config_messages
        if user_input or not messages:
            messages.append({"role": "user", "content": user_input or ""})

    if include_output_format and config.get("outputFormat"):
        schema_instruction = f"Respond with valid JSON matching this schema:\n{json.dumps(config['outputFormat'])}"
        system = f"{system}\n\n{schema_instruction}" if system else schema_instruction

    return messages, system


async def _run_tool_loop(
    client: Any,
    config: AiConfigRep,
    messages: list[dict[str, Any]],
    system: str | None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    *,
    capture_content: bool = False,
    parent: Any = None,
    run_usage: RawRunUsage,
) -> tuple[str, dict[str, Any]]:
    """Runs the model, then its tools, until the model stops asking for tools.

    Emits one ``chat`` span per model turn and one ``execute_tool`` span per tool call. Both are
    parented to *parent*, which is the root's context, so tool spans are siblings of the ``chat``
    span rather than children of it.

    *run_usage* is owned by the caller rather than created here, so a turn that raises does not take
    the run's spend with it.
    """
    tools = _build_tools(config.get("tools") or {}, tool_handlers or {})
    # A tool name in a model response is untrusted: resolve it only against what was offered.
    offered = {tool["name"] for tool in tools}
    extra_params = _forwarded_parameters(config)
    max_tokens = extra_params.pop("max_tokens", 1024)
    conversation = list(messages)
    output = ""
    steps = 0

    tool_definitions = to_tool_definitions(tools)

    # Held so the `finally` below can end whatever is still open. `except Exception` never sees an
    # asyncio.CancelledError, which is a BaseException, so a timeout or a task.cancel() would
    # otherwise strand every span this loop opened.
    open_model_span: Any = None
    open_tool_span: Any = None

    try:
        while True:
            model_span = start_model_span(config, parent)
            open_model_span = model_span

            kwargs: dict[str, Any] = {
                **extra_params,
                "model": config["model"]["name"],
                "max_tokens": max_tokens,
                "messages": conversation,
            }
            if system:
                kwargs["system"] = system
            if tools:
                kwargs["tools"] = tools

            # Everything that touches this span stays inside one guard. Serialising conversation content
            # raises on anything that is not JSON-serialisable, and a raise out here would leave the chat
            # span open: the blocking path has no `finally` that could recover it, so the turn would never
            # be exported and the run would show a model call that left no trace.
            try:
                # Written before the call, so an in-flight or failed turn still shows what it was asked.
                # `conversation` grows with each turn, which is what makes a `chat` span self-contained.
                # Inside the guard, because serialising it raises on anything that is not
                # JSON-serialisable and a raise out here would leave this span open.
                if capture_content:
                    set_input_content_attributes(
                        model_span,
                        capture_content,
                        system_instructions=system,
                        messages=to_span_messages(conversation),
                        tool_definitions=tool_definitions,
                    )
                resp = await client.messages.create(**kwargs)

                raw_usage = raw_usage_of(getattr(resp, "usage", None))
                # Accumulated before anything that can raise. Anthropic has already billed this turn, so
                # a later content failure must not report the run as having spent less than it did.
                run_usage.add_turn(raw_usage)
                # Mapped once, into a local, so the span attribute and the output message cannot disagree:
                # Anthropic's `end_turn` is semconv's `stop`, and this handler is not the only one whose
                # spans a consumer groups by that value.
                finish_reason = to_semconv_finish_reason(
                    getattr(resp, "stop_reason", None)
                )
                if capture_content:
                    set_output_content_attributes(
                        model_span,
                        capture_content,
                        [
                            SpanMessage(
                                role="assistant",
                                parts=to_span_parts(resp.content),
                                finish_reason=finish_reason,
                            )
                        ],
                    )
                finish_model_span(model_span, config, raw_usage, finish_reason)
                open_model_span = None
            except Exception as exc:
                fail_span(model_span, exc)
                open_model_span = None
                raise

            if resp.stop_reason != "tool_use":
                output = "".join(
                    block.text for block in resp.content if block.type == "text"
                )
                break

            if steps >= _MAX_STEPS:
                raise RuntimeError(
                    f"Tool loop exceeded the maximum number of steps ({_MAX_STEPS})"
                )
            steps += 1

            conversation.append({"role": "assistant", "content": resp.content})
            tool_results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                tool_span = start_tool_span(block.name, block.id, parent)
                open_tool_span = tool_span
                set_tool_call_content_attributes(
                    tool_span, capture_content, arguments=block.input
                )
                try:
                    handler_fn = (
                        (tool_handlers or {}).get(block.name)
                        if block.name in offered
                        else None
                    )
                    if not handler_fn or not callable(handler_fn):
                        raise ValueError(
                            f'No handler registered for tool "{block.name}"'
                        )
                    result = (
                        await handler_fn(block.input)
                        if _is_coroutine(handler_fn)
                        else handler_fn(block.input)
                    )
                    # Inside the try on purpose. Serialising a tool result can raise, most easily when
                    # capture_content is on and the result is not JSON-serialisable, and a raise out
                    # here would leave this span open forever: nothing else knows it exists.
                    set_tool_call_content_attributes(
                        tool_span, capture_content, result=result
                    )
                    succeed_span(tool_span)
                    open_tool_span = None
                except Exception as exc:
                    fail_span(tool_span, exc, error_type="tool_error")
                    open_tool_span = None
                    raise
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": tool_result_string(result),
                    }
                )
            conversation.append({"role": "user", "content": tool_results})

    finally:
        # Not an `except`: the whole point is the unwind an `except Exception` cannot see. A
        # cancelled turn still leaves its spans exportable, ended ERROR with error.type cancelled.
        end_unfinished_spans(open_tool_span, open_model_span)

    return output, run_usage.total


def _is_coroutine(fn: Any) -> bool:
    return asyncio.iscoroutinefunction(fn)


_MAX_STEPS = 10


def create_claude_messages_handler(
    *, capture_content: bool | None = None, max_retries: int | None = None
) -> ProviderHandler:
    """Creates a ``ProviderHandler`` for Anthropic Claude (messages API).

    Requires ``anthropic`` to be installed as a peer dependency.

    Set *capture_content* to put prompts, model output, tool arguments and tool results on the
    emitted spans. ``None`` (the default) reads the process-wide default at invocation,
    which is on until ``configure`` turns it off. ``True`` or ``False`` overrides that default
    for this handler. Conversation content is PII. An explicit ``False`` emits only metadata,
    meaning models, token counts, timings and tool names. Turning this
    on sends the text of every request and response to whatever collector the SDK is pointed at.

    Set *max_retries* to change how many times the ``AsyncAnthropic`` client retries a failed
    request (a rate limit, an overload, a timeout, a 5xx) before the error reaches the handler.
    ``None`` (the default) leaves the client's own default of 2 in place. Raise it when many calls
    share one rate-limit window, as an evaluation run with many concurrent workers does: two
    retries is thin when a whole batch hits the same window at once. The retries happen inside the
    client, so a retried turn is still one ``chat`` span. Raises ``TypeError`` or ``ValueError``
    when it is not a non-negative int.
    """
    report_usage(
        "claude-messages.createClaudeMessagesHandler", PACKAGE_NAME, __version__
    )
    return _create_claude_messages_handler(
        capture_content=capture_content, max_retries=max_retries
    )


def _create_claude_messages_handler(
    *, capture_content: bool | None = None, max_retries: int | None = None
) -> ProviderHandler:
    """Non-reporting :func:`create_claude_messages_handler`, used by this package's wrappers."""
    max_retries = validate_max_retries(max_retries)
    content_override = capture_content
    import importlib

    anthropic_mod = importlib.import_module("anthropic")
    # Passed only when set, so an omitted value keeps the vendor default rather than a copy of it.
    client_options: dict[str, Any] = {}
    if max_retries is not None:
        client_options["max_retries"] = max_retries
    client = anthropic_mod.AsyncAnthropic(**client_options)

    async def _call_impl(
        config: AiConfigRep,
        user_input: str = "",
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # None follows configure(); an explicit bool overrides it. Read when the call runs.
        capture_content = effective_capture_content(content_override)
        th = tool_handlers or {}
        vs = variables or {}

        span = start_root_span(config, vs, capture_content=capture_content)
        parent = parent_context_of(span)
        # Cleared by whichever path ends the root, so the `finally` can tell an open root from a
        # closed one without asking the span. A mock span answers `is_recording()` truthily, and the
        # test suites are built on mock spans.
        open_root_span: Any = span

        messages, system = _build_messages(config, user_input, vs, history=history)

        # Outside the try, so the failure path can still report the spend of the turns that
        # completed before it.
        run_usage = RawRunUsage()
        try:
            # Inside the guard, because serialising the prompt raises on anything that is not
            # JSON-serialisable and a raise out here would leave the root open: never ended, never
            # exported, and the run gone from AI Config Monitoring with the feature_flag event on it.
            set_input_content_attributes(
                span,
                capture_content,
                system_instructions=system,
                messages=to_span_messages(messages),
            )
            output, usage = await _run_tool_loop(
                client,
                config,
                messages,
                system,
                th,
                capture_content=capture_content,
                parent=parent,
                run_usage=run_usage,
            )
            set_output_content_attributes(
                span,
                capture_content,
                [
                    SpanMessage(
                        role="assistant",
                        parts=[SpanMessagePart(type="text", content=output)],
                    )
                ],
            )
            finish_root_span(span, config, usage)
            succeed_span(span)
            open_root_span = None
            # Raw usage, cache fields intact. `parse_usage` folds them exactly once; handing back a
            # pre-folded figure alongside the fields would count the cache twice.
            return {"output": output, "usage": usage}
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
            # task.cancel() never reaches the clause above. Without this the root is stranded, and the
            # root is the only span carrying the feature_flag event and the launchdarkly.* attributes,
            # so the whole run would vanish from AI Config Monitoring rather than show as incomplete.
            if open_root_span is not None and run_usage.reported:
                # The turns that completed were billed, the same reason the failure path reports them.
                finish_root_span(open_root_span, config, run_usage.total)
            if run_usage.reported:
                # config() tracks these tokens only when the run failed or was cancelled. Raw
                # Anthropic usage, folded once by parse_usage, as on success.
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
            client,
            config,
            user_input,
            tool_handlers or {},
            variables or {},
            history,
            capture_content=effective_capture_content(content_override),
        )

    return _create_handler(
        ("Anthropic", "messages"),
        _call_impl,  # type: ignore[arg-type]
        _stream_impl,  # type: ignore[arg-type]
        capture_content=content_override,
    )


def _map_claude_event(
    event: Any, emitter: TurnEmitter, block_ids: dict[int, str]
) -> list[dict[str, Any]]:
    """Map one Messages API stream event onto the AG-UI subset."""
    kind = getattr(event, "type", None)
    if kind == "content_block_start":
        block = getattr(event, "content_block", None)
        index = getattr(event, "index", None)
        if getattr(block, "type", None) != "tool_use" or not isinstance(index, int):
            return []
        call_id = str(getattr(block, "id", "") or "")
        block_ids[index] = call_id
        return emitter.tool_start(call_id, str(getattr(block, "name", "") or ""))
    if kind == "content_block_delta":
        delta = getattr(event, "delta", None)
        delta_type = getattr(delta, "type", None)
        if delta_type == "text_delta":
            text = getattr(delta, "text", "")
            if not isinstance(text, str) or not text:
                return []
            return emitter.text(text)
        if delta_type == "input_json_delta":
            index = getattr(event, "index", None)
            call_id = block_ids.get(index, "") if isinstance(index, int) else ""
            partial = getattr(delta, "partial_json", "")
            if not isinstance(partial, str):
                return []
            return emitter.tool_args(call_id, partial)
    return []


async def _stream_gen(
    client: Any,
    config: AiConfigRep,
    user_input: str,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    *,
    capture_content: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """Streams the run, emitting the same span tree as the blocking path.

    A consumer that breaks out of ``async for``, or raises inside the loop body, makes this
    generator run its ``finally`` without ever entering ``except``: ``GeneratorExit`` inherits from
    ``BaseException``, so ``except Exception`` does not see it. Without the cleanup in ``finally``
    the root span is never ended, so it is never exported, and the whole run disappears from AI
    Config Monitoring along with the ``feature_flag`` event it carries.

    ``ended`` stops the success, failure and abandonment paths from ending the same span twice.
    """
    span = start_root_span(config, variables, capture_content=capture_content)
    parent = parent_context_of(span)

    messages, system = _build_messages(
        config, user_input, variables, include_output_format=False, history=history
    )

    tools = _build_tools(config.get("tools") or {}, tool_handlers or {})
    # A tool name in a model response is untrusted: resolve it only against what was offered.
    offered = {tool["name"] for tool in tools}
    tool_definitions = to_tool_definitions(tools)
    extra_params = _forwarded_parameters(config)
    max_tokens = extra_params.pop("max_tokens", 1024)
    conversation = list(messages)
    full_output = ""
    steps = 0
    emitter = TurnEmitter(capture_content=capture_content)
    block_ids: dict[int, str] = {}

    ended: set[int] = set()
    open_model_span: Any = None
    # Tracked for the same reason as the model span: a BaseException raised while a tool runs skips
    # `except Exception` entirely, and `finally` is then the only code that can close this span.
    open_tool_span: Any = None
    # Outside the try, so the failure and abandonment paths can still report the spend.
    run_usage = RawRunUsage()

    # Distinguishes the two teardown reasons. A consumer that stops reading abandoned the
    # stream; a CancelledError means something cancelled the run, usually a timeout, and the
    # consumer chose nothing. The blocking path already tells these apart.
    cancelled = False
    try:
        # Inside the guard, because serialising the prompt raises on anything that is not
        # JSON-serialisable. A raise out here would leave the root open with the `finally` never
        # entered, so the run would vanish from AI Config Monitoring with its feature_flag event.
        set_input_content_attributes(
            span,
            capture_content,
            system_instructions=system,
            messages=to_span_messages(messages),
        )
        while True:
            model_span = start_model_span(config, parent)
            open_model_span = model_span

            kwargs: dict[str, Any] = {
                **extra_params,
                "model": config["model"]["name"],
                "max_tokens": max_tokens,
                "messages": conversation,
            }
            if system:
                kwargs["system"] = system
            if tools:
                kwargs["tools"] = tools

            try:
                # Inside the guard that calls fail_span on this span, the same as the blocking path
                # and the same as the output write below. Serialising the conversation raises on
                # anything that is not JSON-serialisable, and a raise out here reached the outer
                # handler: the root was marked ERROR while this chat span was left open, so the
                # `finally` ended it as abandoned and the trace showed a failed run whose model call
                # merely stopped.
                if capture_content:
                    set_input_content_attributes(
                        model_span,
                        capture_content,
                        system_instructions=system,
                        messages=to_span_messages(conversation),
                        tool_definitions=tool_definitions,
                    )
                stream = client.messages.stream(**kwargs)
                async with stream as s:
                    async for event in s:
                        for rich in _map_claude_event(event, emitter, block_ids):
                            if rich.get("type") == "TEXT_MESSAGE_CONTENT":
                                full_output += rich.get("delta") or ""
                            yield rich

                    final_msg = await s.get_final_message()

                raw_usage = raw_usage_of(getattr(final_msg, "usage", None))
                finish_reason = to_semconv_finish_reason(
                    getattr(final_msg, "stop_reason", None)
                )
                # Accumulated before anything that can raise, the same way the blocking path does
                # it. Anthropic has already billed this turn, so a later content failure must not
                # report the run as having spent less than it did.
                run_usage.add_turn(raw_usage)
                # The content write and the finish stay inside this guard, so a serialisation failure
                # fails the chat span the way the blocking path does. Outside it, the raise reached
                # the outer `finally` with `open_model_span` still set, and the chat span was ended as
                # abandoned and left UNSET while the root was marked ERROR: one turn described as a
                # consumer walking away and a failure at the same time.
                if capture_content:
                    set_output_content_attributes(
                        model_span,
                        capture_content,
                        [
                            SpanMessage(
                                role="assistant",
                                parts=to_span_parts(final_msg.content),
                                finish_reason=finish_reason,
                            )
                        ],
                    )
                # finish_model_span ends the span. Clearing open_model_span is what stops the
                # `finally` from ending it a second time.
                finish_model_span(model_span, config, raw_usage, finish_reason)
                open_model_span = None
            except Exception as exc:
                fail_span(model_span, exc, ended)
                open_model_span = None
                raise

            if final_msg.stop_reason != "tool_use":
                for rich in emitter.end_text():
                    yield rich
                for rich in emitter.fail_open():
                    yield rich
                break

            if steps >= _MAX_STEPS:
                raise RuntimeError(
                    f"Tool loop exceeded the maximum number of steps ({_MAX_STEPS})"
                )
            steps += 1

            conversation.append({"role": "assistant", "content": final_msg.content})
            for block in final_msg.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                for rich in emitter.tool_start(str(block.id), str(block.name)):
                    yield rich
                for rich in emitter.tool_end(
                    str(block.id), arguments=getattr(block, "input", None)
                ):
                    yield rich
            for rich in emitter.end_text():
                yield rich
            tool_results = []
            for block in final_msg.content:
                if block.type != "tool_use":
                    continue
                tool_span = start_tool_span(block.name, block.id, parent)
                open_tool_span = tool_span
                set_tool_call_content_attributes(
                    tool_span, capture_content, arguments=block.input
                )
                try:
                    handler_fn = (
                        (tool_handlers or {}).get(block.name)
                        if block.name in offered
                        else None
                    )
                    if not handler_fn or not callable(handler_fn):
                        raise ValueError(
                            f'No handler registered for tool "{block.name}"'
                        )
                    result = (
                        await handler_fn(block.input)
                        if _is_coroutine(handler_fn)
                        else handler_fn(block.input)
                    )
                    # Inside the try, for the same reason as the blocking path above.
                    set_tool_call_content_attributes(
                        tool_span, capture_content, result=result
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
                for rich in emitter.tool_result(str(block.id), result):
                    yield rich
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": tool_result_string(result),
                    }
                )
            for rich in emitter.fail_open():
                yield rich
            conversation.append({"role": "user", "content": tool_results})

        set_output_content_attributes(
            span,
            capture_content,
            [
                SpanMessage(
                    role="assistant",
                    parts=[SpanMessagePart(type="text", content=full_output)],
                )
            ],
        )
        finish_root_span(span, config, run_usage.total)
        mark_ok(span)
        end_span_once(span, ended)

        yield {
            "type": "done",
            "output": full_output,
            "usage": run_usage.total,
        }

    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception as exc:
        if run_usage.reported:
            finish_root_span(span, config, run_usage.total)
        fail_span(span, exc, ended)
        for rich in emitter.fail_open():
            yield rich
        raise
    finally:
        # A no-op on the success and failure paths, because both already ended their spans through
        # `ended`. On abandonment it is the only chance to close the tree, and to report what the
        # completed turns already cost. An abandoned or cancelled span ends ERROR with error.type
        # cancelled, matching the $ld:ai:generation:error config() tracks for the same run.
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


def claude_messages(
    config_key: str,
    user_input: str,
    context: LDContext,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper: creates a handler and calls config(...).invoke()."""
    # All three are lifted out of kwargs: capture_content and max_retries configure the handler,
    # variables belong to the invocation. Leaving any in would pass it to config(), which takes
    # none of them, so a caller asking for content on spans got a TypeError instead of content.
    report_usage("claude-messages.claudeMessages", PACKAGE_NAME, __version__)
    variables = kwargs.pop("variables", None)
    capture_content = kwargs.pop("capture_content", None)
    max_retries = kwargs.pop("max_retries", None)
    return _config(
        key=config_key,
        handler=_create_claude_messages_handler(
            capture_content=capture_content, max_retries=max_retries
        ),
        **kwargs,
    ).invoke(user_input, context, variables=variables)
