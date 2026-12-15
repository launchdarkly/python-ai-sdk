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
    RunUsage,
    SpanMessage,
    SpanMessagePart,
    _config,
    _create_handler,
    _report_spent_usage,
    compose_history,
    content_to_text,
    create_run_usage,
    end_span_once,
    end_unfinished_spans,
    image_block_to_url,
    is_content_blocks,
    is_function_tool,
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
from launchdarkly_ai_server.responses import map_responses_event
from launchdarkly_ai_server.utils import model_parameters

from ._version import PACKAGE_NAME, __version__
from .spans import (
    fail_span,
    finish_model_span,
    finish_reason_of,
    finish_root_span,
    mark_ok,
    model_name,
    parent_context_of,
    set_response_output_content,
    split_input_messages,
    start_model_span,
    start_root_span,
    start_tool_span,
    succeed_span,
    to_span_usage,
    to_tool_definitions,
    tool_arguments,
)

#: Every key ``AsyncResponses.create``/``.stream`` accept, classified by hand into exactly one of:
#: forwarded (below), handler-owned (``model``, ``input``, ``previous_response_id``, ``tools``,
#: ``text``, set by each call site itself), or excluded (below).
#: ``TestResponsesCreateAcceptsExactlyTheseKeys`` / ``TestResponsesStreamAcceptsExactlyTheseKeys``
#: in this package's tests assert this classification stays exhaustive as the SDK's own signatures
#: change. The UI offers several keys the Responses API has never accepted: ``max_tokens``,
#: ``frequency_penalty``, ``presence_penalty``, ``seed``, ``n``, ``stop``, ``response_format``,
#: ``logit_bias``, ``logprobs``, ``max_completion_tokens``, ``audio``, ``modalities``,
#: ``prediction``. Of those, ``max_tokens``/``max_completion_tokens`` are renamed to
#: ``max_output_tokens`` (see :func:`_apply_max_output_tokens_rename`); the rest are dropped.
#:
#: The UI writes reasoning effort as ``reasoning: {"effort": ...}``, the Responses API's own shape,
#: so ``reasoning`` is forwarded with its ``effort`` and ``summary`` (see :func:`_rebuild_reasoning`)
#: and no top-level ``reasoning_effort`` is read.
#:
#: This is the cross-SDK list for OpenAI Messages. The same list serves
#: ``invoke`` and ``stream`` (both read :func:`_forwarded_parameters`), so one config behaves the
#: same whichever is called. ``max_tool_calls`` is marked not supported in TypeScript there: the JS
#: ``openai`` SDK's ``responses.create`` has no such parameter, while this SDK's ``create`` and
#: ``stream`` both take it.
_RESPONSES_FORWARDED_KEYS = frozenset(
    {
        "max_output_tokens",
        "max_tool_calls",
        "parallel_tool_calls",
        "prompt_cache_key",
        "reasoning",
        "service_tier",
        "temperature",
        "tool_choice",
        "top_logprobs",
        "top_p",
    }
)

#: Forwarded keys whose value must be an object. A config value of any other type is malformed
#: and dropped rather than passed to the API.
_RESPONSES_MAPPING_KEYS = frozenset({"reasoning"})

#: Accepted by the API but never forwarded, and why:
#: * ``stream``, ``stream_options``: runtime wiring. The handler chooses blocking vs. streaming
#:   itself, and ``stream_options`` only means something together with ``stream=True``.
#: * ``background``: runtime wiring. It returns before the output exists, so the handler would get
#:   no result.
#: * ``include``: API-shape switch. It adds output items the handler does not read, such as
#:   encrypted reasoning or search results.
#: * ``conversation``, ``context_management``, ``truncation``: server-side state. They carry, trim
#:   or compact conversation state the server keeps, which conflicts with the input the handler
#:   builds.
#: * ``response_id``, ``starting_after``: server-side state. Only ``.stream`` accepts them, to
#:   resume an existing response rather than start a new one, and ``invoke`` has no equivalent.
#: * ``store``, ``prompt_cache_retention``, ``prompt_cache_options``: data retention. They decide
#:   whether, and for how long, the request and its cache stay on the server.
#: * ``metadata``, ``user``, ``safety_identifier``: identity and attribution. They say who the
#:   request is for.
#: * ``prompt``, ``instructions``: prompt content beyond the config's instructions. The handler
#:   builds the input from the config's own instructions and messages, and a server-side prompt
#:   template or a second instructions string would replace or add to it.
#: * ``moderation``: safety configuration.
#: * ``text_format``: API-shape switch. Only ``.stream`` accepts it, and it is a Python type to
#:   parse into, which a config cannot express. Structured output goes through ``text``, which the
#:   handler owns.
#: * ``timeout``, ``extra_headers``, ``extra_query``, ``extra_body``: client/connection
#:   configuration (a request timeout, raw HTTP overrides), never a config-controlled setting.
#:
#: Named for the drift test and for review, not read at runtime: the forwarded list above already
#: leaves these out, so nothing needs to subtract them again.
_RESPONSES_EXCLUDED_KEYS = frozenset(
    {
        "stream",
        "stream_options",
        "background",
        "include",
        "conversation",
        "context_management",
        "truncation",
        "response_id",
        "starting_after",
        "store",
        "prompt_cache_retention",
        "prompt_cache_options",
        "metadata",
        "user",
        "safety_identifier",
        "prompt",
        "instructions",
        "moderation",
        "text_format",
        "timeout",
        "extra_headers",
        "extra_query",
        "extra_body",
    }
)


def _apply_max_output_tokens_rename(params: dict[str, Any]) -> dict[str, Any]:
    """Renames the Chat-Completions-era ``max_tokens``/``max_completion_tokens`` to the Responses
    API's ``max_output_tokens``, the only one of the three the API actually accepts.

    Precedence when more than one is set: an explicit ``max_output_tokens`` wins outright, then
    ``max_completion_tokens``, then ``max_tokens``.
    """
    max_tokens = params.pop("max_tokens", None)
    max_completion_tokens = params.pop("max_completion_tokens", None)
    if "max_output_tokens" not in params:
        if max_completion_tokens is not None:
            params["max_output_tokens"] = max_completion_tokens
        elif max_tokens is not None:
            params["max_output_tokens"] = max_tokens
    return params


#: The ``reasoning`` sub-keys forwarded, the same two the JS SDK keeps. The deprecated
#: ``generate_summary`` spelling and anything else are dropped.
_REASONING_KEYS = ("effort", "summary")


def _rebuild_reasoning(params: dict[str, Any]) -> dict[str, Any]:
    """Keeps only ``effort`` and ``summary`` of a forwarded ``reasoning`` object, and drops a
    ``reasoning`` with neither."""
    if "reasoning" in params:
        reasoning = params.pop("reasoning")
        kept = {
            k: reasoning[k] for k in _REASONING_KEYS if reasoning.get(k) is not None
        }
        if kept:
            params["reasoning"] = kept
    return params


def _drop_malformed_tool_choice(params: dict[str, Any]) -> dict[str, Any]:
    """Drops a ``tool_choice`` that is neither a mode string (``auto``, ``none``, ``required``)
    nor an object with a string ``type``, the two shapes the Responses API takes. The JS SDK's
    ``isToolChoice`` applies the same check."""
    if "tool_choice" in params:
        value = params["tool_choice"]
        typed = isinstance(value, Mapping) and isinstance(value.get("type"), str)
        if not (isinstance(value, str) or typed):
            del params["tool_choice"]
    return params


def _forwarded_parameters(config: AiConfigRep) -> dict[str, Any]:
    """The config's ``model.parameters`` that reach ``responses.create``/``.stream``:
    ``max_tokens``/``max_completion_tokens`` renamed to ``max_output_tokens``, then only
    :data:`_RESPONSES_FORWARDED_KEYS`, with malformed object values dropped and ``reasoning``
    narrowed to ``effort`` and ``summary``, and a malformed ``tool_choice`` dropped. ``invoke`` and
    ``stream`` both call this, so they forward the same keys.
    """
    return _drop_malformed_tool_choice(
        _rebuild_reasoning(
            select_forwarded_parameters(
                _apply_max_output_tokens_rename(model_parameters(config)),
                _RESPONSES_FORWARDED_KEYS,
                mapping_keys=_RESPONSES_MAPPING_KEYS,
            )
        )
    )


def _build_tools(
    config_tools: dict[str, Any], tool_handlers: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": name,
            "description": tool.get("description", ""),
            "parameters": tool.get("parameters", {}),
            "strict": False,
        }
        for name, tool in config_tools.items()
        # Only a config tool with a function handler is offered: a missing handler or a
        # NativeTool never reaches the model.
        if is_function_tool(tool_handlers.get(name), name)
    ]


def _build_input_messages(
    config: AiConfigRep,
    user_input: str,
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    system_messages: list[dict[str, Any]] = []
    config_messages: list[dict[str, Any]] = []

    if config.get("messages"):
        for message in config["messages"]:
            content = message.get("content", "")
            mapped = {
                "role": message["role"],
                "content": parse_template(content, variables)
                if isinstance(content, str)
                else content,
            }
            if message["role"] == "system":
                system_messages.append(mapped)
            else:
                config_messages.append(mapped)
    else:
        instructions = parse_template(config.get("instructions") or "", variables)
        if instructions:
            system_messages.append({"role": "system", "content": instructions})

    if history:
        turns = compose_history(
            history=history,
            user_input=user_input,
            config_messages=config_messages,
        )
    else:
        turns = list(config_messages)
        if config.get("messages"):
            if user_input and (not turns or turns[-1].get("role") != "user"):
                turns.append({"role": "user", "content": user_input})
        else:
            turns.append({"role": "user", "content": user_input or ""})

    return system_messages + [
        {"role": turn["role"], "content": _openai_content(turn)}
        for turn in turns
        if turn.get("role") in ("user", "assistant")
    ]


def _openai_content(message: dict[str, Any]) -> Any:
    """Map canonical content blocks to Responses API input content."""
    raw_content = message.get("content")
    content: str | list[dict[str, Any]] = (
        raw_content if isinstance(raw_content, (str, list)) else ""
    )
    if not is_content_blocks(content):
        return content
    assert isinstance(content, list)

    # ``input_text``/``input_image`` are the input-side part types, and the Responses API
    # only accepts them on a user turn. A replayed assistant turn flattens to its text.
    if message.get("role") != "user":
        return content_to_text(content)

    parts: list[dict[str, Any]] = []
    for block in content:
        if block.get("type") == "text":
            parts.append({"type": "input_text", "text": block.get("text", "")})
        elif block.get("type") == "image":
            parts.append(
                {"type": "input_image", "image_url": image_block_to_url(block)}
            )
    return parts


def _json_schema_format(schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "json_schema", "name": "output", "schema": schema, "strict": False}


def _is_coroutine(fn: Any) -> bool:
    return asyncio.iscoroutinefunction(fn)


_MAX_STEPS = 10


async def _run_model_turn(
    client: Any,
    config: AiConfigRep,
    params: dict[str, Any],
    tool_definitions: list[Any],
    *,
    capture_content: bool,
    parent: Any,
    run_usage: RunUsage,
) -> Any:
    """Runs one provider turn under its own ``chat`` child span.

    Written before the call, so an in-flight or failed turn still shows what it was asked. Returns
    the raw provider response so the caller can inspect its output items.
    """
    model_span = start_model_span(config, parent)
    # Held so the `finally` below can end whatever is still open. `except Exception` never sees an
    # asyncio.CancelledError, which is a BaseException, so a timeout or a task.cancel() would
    # otherwise strand this span.
    open_model_span: Any = model_span
    # Everything that touches this span sits inside the try, including the content writes on both
    # sides of the call. Serialising conversation content raises on anything that is not
    # JSON-serialisable, and a raise outside the guard would leave this span open forever: only the
    # root gets failed, and nothing else knows the chat span exists.
    try:
        if capture_content:
            system_instructions, messages = split_input_messages(params["input"])
            set_input_content_attributes(
                model_span,
                capture_content,
                system_instructions=system_instructions,
                messages=messages,
                tool_definitions=tool_definitions,
            )

        response = await client.responses.create(**params)

        # Accounting before anything that can raise. The provider has already billed this turn, so a
        # later failure while serialising content must not lose the tokens: the root is the only span
        # a config-scoped cost query can read them from. `to_span_usage` of an absent bag is still a
        # real object, so a turn that completed without reported usage counts as reported: the call
        # happened, whatever the provider said.
        usage = to_span_usage(getattr(response, "usage", None))
        run_usage.add(usage)

        set_response_output_content(model_span, capture_content, response)
        finish_reason = finish_reason_of(response)
        response_model = getattr(response, "model", None) or model_name(config)
        finish_model_span(model_span, response_model, usage, finish_reason)
        open_model_span = None
    except Exception as exc:
        fail_span(model_span, exc)
        open_model_span = None
        raise
    finally:
        # Not an `except`: the whole point is the unwind an `except Exception` cannot see. A
        # cancelled turn still leaves its span exportable, ended ERROR with error.type cancelled.
        end_unfinished_spans(open_model_span)
    return response


def create_openai_messages_handler(
    *, capture_content: bool | None = None, max_retries: int | None = None
) -> ProviderHandler:
    """
    Creates a ``ProviderHandler`` for OpenAI (responses API).
    Requires ``openai`` to be installed as a peer dependency.

    Set *capture_content* to put prompts, model output, tool arguments and tool results on the
    emitted spans. ``None`` (the default) reads the process-wide default at invocation,
    which is on until ``configure`` turns it off. ``True`` or ``False`` overrides that default
    for this handler. Conversation content is PII. An explicit ``False`` emits only metadata,
    meaning models, token counts, timings and tool names.

    Set *max_retries* to change how many times the ``AsyncOpenAI`` client retries a failed
    request (a rate limit, a timeout, a 5xx) before the error reaches the handler. ``None`` (the
    default) leaves the client's own default of 2 in place. Raise it when many calls share one
    rate-limit window, as an evaluation run with many concurrent workers does: two retries is thin
    when a whole batch hits the same window at once. The retries happen inside the client, so a
    retried turn is still one ``chat`` span. Raises ``TypeError`` or ``ValueError`` when it is not
    a non-negative int.
    """
    report_usage(
        "openai-messages.createOpenAIMessagesHandler", PACKAGE_NAME, __version__
    )
    return _create_openai_messages_handler(
        capture_content=capture_content, max_retries=max_retries
    )


def _create_openai_messages_handler(
    *, capture_content: bool | None = None, max_retries: int | None = None
) -> ProviderHandler:
    """Non-reporting :func:`create_openai_messages_handler`, used by this package's wrappers."""
    max_retries = validate_max_retries(max_retries)
    content_override = capture_content
    import importlib

    openai_mod = importlib.import_module("openai")
    # Passed only when set, so an omitted value keeps the vendor default rather than a copy of it.
    client_options: dict[str, Any] = {}
    if max_retries is not None:
        client_options["max_retries"] = max_retries
    client = openai_mod.AsyncOpenAI(**client_options)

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
        # closed one without asking the span. A mock span answers `is_recording()` truthily, and
        # the test suites are built on mock spans.
        open_root_span: Any = span
        # Held for the same reason: a BaseException raised while a tool runs skips
        # `except Exception` entirely, and `finally` is then the only code that can close this span.
        open_tool_span: Any = None

        # Declared out here, not inside the `try`, so the failure path can still report the tokens
        # the run had already spent.
        run_usage = create_run_usage()

        try:
            tools = _build_tools(config.get("tools") or {}, tool_handlers or {})
            # A tool name in a model response is untrusted: resolve it only against what was
            # offered.
            offered = {tool["name"] for tool in tools}
            input_messages = _build_input_messages(config, user_input, vs, history)
            tool_definitions = to_tool_definitions(tools)

            root_system, root_messages = split_input_messages(input_messages)
            set_input_content_attributes(
                span,
                capture_content,
                system_instructions=root_system,
                messages=root_messages,
            )

            extra_params = _forwarded_parameters(config)
            params: dict[str, Any] = {
                **extra_params,
                "model": config["model"]["name"],
                "input": input_messages,
            }
            if tools:
                params["tools"] = tools
            if config.get("outputFormat"):
                params["text"] = {"format": _json_schema_format(config["outputFormat"])}

            response = await _run_model_turn(
                client,
                config,
                params,
                tool_definitions,
                capture_content=capture_content,
                parent=parent,
                run_usage=run_usage,
            )

            steps = 0
            while True:
                tool_calls = [
                    item
                    for item in (getattr(response, "output", None) or [])
                    if getattr(item, "type", None) == "function_call"
                ]
                if not tool_calls:
                    break

                if steps >= _MAX_STEPS:
                    raise RuntimeError(
                        f"Tool loop exceeded the maximum number of steps ({_MAX_STEPS})"
                    )
                steps += 1

                tool_outputs = []
                for tc in tool_calls:
                    tool_span = start_tool_span(tc.name, tc.call_id, parent)
                    open_tool_span = tool_span
                    set_tool_call_content_attributes(
                        tool_span,
                        capture_content,
                        arguments=tool_arguments(tc.arguments),
                    )
                    try:
                        args = json.loads(tc.arguments)
                        handler_fn = th.get(tc.name) if tc.name in offered else None
                        if not handler_fn or not callable(handler_fn):
                            raise ValueError(
                                f'No handler registered for tool "{tc.name}"'
                            )
                        result = (
                            await handler_fn(args)
                            if _is_coroutine(handler_fn)
                            else handler_fn(args)
                        )
                        # Inside the try on purpose. Serialising a tool result can raise, most easily
                        # when capture_content is on and the result is not JSON-serialisable, and a
                        # raise out here would leave this span open: nothing else knows it exists.
                        set_tool_call_content_attributes(
                            tool_span, capture_content, result=result
                        )
                        succeed_span(tool_span)
                        open_tool_span = None
                    except Exception as exc:
                        fail_span(tool_span, exc, error_type="tool_error")
                        open_tool_span = None
                        raise
                    tool_outputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": tc.call_id,
                            "output": tool_result_string(result),
                        }
                    )

                response = await _run_model_turn(
                    client,
                    config,
                    {
                        **extra_params,
                        "model": config["model"]["name"],
                        "previous_response_id": response.id,
                        "input": tool_outputs,
                    },
                    tool_definitions,
                    capture_content=capture_content,
                    parent=parent,
                    run_usage=run_usage,
                )

            output = getattr(response, "output_text", None) or ""
            set_output_content_attributes(
                span, capture_content, _final_output_messages(output)
            )
            response_model = getattr(response, "model", None) or model_name(config)
            finish_root_span(span, response_model, run_usage.total)
            succeed_span(span)
            open_root_span = None
            # Cache keys are deliberately omitted: OpenAI's input already includes them, and
            # `parse_usage` would otherwise fold them in a second time.
            return {
                "output": output,
                "usage": {
                    "input_tokens": run_usage.total.input,
                    "output_tokens": run_usage.total.output,
                },
            }
        except Exception as exc:
            # Report what the turns that did complete already cost. Falls back to the requested
            # model name rather than tracking the last answering model, matching the TypeScript
            # SDK's blocking failure path.
            if run_usage.reported:
                finish_root_span(span, model_name(config), run_usage.total)
            fail_span(span, exc)
            open_root_span = None
            raise
        finally:
            # Not an `except`: asyncio.CancelledError is a BaseException, so a timeout or a
            # task.cancel() never reaches the clause above. Without this the root is stranded, and
            # the root is the only span carrying the feature_flag event and the launchdarkly.*
            # attributes, so the whole run would vanish from AI Config Monitoring rather than show
            # as incomplete. Tool span first: it is a child, and a reader following the tree should
            # not meet a closed parent above an open child.
            if open_root_span is not None and run_usage.reported:
                # The turns that completed were billed, the same reason the failure path reports
                # them.
                finish_root_span(open_root_span, model_name(config), run_usage.total)
            if run_usage.reported:
                # config() tracks these tokens only when the run failed or was cancelled.
                _report_spent_usage(vs, run_usage.total)
            end_unfinished_spans(open_tool_span, open_root_span)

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
        ("OpenAI", "messages"),
        _call_impl,  # type: ignore[arg-type]
        _stream_impl,  # type: ignore[arg-type]
        capture_content=content_override,
    )


def _final_output_messages(output: str) -> list[SpanMessage]:
    return [
        SpanMessage(
            role="assistant", parts=[SpanMessagePart(type="text", content=output)]
        )
    ]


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
    """
    span = start_root_span(config, variables, capture_content=capture_content)
    parent = parent_context_of(span)

    ended: set[int] = set()
    open_model_span: Any = None
    # Tracked for the same reason as the model span: a BaseException raised while a tool runs skips
    # `except Exception` entirely, and `finally` is then the only code that can close this span.
    open_tool_span: Any = None
    # Outside the try, so the failure and abandonment paths can still report the spend and the
    # model that answered.
    run_usage = create_run_usage()
    last_response_model = model_name(config)

    # Distinguishes the two teardown reasons. A consumer that stops reading abandoned the
    # stream; a CancelledError means something cancelled the run, usually a timeout, and the
    # consumer chose nothing. The blocking path already tells these apart.
    cancelled = False
    emitter = TurnEmitter(capture_content=capture_content)
    try:
        tools = _build_tools(config.get("tools") or {}, tool_handlers or {})
        # A tool name in a model response is untrusted: resolve it only against what was offered.
        offered = {tool["name"] for tool in tools}
        input_messages = _build_input_messages(config, user_input, variables, history)
        tool_definitions = to_tool_definitions(tools)

        root_system, root_messages = split_input_messages(input_messages)
        set_input_content_attributes(
            span,
            capture_content,
            system_instructions=root_system,
            messages=root_messages,
        )

        full_output = ""
        previous_response_id: str | None = None
        current_input: Any = input_messages
        steps = 0
        item_to_call: dict[str, str] = {}

        while True:
            model_span = start_model_span(config, parent)
            open_model_span = model_span
            if capture_content:
                turn_system, turn_messages = split_input_messages(current_input)
                set_input_content_attributes(
                    model_span,
                    capture_content,
                    system_instructions=turn_system,
                    messages=turn_messages,
                    tool_definitions=tool_definitions,
                )

            extra_params = _forwarded_parameters(config)
            stream_params: dict[str, Any] = {
                **extra_params,
                "model": config["model"]["name"],
                "input": current_input,
            }
            if previous_response_id:
                stream_params["previous_response_id"] = previous_response_id
            # Tools are forwarded on every streaming turn, not only the first, unlike the blocking
            # path and unlike the TypeScript SDK. That difference predates this span work and
            # changes what the model is offered, not what the span reports, so it stays as it is.
            if tools:
                stream_params["tools"] = tools

            try:
                stream = client.responses.stream(**stream_params)
                async with stream as s:
                    async for event in s:
                        for rich in map_responses_event(event, emitter, item_to_call):
                            if rich.get("type") == "TEXT_MESSAGE_CONTENT":
                                full_output += rich.get("delta") or ""
                            yield rich

                    final_resp = await s.get_final_response()

                last_response_model = getattr(final_resp, "model", None) or model_name(
                    config
                )
                # Accumulated before anything that can raise. The provider has already billed this
                # turn, so a later content failure must not report the run as having spent less than
                # it did.
                usage = to_span_usage(getattr(final_resp, "usage", None))
                run_usage.add(usage)
                # Inside the guard for the same reason as the blocking path: a raise out here would
                # leave this span for `finally` to end as abandoned, which reads as a consumer who
                # walked away rather than as the failure it is.
                set_response_output_content(model_span, capture_content, final_resp)
                finish_reason = finish_reason_of(final_resp)
                finish_model_span(model_span, last_response_model, usage, finish_reason)
                open_model_span = None
            except Exception as exc:
                fail_span(model_span, exc, ended)
                open_model_span = None
                raise

            tool_calls = [
                item
                for item in (getattr(final_resp, "output", None) or [])
                if getattr(item, "type", None) == "function_call"
            ]
            if not tool_calls:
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

            previous_response_id = getattr(final_resp, "id", None)
            for tc in tool_calls:
                for rich in emitter.tool_start(str(tc.call_id), str(tc.name)):
                    yield rich
                for rich in emitter.tool_end(str(tc.call_id), arguments=tc.arguments):
                    yield rich
            for rich in emitter.end_text():
                yield rich
            tool_outputs = []
            for tc in tool_calls:
                tool_span = start_tool_span(tc.name, tc.call_id, parent)
                open_tool_span = tool_span
                set_tool_call_content_attributes(
                    tool_span, capture_content, arguments=tool_arguments(tc.arguments)
                )
                try:
                    args = json.loads(tc.arguments)
                    handler_fn = (
                        (tool_handlers or {}).get(tc.name)
                        if tc.name in offered
                        else None
                    )
                    if not handler_fn or not callable(handler_fn):
                        raise ValueError(f'No handler registered for tool "{tc.name}"')
                    result = (
                        await handler_fn(args)
                        if _is_coroutine(handler_fn)
                        else handler_fn(args)
                    )
                    # Inside the try on purpose. Serialising a tool result can raise, most easily
                    # when capture_content is on and the result is not JSON-serialisable, and a
                    # raise out here would leave this span open: nothing else knows it exists.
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
                # The model is sent tool_result_string(result). The stream reports that same text.
                for rich in emitter.tool_result(
                    str(tc.call_id), tool_result_string(result)
                ):
                    yield rich
                tool_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": tc.call_id,
                        "output": tool_result_string(result),
                    }
                )
            current_input = tool_outputs

        set_output_content_attributes(
            span, capture_content, _final_output_messages(full_output)
        )
        finish_root_span(span, last_response_model, run_usage.total)
        mark_ok(span)
        end_span_once(span, ended)

        yield {
            "type": "done",
            "output": full_output,
            "usage": {
                "input_tokens": run_usage.total.input,
                "output_tokens": run_usage.total.output,
            },
        }

    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception as exc:
        if open_model_span is not None:
            fail_span(open_model_span, exc, ended)
        if run_usage.reported:
            finish_root_span(span, last_response_model, run_usage.total)
        fail_span(span, exc, ended)
        for rich in emitter.end_text():
            yield rich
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
            finish_root_span(span, last_response_model, run_usage.total)
        if run_usage.reported:
            # config() tracks these tokens only when the run failed, was cancelled or was
            # abandoned.
            _report_spent_usage(variables, run_usage.total)
        end_span_once(span, ended, abandoned=True, cancelled=cancelled)


def openai_messages(
    config_key: str,
    user_input: str,
    context: LDContext,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper: creates a handler and calls config(...).invoke()."""
    # All three are lifted out of kwargs: capture_content and max_retries configure the handler,
    # variables belong to the invocation. Leaving any in would pass it to config(), which takes
    # none of them, so a caller asking for content on spans got a TypeError instead of content.
    report_usage("openai-messages.openaiMessages", PACKAGE_NAME, __version__)
    variables = kwargs.pop("variables", None)
    capture_content = kwargs.pop("capture_content", None)
    max_retries = kwargs.pop("max_retries", None)
    return _config(
        key=config_key,
        handler=_create_openai_messages_handler(
            capture_content=capture_content, max_retries=max_retries
        ),
        **kwargs,
    ).invoke(user_input, context, variables=variables)
