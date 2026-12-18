"""Amazon Bedrock agent handler built on Strands."""

from __future__ import annotations

import asyncio
import base64
import enum
import inspect
import json
import keyword
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

from pydantic import BaseModel, Field, create_model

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
    end_span_once,
    end_unfinished_spans,
    is_function_tool,
    parse_template,
    report_usage,
    set_input_content_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    text_message,
    tool_result_string,
)
from launchdarkly_ai_server.lifecycle import effective_capture_content

from ._version import PACKAGE_NAME, __version__
from .spans import (
    fail_span,
    finish_model_span,
    finish_root_span,
    mark_ok,
    model_id,
    parent_context_of,
    span_messages,
    start_model_span,
    start_root_span,
    start_tool_span,
    succeed_span,
    usage_of,
)

ModelOptions = Callable[[AiConfigRep], dict[str, Any]]


def _system_prompt(
    cfg: AiConfigRep,
    variables: dict[str, Any],
    *,
    include_output_format: bool = True,
) -> str | None:
    system: str | None
    if cfg.get("instructions"):
        system = parse_template(str(cfg["instructions"]), variables)
    else:
        systems = [
            str(message.get("content", ""))
            for message in cfg.get("messages") or []
            if message.get("role") == "system"
        ]
        system = parse_template("\n".join(systems), variables) if systems else None
    if include_output_format and cfg.get("outputFormat"):
        instruction = "Respond with valid JSON matching this schema:\n" + json.dumps(
            cfg["outputFormat"], separators=(",", ":")
        )
        system = f"{system}\n\n{instruction}" if system else instruction
    return system


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    target: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(target, dict):
            return None
        target = target.get(part.replace("~1", "/").replace("~0", "~"))
    return target if isinstance(target, dict) else None


def _union(annotations: list[Any]) -> Any:
    result = annotations[0]
    for annotation in annotations[1:]:
        result = result | annotation
    return result


def _annotation(schema: Any, root: dict[str, Any], name: str) -> Any:
    if not isinstance(schema, dict):
        return Any
    ref = schema.get("$ref")
    if isinstance(ref, str):
        target = _resolve_ref(ref, root)
        return _annotation(target, root, name) if target is not None else Any
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options:
            return _union(
                [
                    _annotation(option, root, f"{name}{index}")
                    for index, option in enumerate(options)
                ]
            )
    kind = schema.get("type")
    if isinstance(kind, list):
        return _union(
            [
                _annotation({**schema, "type": item}, root, f"{name}{index}")
                for index, item in enumerate(kind)
            ]
        )
    if kind == "object" or "properties" in schema:
        additional = schema.get("additionalProperties")
        if "properties" not in schema and isinstance(additional, dict):
            return dict[  # type: ignore[misc]
                str,
                _annotation(additional, root, f"{name}Value"),
            ]
        return _model_from_schema(schema, root, name)
    if kind == "array":
        items = schema.get("items")
        return (
            list[_annotation(items, root, f"{name}Item")]  # type: ignore[misc]
            if isinstance(items, dict)
            else list[Any]
        )
    return {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "null": type(None),
    }.get(str(kind), Any)


def _model_from_schema(
    schema: dict[str, Any], root: dict[str, Any], name: str
) -> type[BaseModel]:
    required = {str(item) for item in schema.get("required") or []}
    fields: dict[str, Any] = {}
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for index, (field_name, field_schema) in enumerate(properties.items()):
            annotation = _annotation(field_schema, root, f"{name}_{index}")
            description = (
                field_schema.get("description")
                if isinstance(field_schema, dict)
                else None
            )
            field_info = Field(description=description) if description else Field()
            fields[field_name] = (
                (annotation, field_info)
                if field_name in required
                else (annotation | None, Field(default=None, description=description))
            )
    return create_model(name, **fields)


def _structured_output_model(cfg: AiConfigRep) -> type[BaseModel] | None:
    """Build the Pydantic model Strands validates against, or None to fall back.

    The fallback is the same best-effort system instruction ``bedrock-messages`` uses: the
    installed Strands SDK may predate ``structured_output_model``, or the schema may not be an
    object this package can translate.
    """
    schema = cfg.get("outputFormat")
    if not isinstance(schema, dict):
        return None
    try:
        from strands import Agent

        if (
            "structured_output_model"
            not in inspect.signature(Agent.__init__).parameters
        ):
            return None
        root = dict(schema)
        if "$ref" in root:
            return None
        if root.get("type") in (None, "json_schema", "json"):
            root["type"] = "object"
        if root.get("type") != "object" and "properties" not in root:
            return None
        return _model_from_schema(root, root, "StructuredOutput")
    except Exception:
        return None


#: Strands passes text blocks through unfiltered and Converse rejects blank ones, so a turn
#: left with no text carries this placeholder: the provider's default for an empty user input.
_EMPTY_TEXT = "."


def _text_block(text: Any) -> dict[str, str]:
    value = str(text)
    return {"text": value if value.strip() else _EMPTY_TEXT}


def _native_content(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [_text_block(content)]
    if not isinstance(content, list):
        return [_text_block(content or "")]
    result: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = str(block.get("text", ""))
            if text.strip():
                result.append({"text": text})
        elif block.get("type") == "image":
            source = block.get("source") or {}
            image_format = (
                str(source.get("media_type", "image/png"))
                .rsplit("/", 1)[-1]
                .replace("jpg", "jpeg")
            )
            if source.get("type") == "base64":
                result.append(
                    {
                        "image": {
                            "format": image_format,
                            "source": {
                                "bytes": base64.b64decode(str(source.get("data", "")))
                            },
                        }
                    }
                )
            elif source.get("type") == "s3":
                result.append(
                    {
                        "image": {
                            "format": image_format,
                            "source": {"s3Location": {"uri": source.get("url", "")}},
                        }
                    }
                )
            elif source.get("type") == "url":
                raise ValueError(
                    "Bedrock does not accept remote image URLs; use base64 or s3"
                )
    return result or [_text_block("")]


def _prompt(
    cfg: AiConfigRep,
    user_input: str | None,
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None,
) -> str | list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if not cfg.get("instructions"):
        for message in cfg.get("messages") or []:
            if message.get("role") in ("user", "assistant"):
                messages.append(
                    {
                        "role": message["role"],
                        "content": [
                            _text_block(
                                parse_template(
                                    str(message.get("content", "")), variables
                                )
                            )
                        ],
                    }
                )
    for message in history or []:
        if message.get("role") in ("user", "assistant"):
            messages.append(
                {
                    "role": message["role"],
                    "content": _native_content(message.get("content", "")),
                }
            )
    if not messages:
        return _text_block(user_input or "")["text"]
    # Some Bedrock models reject adjacent user turns, so a non-empty input following a user
    # turn joins that turn as another text block rather than starting a new one.
    if user_input and messages[-1]["role"] == "user":
        messages[-1]["content"].append(_text_block(user_input))
    elif user_input or messages[-1]["role"] != "user":
        messages.append({"role": "user", "content": [_text_block(user_input or "")]})
    return messages


class _Omitted(enum.Enum):
    """Default for a declared-but-optional parameter the model left out.

    ``**kwargs`` cannot express optionality and a required field would reject a call that
    legitimately omits the argument. The wrapper drops this member again before invoking the
    handler, so it sees only the arguments the model actually sent. An enum rather than
    ``object()`` because Pydantic serialises it when building the discarded tool schema.
    """

    VALUE = "__launchdarkly_omitted__"


_OMITTED = _Omitted.VALUE


#: Property names Strands excludes from its validation model as framework-injected parameters.
#: They stay out of it here too rather than being renamed.
_STRANDS_SPECIAL_PARAMETERS = frozenset({"agent", "self", "cls"})


def _tool_signature(parameters: Any) -> tuple[inspect.Signature, dict[str, str]]:
    """A signature naming the config's declared tool parameters.

    Strands derives the tool's Pydantic validation model from the wrapper's signature, while the
    wire ``inputSchema`` is the config's own. A ``**kwargs`` wrapper validates as one required
    field named ``kwargs`` and so rejects every real model-driven call; mirroring the declared
    properties makes the validation model and the advertised schema agree.

    Pydantic rejects some valid identifiers as field names (``_id``, and names shadowing
    ``BaseModel`` members), so every declared name becomes a synthetic field aliased back to it.
    The returned map restores the declared names before the handler is called.
    """
    schema = parameters if isinstance(parameters, dict) else {}
    required = set(schema.get("required") or ())
    names = list(schema.get("properties") or {})
    fields: list[inspect.Parameter] = []
    restored: dict[str, str] = {}
    taken = set(names)
    for index, name in enumerate(names):
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"'{name}' is not a valid parameter name")
        default: Any
        if name in _STRANDS_SPECIAL_PARAMETERS:
            field_name = name
            default = inspect.Parameter.empty if name in required else _OMITTED
        else:
            field_name = f"ld_parameter_{index}"
            while field_name in taken:
                field_name += "_"
            taken.add(field_name)
            restored[field_name] = name
            default = Field(default=... if name in required else _OMITTED, alias=name)
        fields.append(
            inspect.Parameter(
                field_name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=Any,
            )
        )
    return inspect.Signature(fields), restored


def _tool_executor(handler: Any, parameters: Any) -> Any:
    # A closure rather than a bound default arg: Strands builds the tool's Pydantic model from
    # the wrapper's signature, which rejects private parameter names like ``_handler``.
    signature, restored = _tool_signature(parameters)

    async def execute(**kwargs: Any) -> str:
        args = {
            restored.get(key, key): value
            for key, value in kwargs.items()
            if value is not _OMITTED
        }
        value = handler(args)
        value = await value if inspect.isawaitable(value) else value
        return tool_result_string(value)

    execute.__signature__ = signature  # type: ignore[attr-defined]
    return execute


def _tools(cfg: AiConfigRep, handlers: dict[str, Any]) -> list[Any]:
    from strands import tool

    result = []
    for name, definition in (cfg.get("tools") or {}).items():
        handler = handlers.get(name)
        if not is_function_tool(handler, name):
            continue
        options: dict[str, Any] = {
            "name": name,
            "inputSchema": definition.get("parameters") or {},
        }
        if definition.get("description"):
            options["description"] = definition["description"]
        result.append(
            tool(**options)(_tool_executor(handler, definition.get("parameters")))
        )
    return result


#: ``model.parameters`` keys forwarded to ``BedrockModel``. Everything else is dropped, including
#: ``model.custom``, connection settings, and guardrail configuration.
_BEDROCK_MODEL_PARAMETER_ALIASES = {
    "max_tokens": "max_tokens",
    "maxTokens": "max_tokens",
    "temperature": "temperature",
    "top_p": "top_p",
    "topP": "top_p",
    "stop_sequences": "stop_sequences",
    "stopSequences": "stop_sequences",
}
_BEDROCK_MODEL_FORWARDED_KEYS = frozenset(_BEDROCK_MODEL_PARAMETER_ALIASES)


def _model_config(cfg: AiConfigRep) -> dict[str, Any]:
    parameters = cfg.get("model", {}).get("parameters") or {}
    return {
        target: parameters[source]
        for source, target in _BEDROCK_MODEL_PARAMETER_ALIASES.items()
        if source in parameters
    }


def _result_usage(result: Any) -> dict[str, Any]:
    metrics = getattr(result, "metrics", None)
    usage = getattr(metrics, "accumulated_usage", None)
    return dict(usage) if isinstance(usage, dict) else {}


def _result_text(result: Any) -> str:
    message = getattr(result, "message", None)
    if not isinstance(message, dict):
        return str(result or "")
    content = message.get("content") or []
    return "".join(
        str(block.get("text", "")) for block in content if isinstance(block, dict)
    )


class _RunSpans:
    def __init__(self, parent: Any, capture_content: bool) -> None:
        self.parent = parent
        self.capture_content = capture_content
        self.open_model_span: Any = None
        self.open_tool_spans: dict[str, Any] = {}
        self.span_usage = SpanUsage()
        self.reported = False

    def add_usage(self, usage: Any) -> SpanUsage:
        _, span = usage_of(usage)
        if isinstance(usage, dict):
            self.reported = True
            self.span_usage.input += span.input
            self.span_usage.output += span.output
            self.span_usage.cache_read += span.cache_read
            self.span_usage.cache_creation += span.cache_creation
        return span

    def register_hooks(self, registry: Any, **_kwargs: Any) -> None:
        from strands.hooks.events import AfterToolCallEvent, BeforeToolCallEvent

        registry.add_callback(BeforeToolCallEvent, self.before)
        registry.add_callback(AfterToolCallEvent, self.after)

    def before(self, event: Any) -> None:
        use = event.tool_use
        call_id = str(use.get("toolUseId", ""))
        span = start_tool_span(str(use.get("name", "")), call_id, self.parent)
        self.open_tool_spans[call_id] = span
        set_tool_call_content_attributes(
            span, self.capture_content, arguments=use.get("input")
        )

    def after(self, event: Any) -> None:
        call_id = str(event.tool_use.get("toolUseId", ""))
        span = self.open_tool_spans.get(call_id)
        if event.exception is not None:
            fail_span(span, event.exception, error_type="tool_error")
            self.open_tool_spans.pop(call_id, None)
            return
        try:
            set_tool_call_content_attributes(
                span, self.capture_content, result=event.result
            )
            succeed_span(span)
            self.open_tool_spans.pop(call_id, None)
        except Exception as exc:
            fail_span(span, exc, error_type="tool_error")
            self.open_tool_spans.pop(call_id, None)
            raise

    def close_open_spans(self, error: BaseException) -> None:
        """Fail child spans still open when Strands raises."""
        for span in self.open_tool_spans.values():
            fail_span(span, error, error_type="tool_error")
        self.open_tool_spans.clear()
        if self.open_model_span is not None:
            fail_span(self.open_model_span, error)
            self.open_model_span = None

    def abandon_open_spans(self, ended: set[int], cancelled: bool = False) -> None:
        """End interrupted stream children without marking them as errors."""
        for span in self.open_tool_spans.values():
            end_span_once(span, ended, abandoned=True, cancelled=cancelled)
        self.open_tool_spans.clear()
        if self.open_model_span is not None:
            end_span_once(
                self.open_model_span,
                ended,
                abandoned=True,
                cancelled=cancelled,
            )
            self.open_model_span = None

    def cancel_open_spans(self) -> None:
        """End blocking-run children skipped by CancelledError."""
        end_unfinished_spans(
            *self.open_tool_spans.values(),
            self.open_model_span,
        )
        self.open_tool_spans.clear()
        self.open_model_span = None


def _instrument_model(
    model: Any,
    cfg: AiConfigRep,
    spans: _RunSpans,
) -> None:
    original = model.stream

    async def stream(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        messages = args[0] if args else kwargs.get("messages") or []
        system_prompt = args[2] if len(args) > 2 else kwargs.get("system_prompt")
        span = start_model_span(cfg, spans.parent)
        spans.open_model_span = span
        usage_data: dict[str, Any] | None = None
        reason: str | None = None
        text = ""
        content: list[dict[str, Any]] = []
        try:
            if spans.capture_content:
                set_input_content_attributes(
                    span,
                    True,
                    system_instructions=system_prompt,
                    messages=(
                        span_messages(messages) if isinstance(messages, list) else []
                    ),
                )
            async for event in original(*args, **kwargs):
                if isinstance(event, dict):
                    if "metadata" in event:
                        usage_data = event["metadata"].get("usage") or {}
                    if "messageStop" in event:
                        reason = event["messageStop"].get("stopReason")
                    delta = (event.get("contentBlockDelta") or {}).get("delta") or {}
                    if "text" in delta:
                        text += str(delta["text"])
                    start = (event.get("contentBlockStart") or {}).get("start") or {}
                    if "toolUse" in start:
                        content.append({"toolUse": start["toolUse"]})
                yield event
            if text:
                content.insert(0, {"text": text})
            turn_usage = spans.add_usage(usage_data)
            if spans.capture_content:
                set_output_content_attributes(
                    span,
                    True,
                    [
                        SpanMessage(
                            role="assistant",
                            parts=span_messages(
                                [{"role": "assistant", "content": content}]
                            )[0].parts
                            if content
                            else [SpanMessagePart(type="text", content=text)],
                            finish_reason=reason,
                        )
                    ],
                )
            finish_model_span(span, cfg, turn_usage, reason)
            spans.open_model_span = None
        except Exception as exc:
            fail_span(span, exc)
            spans.open_model_span = None
            raise

    model.stream = stream


def _build_agent(
    cfg: AiConfigRep,
    handlers: dict[str, Any],
    variables: dict[str, Any],
    *,
    client: Any,
    boto_session: Any,
    api_key: str | None,
    region: str | None,
    model_options: ModelOptions | None,
    parent: Any,
    capture_content: bool,
    structured_output_model: type[BaseModel] | None = None,
    include_output_format: bool = True,
) -> tuple[Any, str | None, _RunSpans]:
    from strands import Agent
    from strands.models import BedrockModel

    options = dict(model_options(cfg) or {}) if model_options else {}
    options.update(_model_config(cfg))
    options["model_id"] = model_id(cfg)
    if client is None:
        if boto_session is not None:
            options["boto_session"] = boto_session
        if region:
            options["region_name"] = region
        # Per-client bearer auth: Strands' BedrockModel applies the API key to the client it
        # builds, so the token never enters the process environment.
        if api_key:
            options["api_key"] = api_key

    model = BedrockModel(**options)
    if client is not None:
        model.client = client
    run_spans = _RunSpans(parent, capture_content)
    _instrument_model(model, cfg, run_spans)
    system = _system_prompt(cfg, variables, include_output_format=include_output_format)
    agent_options: dict[str, Any] = {
        "model": model,
        "system_prompt": system,
        "tools": _tools(cfg, handlers),
        "hooks": [run_spans],
        "callback_handler": None,
    }
    if structured_output_model is not None:
        agent_options["structured_output_model"] = structured_output_model
    agent = Agent(**agent_options)
    return agent, system, run_spans


def create_bedrock_agents_handler(
    *,
    client: Any = None,
    boto_session: Any = None,
    api_key: str | None = None,
    region: str | None = None,
    model_options: ModelOptions | None = None,
    capture_content: bool | None = None,
) -> ProviderHandler:
    """Create a Strands Agent backed by BedrockModel."""
    report_usage("bedrock-agents.createBedrockAgentsHandler", PACKAGE_NAME, __version__)
    return _create_bedrock_agents_handler(
        client=client,
        boto_session=boto_session,
        api_key=api_key,
        region=region,
        model_options=model_options,
        capture_content=capture_content,
    )


def _create_bedrock_agents_handler(
    *,
    client: Any = None,
    boto_session: Any = None,
    api_key: str | None = None,
    region: str | None = None,
    model_options: ModelOptions | None = None,
    capture_content: bool | None = None,
) -> ProviderHandler:
    """Non-reporting :func:`create_bedrock_agents_handler`, used by this package's wrappers."""

    async def invoke(
        cfg: AiConfigRep,
        user_input: str | None = None,
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        capture = effective_capture_content(capture_content)
        values = variables or {}
        prompt = _prompt(cfg, user_input, values, history)
        root = start_root_span(cfg, values, capture_content=capture)
        open_root: Any = root
        parent = parent_context_of(root)
        run_spans: _RunSpans | None = None
        structured_model = _structured_output_model(cfg)
        try:
            agent, system, run_spans = _build_agent(
                cfg,
                dict(tool_handlers or {}),
                values,
                client=client,
                boto_session=boto_session,
                api_key=api_key,
                region=region,
                model_options=model_options,
                parent=parent,
                capture_content=capture,
                structured_output_model=structured_model,
                include_output_format=structured_model is None,
            )
            set_input_content_attributes(
                root,
                capture,
                system_instructions=system,
                messages=[text_message("user", prompt)]
                if isinstance(prompt, str)
                else span_messages(prompt),
            )
            result = await agent.invoke_async(prompt)
            output = _result_text(result)
            structured = getattr(result, "structured_output", None)
            if structured_model is not None and structured is not None:
                output = str(structured.model_dump_json())
            result_usage = _result_usage(result)
            raw, span_usage = usage_of(result_usage)
            if not result_usage and run_spans.reported:
                span_usage = run_spans.span_usage
            set_output_content_attributes(
                root, capture, [text_message("assistant", output)]
            )
            finish_root_span(root, cfg, span_usage)
            succeed_span(root)
            open_root = None
            return {"output": output, "usage": raw}
        except Exception as exc:
            if run_spans is not None:
                run_spans.close_open_spans(exc)
                if run_spans.reported:
                    finish_root_span(root, cfg, run_spans.span_usage)
            fail_span(root, exc)
            open_root = None
            raise
        finally:
            if run_spans is not None:
                if open_root is not None and run_spans.reported:
                    # A cancellation skips the `except` above; the completed turns were billed.
                    finish_root_span(open_root, cfg, run_spans.span_usage)
                if run_spans.reported:
                    # config() tracks these tokens only when the run failed or was cancelled.
                    _report_spent_usage(values, run_spans.span_usage)
                run_spans.cancel_open_spans()
            end_unfinished_spans(open_root)

    async def stream(
        cfg: AiConfigRep,
        user_input: str | None = None,
        tool_handlers: Mapping[str, Callable[..., Any] | NativeTool] | None = None,
        variables: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        capture = effective_capture_content(capture_content)
        values = variables or {}
        prompt = _prompt(cfg, user_input, values, history)
        root = start_root_span(cfg, values, capture_content=capture)
        parent = parent_context_of(root)
        ended: set[int] = set()
        run_spans: _RunSpans | None = None
        cancelled = False
        try:
            agent, system, run_spans = _build_agent(
                cfg,
                dict(tool_handlers or {}),
                values,
                client=client,
                boto_session=boto_session,
                api_key=api_key,
                region=region,
                model_options=model_options,
                parent=parent,
                capture_content=capture,
                include_output_format=False,
            )
            set_input_content_attributes(
                root,
                capture,
                system_instructions=system,
                messages=[text_message("user", prompt)]
                if isinstance(prompt, str)
                else span_messages(prompt),
            )
            output = ""
            final_result: Any = None
            async for event in agent.stream_async(prompt):
                if isinstance(event, dict) and isinstance(event.get("data"), str):
                    text = event["data"]
                    output += text
                    yield {"type": "chunk", "text": text}
                if isinstance(event, dict) and event.get("result") is not None:
                    final_result = event["result"]
            if final_result is not None:
                output = _result_text(final_result) or output
            raw, span_usage = usage_of(
                _result_usage(final_result) if final_result is not None else {}
            )
            if (
                (final_result is None or not _result_usage(final_result))
                and run_spans is not None
                and run_spans.reported
            ):
                span_usage = run_spans.span_usage
            set_output_content_attributes(
                root, capture, [text_message("assistant", output)]
            )
            finish_root_span(root, cfg, span_usage)
            mark_ok(root)
            end_span_once(root, ended)
            yield {"type": "done", "output": output, "usage": raw}
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as exc:
            if run_spans is not None:
                run_spans.close_open_spans(exc)
                if run_spans.reported:
                    finish_root_span(root, cfg, run_spans.span_usage)
            fail_span(root, exc, ended)
            raise
        finally:
            if run_spans is not None and run_spans.reported:
                _report_spent_usage(values, run_spans.span_usage)
            if run_spans is not None and root is not None and id(root) not in ended:
                if run_spans.reported:
                    finish_root_span(root, cfg, run_spans.span_usage)
                run_spans.abandon_open_spans(ended, cancelled=cancelled)
            end_span_once(
                root,
                ended,
                abandoned=True,
                cancelled=cancelled,
            )

    return _create_handler(
        ("Bedrock", "agent"),
        invoke,
        stream,
        capture_content=capture_content,
    )


def bedrock_agents(
    config_key: str,
    user_input: str,
    context: LDContext,
    **kwargs: Any,
) -> Any:
    """Invoke a LaunchDarkly AI config using a Strands Bedrock agent."""
    report_usage("bedrock-agents.bedrockAgents", PACKAGE_NAME, __version__)
    variables = kwargs.pop("variables", None)
    factory_keys = (
        "client",
        "boto_session",
        "api_key",
        "region",
        "model_options",
        "capture_content",
    )
    factory = {key: kwargs.pop(key) for key in factory_keys if key in kwargs}
    return _config(
        key=config_key,
        handler=_create_bedrock_agents_handler(**factory),
        **kwargs,
    ).invoke(user_input, context, variables=variables)
