"""
OpenAI Agents handler — uses the openai-agents SDK (``agents`` package).
Mirrors the TypeScript @launchdarkly/ai-openai-agents handler.

Span construction lives in ``spans.py``. This module drives the ``agents`` SDK's own ``Runner``
and reports each per-turn and per-tool-call boundary the SDK gives us, through ``RunHooks``.

The TypeScript handler intercepts model calls by wrapping the Agents SDK's ``Model`` /
``ModelProvider`` interfaces (``SpanningModel`` / ``SpanningModelProvider``) and tool calls by
listening for the ``Agent``'s ``agent_tool_start`` / ``agent_tool_end`` events. The Python
``agents`` SDK exposes the same two boundaries more directly, as ``RunHooks`` callbacks
(``on_llm_start`` / ``on_llm_end`` for a model turn, ``on_tool_start`` / ``on_tool_end`` for a tool
call), and both fire identically on the blocking and the streaming path. Using them is simpler than
building a parallel ``Model`` wrapper and produces the same span tree, because ``Model.get_response``
in this SDK discards the same information (see ``spans.derive_finish_reason``) no matter which
interface intercepts it.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

from launchdarkly_ai_server import (
    AiConfigRep,
    LDContext,
    NativeTool,
    ProviderHandler,
    RunUsage,
    SpanUsage,
    _config,
    _create_handler,
    _report_spent_usage,
    compose_history,
    content_to_text,
    create_run_usage,
    end_span_once,
    end_unfinished_spans,
    image_block_to_url,
    is_function_tool,
    parse_template,
    report_usage,
    set_input_content_attributes,
    set_output_content_attributes,
    set_tool_call_content_attributes,
    text_message,
    tool_result_string,
)
from launchdarkly_ai_server.agui import TurnEmitter
from launchdarkly_ai_server.lifecycle import effective_capture_content
from launchdarkly_ai_server.parameter_forwarding import select_forwarded_parameters
from launchdarkly_ai_server.responses import map_responses_event
from launchdarkly_ai_server.utils import model_parameters, to_handler_usage

from ._version import PACKAGE_NAME, __version__
from .spans import (
    derive_finish_reason,
    fail_span,
    finish_model_span,
    finish_root_span,
    mark_ok,
    parent_context_of,
    start_model_span,
    start_root_span,
    start_tool_span,
    succeed_span,
    to_request_span_messages,
    to_response_span_messages,
    to_span_usage,
    to_tool_definitions,
    tool_arguments,
)

try:
    # The `agents` SDK validates that anything passed as `hooks=` is a `RunHooksBase` instance, so
    # `_SpanningHooks` below has to actually subclass it rather than merely duck-type it. Imported
    # once at module load, unlike the rest of this handler's dynamic `importlib.import_module`
    # calls, because a class statement needs its base at class-definition time.
    from agents.lifecycle import RunHooksBase as _RunHooksBase
except ImportError:  # pragma: no cover - `agents` is a hard dependency of this package
    _RunHooksBase = object  # type: ignore[assignment,misc]

#: Every field ``agents.ModelSettings`` declares, classified by hand into exactly one of: forwarded
#: (below) or excluded. ``ModelSettings`` has no handler-owned fields: ``model`` and ``max_turns``
#: live outside it (on ``Agent``/``Runner.run``; ``max_turns`` is read separately for the run).
#: ``TestModelSettingsAcceptsExactlyTheseFields`` in this package's tests asserts this
#: classification stays exhaustive as the SDK's own dataclass changes.
#:
#: This is the cross-SDK list for OpenAI Agents, less the two keys that
#: are not ``ModelSettings`` fields: ``max_turns`` goes to the run, and ``text`` is read only for
#: ``text.verbosity``, which becomes ``verbosity`` (see :func:`_apply_text_verbosity`).
_MODEL_SETTINGS_FORWARDED_KEYS = frozenset(
    {
        "frequency_penalty",
        "max_tokens",
        "parallel_tool_calls",
        "presence_penalty",
        "reasoning",
        "temperature",
        "tool_choice",
        "top_p",
        "verbosity",
    }
)

#: Forwarded keys whose value must be an object. A config value of any other type is malformed
#: and dropped rather than passed to ``ModelSettings``.
_MODEL_SETTINGS_MAPPING_KEYS = frozenset({"reasoning"})

#: Declared by ``ModelSettings`` but never forwarded, and why:
#: * ``context_management``, ``truncation``: server-side state. They trim or compact conversation
#:   state the server keeps.
#: * ``store``, ``prompt_cache_retention``: data retention. They decide whether, and for how long,
#:   the request and its cache stay on the server.
#: * ``metadata``: identity and attribution.
#: * ``include_usage``: runtime wiring. It changes how usage is reported back to the handler.
#: * ``response_include``, ``top_logprobs``: API-shape switch. They add output the handler does not
#:   read.
#: * ``retry``: client/connection configuration, an HTTP retry count.
#: * ``extra_headers``, ``extra_query``, ``extra_body``, ``extra_args``: raw HTTP/request overrides.
#:
#: Named for the drift test and for review, not read at runtime: the forwarded list above already
#: leaves these out, so nothing needs to subtract them again.
_MODEL_SETTINGS_EXCLUDED_KEYS = frozenset(
    {
        "context_management",
        "truncation",
        "store",
        "prompt_cache_retention",
        "metadata",
        "include_usage",
        "response_include",
        "top_logprobs",
        "retry",
        "extra_headers",
        "extra_query",
        "extra_body",
        "extra_args",
    }
)


def _apply_text_verbosity(params: dict[str, Any]) -> dict[str, Any]:
    """Moves ``text.verbosity`` to ``ModelSettings``'s top-level ``verbosity`` and drops the rest
    of ``text``. An explicit ``text.verbosity`` wins over a top-level ``verbosity``, as in the JS
    SDK, and a ``text`` that is not an object is malformed and dropped.
    """
    text = params.pop("text", None)
    if isinstance(text, Mapping) and "verbosity" in text:
        params["verbosity"] = text["verbosity"]
    return params


#: The ``reasoning`` sub-keys forwarded, the same two the JS SDK keeps.
_REASONING_KEYS = ("effort", "summary")


def _rebuild_reasoning(params: dict[str, Any]) -> dict[str, Any]:
    """Rebuilds a forwarded ``reasoning`` object as the SDK's own ``Reasoning`` type, the type
    ``ModelSettings`` declares, keeping only ``effort`` and ``summary`` as the JS SDK does. Any
    other sub-key is dropped, and so is a ``reasoning`` with neither. A ``reasoning`` whose
    ``effort`` or ``summary`` the ``Reasoning`` type rejects is malformed and dropped too, rather
    than failing the run while the Agent is built.
    """
    reasoning = params.pop("reasoning", None)
    if not isinstance(reasoning, Mapping):
        return params
    kept = {k: reasoning[k] for k in _REASONING_KEYS if k in reasoning}
    if kept:
        from openai.types.shared import Reasoning
        from pydantic import ValidationError

        try:
            params["reasoning"] = Reasoning(**kept)
        except ValidationError:
            pass
    return params


def _drop_non_string_tool_choice(params: dict[str, Any]) -> dict[str, Any]:
    """Drops a ``tool_choice`` that is not a string. ``ModelSettings`` takes a mode (``auto``,
    ``required``, ``none``) or a tool name; its only other shape is an ``MCPToolChoice`` object,
    which a config cannot express, so an object such as ``{"type": "auto"}`` would fail
    ``ModelSettings`` validation. The JS SDK drops a non-string ``toolChoice`` the same way.
    """
    if "tool_choice" in params and not isinstance(params["tool_choice"], str):
        del params["tool_choice"]
    return params


def _model_settings_parameters(config: AiConfigRep) -> dict[str, Any]:
    """The config's ``model.parameters`` that become ``ModelSettings`` fields. The handler and the
    native graph both call this, so they forward the same keys. ``max_turns`` is not among them:
    it is a ``Runner.run`` option, read separately for the run.
    """
    return _drop_non_string_tool_choice(
        _rebuild_reasoning(
            select_forwarded_parameters(
                _apply_text_verbosity(model_parameters(config)),
                _MODEL_SETTINGS_FORWARDED_KEYS,
                mapping_keys=_MODEL_SETTINGS_MAPPING_KEYS,
            )
        )
    )


def _build_agent_tools(
    config_tools: dict[str, Any],
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
) -> list[Any]:
    import importlib

    agents_mod = importlib.import_module("agents")
    FunctionTool = agents_mod.FunctionTool

    result = []
    for name, tool_cfg in config_tools.items():
        # Only a config tool with a function handler is offered: a missing handler or a
        # NativeTool never reaches the model.
        if not is_function_tool(tool_handlers.get(name), name):
            continue

        # on_invoke_tool receives (ToolContext, json_args_str); decode and dispatch.
        async def _execute(_ctx: Any, args_str: str, _name: str = name) -> str:
            handler = tool_handlers.get(_name)
            if not handler or not callable(handler):
                raise ValueError(f'No handler registered for tool "{_name}"')
            try:
                args = json.loads(args_str) if args_str else {}
            except (json.JSONDecodeError, ValueError):
                args = {}
            # Accept a sync or an async tool handler.
            res = handler(args)
            if inspect.isawaitable(res):
                res = await res
            return tool_result_string(res)

        t = FunctionTool(
            name=name,
            description=tool_cfg.get("description", "") or "",
            params_json_schema=tool_cfg.get("parameters")
            or {"type": "object", "properties": {}},
            on_invoke_tool=_execute,
            # Send the config's schema as given, matching native_graph and TypeScript (`strict: false`).
            # Strict mode would make every property required and reject additionalProperties.
            strict_json_schema=False,
        )
        result.append(t)
    return result


def _parse_message_content(content: Any, variables: dict[str, Any]) -> Any:
    """Apply templates to text content while preserving structured blocks."""
    return parse_template(content, variables) if isinstance(content, str) else content


def _to_openai_agent_items(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map LaunchDarkly canonical turns to OpenAI Agents input items."""
    items: list[dict[str, Any]] = []
    for turn in turns:
        role = turn["role"]
        content = turn["content"]
        if role == "assistant":
            items.append({"role": "assistant", "content": content_to_text(content)})
            continue

        blocks = (
            content
            if isinstance(content, list)
            else [{"type": "text", "text": content}]
        )
        parts: list[dict[str, Any]] = []
        for block in blocks:
            if block.get("type") == "image":
                parts.append(
                    {"type": "input_image", "image_url": image_block_to_url(block)}
                )
            elif block.get("type") == "text":
                parts.append({"type": "input_text", "text": block.get("text", "")})
        items.append({"role": "user", "content": parts})
    return items


def _prompt_to_text(prompt: str | list[dict[str, Any]]) -> str:
    return prompt if isinstance(prompt, str) else json.dumps(prompt)


def _build_agent_and_prompt(
    config: AiConfigRep,
    user_input: str | None,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    code_agent: Any = None,
) -> tuple[Any, str | list[dict[str, Any]], str | None]:
    """The agent and prompt for one run of *config*.

    With *code_agent*, the agent is a copy of it with *config* applied by the same
    mapping ``resolve_openai_agent`` uses, so the code's tools, guardrails and
    output type are what runs. Without it, the agent is built from *config*.
    """
    import importlib

    agents_mod = importlib.import_module("agents")
    Agent = agents_mod.Agent

    safe_input = user_input or ""
    instructions: str | None = None
    prompt: str | list[dict[str, Any]] = safe_input

    config_messages = config.get("messages") or []
    parsed_messages = [
        {
            **message,
            "content": _parse_message_content(message.get("content", ""), variables),
        }
        for message in config_messages
    ]

    if config.get("instructions"):
        instructions = parse_template(config["instructions"], variables)
    elif parsed_messages:
        system_msgs = [m for m in parsed_messages if m.get("role") == "system"]
        conv_msgs = [m for m in parsed_messages if m.get("role") != "system"]
        if system_msgs:
            instructions = "\n".join(content_to_text(m["content"]) for m in system_msgs)
        conv_history = "\n".join(content_to_text(m["content"]) for m in conv_msgs)
        prompt = f"{conv_history}\n\n{safe_input}" if conv_history else safe_input

    if history:
        # When config.instructions is set, config.messages conversation turns are
        # ignored (see the no-history branches above), so history composition must
        # not resurrect them — mirror that priority here.
        config_history_messages = (
            []
            if config.get("instructions")
            else [
                message
                for message in parsed_messages
                if message.get("role") != "system"
            ]
        )
        turns = compose_history(
            history=history,
            user_input=user_input,
            config_messages=config_history_messages,
        )
        prompt = _to_openai_agent_items(turns)

    if code_agent is not None:
        return (
            _apply_to_code_agent(code_agent, config, tool_handlers, variables),
            prompt,
            instructions,
        )

    tools = _build_agent_tools(config.get("tools") or {}, tool_handlers)

    # `outputFormat` is not wired into `Agent(output_type=...)` here, matching this handler's
    # pre-existing behaviour (and unlike the TypeScript handler, which does wire it): the Python
    # Agents SDK requires a concrete Python type for `output_type`, not a raw JSON Schema dict (see
    # `utils._build_output_type`'s docstring). Fixing that gap is a "what is sent to the model"
    # change, not a telemetry one, so it is left alone. `_call_impl` still returns the parsed
    # `final_output` object as-is when `outputFormat` is configured, matching the pre-existing
    # return-shape contract.
    # `max_turns` is a `Runner.run` option, not a `ModelSettings` field, so the filter drops it here
    # and the run call reads it separately.
    model_settings_params = _model_settings_parameters(config)
    agent = Agent(
        name="assistant",
        model=config.get("model", {}).get("name", "gpt-4o"),
        **(
            {"model_settings": agents_mod.ModelSettings(**model_settings_params)}
            if model_settings_params
            else {}
        ),
        **({"instructions": instructions} if instructions else {}),
        **({"tools": tools} if tools else {}),
    )
    return agent, prompt, instructions


def _apply_to_code_agent(
    code_agent: Any,
    config: AiConfigRep,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    variables: dict[str, Any],
) -> Any:
    """A copy of *code_agent* with *config* applied. Raises ``ValueError`` when the
    config's provider is not one this package can run."""
    from launchdarkly_ai_server.code_defined import _CannotRun

    from .mapping import _variation_changes

    ld = variables.get("__ld") if isinstance(variables, dict) else None
    try:
        changes = _variation_changes(
            code_agent,
            config,
            variables,
            tool_handlers,
            config_key=str((ld or {}).get("configKey") or ""),
            variation_key=(ld or {}).get("variationKey"),
        )
    except _CannotRun as err:
        raise ValueError(f"The config cannot run on the given agent: {err}") from err
    return code_agent.clone(**changes)


class _SpanningHooks(_RunHooksBase):
    """Opens and closes one ``chat`` span per model turn and one ``execute_tool`` span per tool
    call, all parented to the root's context.

    Subclasses ``agents.RunHooksBase``: the ``Runner`` validates that ``hooks=`` is an instance of
    it before running, so a merely duck-typed object is rejected outright.

    Owns the run's usage accumulator too, so a run that raises mid-flight still has the completed
    turns' spend somewhere the caller can read it from, via :attr:`run_usage`.
    """

    def __init__(
        self,
        config: AiConfigRep,
        parent: Any,
        capture_content: bool,
        run_usage: Any,
    ) -> None:
        self.config = config
        self.parent = parent
        self.capture_content = capture_content
        self.run_usage = run_usage
        self.open_model_span: Any = None
        self.open_tool_spans: dict[str, Any] = {}
        self.emitter = TurnEmitter(capture_content=capture_content)
        self.pending: list[dict[str, Any]] = []
        self.item_to_call: dict[str, str] = {}

    async def on_llm_start(
        self, context: Any, agent: Any, system_prompt: str | None, input_items: Any
    ) -> None:
        # Text is closed from response.created, in the order the consumer
        # reads raw events. Closing here runs ahead of unread deltas and
        # splits one turn across two messages.
        span = start_model_span(self.config, self.parent)
        self.open_model_span = span
        if self.capture_content:
            set_input_content_attributes(
                span,
                self.capture_content,
                system_instructions=system_prompt,
                messages=to_request_span_messages(input_items),
                tool_definitions=to_tool_definitions(getattr(agent, "tools", []) or []),
            )

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        span = self.open_model_span
        self.open_model_span = None
        output = getattr(response, "output", None) or []
        finish_reason = derive_finish_reason(output)
        usage = to_span_usage(getattr(response, "usage", None))
        # Accounting before the span, and not conditional on it. run_usage is what the caller gets
        # back as its usage bag and what LaunchDarkly's own metrics bill from, and neither depends on
        # a span existing. Returning early here dropped the tokens of every turn on an install
        # without the otel extra, which is a billing figure rather than a telemetry one.
        self.run_usage.add(usage)
        if span is None:
            return
        # Popped above, so close_open_spans can no longer reach this span: whatever happens next,
        # this method has to end it. Serialising conversation content raises on anything that is not
        # JSON-serialisable, and a raise here would otherwise leak the span with nothing tracking it.
        # The langchain-agents callback guards the identical shape for the identical reason.
        try:
            if self.capture_content:
                set_output_content_attributes(
                    span,
                    self.capture_content,
                    to_response_span_messages(output, finish_reason),
                )
            finish_model_span(span, self.config, usage, finish_reason)
        except Exception as exc:
            fail_span(span, exc)
            raise

    @staticmethod
    def _tool_span_key(context: Any, tool: Any) -> str:
        """The key an open tool span is filed under, computed the same way by both hooks.

        ``on_tool_start`` used to fall back to the tool name when ``tool_call_id`` was absent, while
        ``on_tool_end`` read ``str(context.tool_call_id)`` with no fallback. An absent id therefore
        filed the span under the tool name and looked for it under the string ``"None"``, so the span
        never closed on success and lived until process teardown.

        Mirrors the single ``callId`` helper the TypeScript handler shares between its two hooks.
        """
        return str(
            getattr(context, "tool_call_id", None)
            or getattr(tool, "name", None)
            or "tool"
        )

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        call_id = self._tool_span_key(context, tool)
        name = getattr(context, "tool_name", None) or getattr(tool, "name", "tool")
        span = start_tool_span(str(name), str(call_id), self.parent)
        # Filed before the content write, not after. Serialising the arguments can raise, and a raise
        # out of an unfiled span leaves it open with nothing tracking it: close_open_spans and
        # abandon_open_spans both walk this dict, so a span missing from it never ends and never
        # exports.
        self.open_tool_spans[str(call_id)] = span
        self.pending.extend(self.emitter.tool_start(str(call_id), str(name)))
        # The Runner can invoke this hook from its background task while
        # argument deltas are still unread. Closing now would drop the rest
        # and skip the full argument string, because a prefix is already
        # recorded. arguments.done closes a call that is still streaming.
        if not self.emitter.has_argument_deltas(str(call_id)):
            tool_args = getattr(context, "tool_arguments", None)
            self.pending.extend(
                self.emitter.tool_end(str(call_id), arguments=tool_args)
            )
        if self.capture_content:
            # `tool_arguments` is the raw JSON args string the model produced. Parsed here rather
            # than passed through, per TELEMETRY-CONTRACT.md section 12: arguments hold the object
            # the provider means, not the encoding it chose. The line this replaced cited section 7,
            # which describes what the writer does with a value it is given, not what a call site
            # should hand it. Reading it as a mandate to pass the string made this span describe the
            # same call differently from an Anthropic one.
            args = getattr(context, "tool_arguments", None)
            if args is not None:
                set_tool_call_content_attributes(
                    span, self.capture_content, arguments=tool_arguments(args)
                )

    async def on_tool_end(
        self, context: Any, agent: Any, tool: Any, result: Any
    ) -> None:
        call_id = self._tool_span_key(context, tool)
        # The hook can run before unread argument deltas. Close with the full
        # argument string first, so tool_result does not seal a prefix.
        # Text stays open: this runs before unread text deltas, and closing
        # here would start a second message for the rest of the turn.
        self.pending.extend(
            self.emitter.tool_end(
                str(call_id),
                arguments=getattr(context, "tool_arguments", None),
            )
        )
        self.pending.extend(
            self.emitter.tool_result(str(call_id), tool_result_string(result))
        )
        span = self.open_tool_spans.pop(call_id, None)
        if span is None:
            return
        # Once popped, ending it is this method's job alone: nothing else knows the span exists. A
        # tool result comes from the caller's own function, so it can be anything, including
        # something json.dumps refuses.
        try:
            if self.capture_content:
                set_tool_call_content_attributes(
                    span, self.capture_content, result=result
                )
            succeed_span(span)
        except Exception as exc:
            fail_span(span, exc, error_type="tool_error")
            raise

    def close_open_spans(self, error: BaseException) -> None:
        """Fails every span this run has open, for the crash path.

        A tool handler's own exception, or the run raising for any other reason, propagates before
        ``on_tool_end``/``on_llm_end`` ever fire, so those spans are still open when the caller's
        ``except`` runs. Mirrors the TypeScript handler's ``attachToolSpanHooks(...).closeOpenSpans``.
        """
        for span in self.open_tool_spans.values():
            fail_span(span, error, error_type="tool_error")
        self.open_tool_spans.clear()
        if self.open_model_span is not None:
            fail_span(self.open_model_span, error)
            self.open_model_span = None

    def abandon_open_spans(self, ended: set[int], cancelled: bool = False) -> None:
        """Ends every span this run has open, for stream abandonment.

        Unlike :meth:`close_open_spans`, no exception is recorded: ``end_span_once`` sets each span
        ``ERROR`` with ``error.type`` ``cancelled`` and ``launchdarkly.run.cancelled``, plus
        ``launchdarkly.stream.abandoned`` when the consumer stopped reading.
        """
        for span in self.open_tool_spans.values():
            end_span_once(span, ended, abandoned=True, cancelled=cancelled)
        self.open_tool_spans.clear()
        if self.open_model_span is not None:
            end_span_once(
                self.open_model_span, ended, abandoned=True, cancelled=cancelled
            )
            self.open_model_span = None


def _take_finished_tools(hooks: _SpanningHooks) -> list[dict[str, Any]]:
    """Return tool events recorded by the hook, text closed before each result.

    The hook runs before unread deltas from the same model call. The caller
    applies those deltas first. Tool results then follow ``TEXT_MESSAGE_END``
    so the client does not attach them to the next message.
    """
    if not hooks.pending:
        return []
    earlier: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for event in hooks.pending:
        if event.get("type") == "TOOL_CALL_RESULT":
            results.append(event)
        else:
            earlier.append(event)
    hooks.pending.clear()
    return [*earlier, *hooks.emitter.end_text(), *results]


def _write_failed_run_usage(
    span: Any,
    config: AiConfigRep,
    error: BaseException,
    run_usage: RunUsage,
) -> SpanUsage | None:
    """Writes what a failed run spent onto the root, without counting it twice, and returns it
    (``None`` when nothing was spent) so the caller can report it to ``config()``.

    Two sources describe the same spend, and they overlap. The run hooks add each turn as it
    finishes, so by the time the run raises they already hold every completed turn. The exception
    also carries the SDK's own aggregate over those same turns.

    Adding the aggregate to the accumulator therefore roughly doubles the reported cost of any run
    that failed after paid turns, which MaxTurnsExceeded does by definition. The aggregate is the
    authoritative figure, so it replaces the accumulator rather than adding to it.

    When the error carries no aggregate, which is what a tool handler's own error looks like, the
    accumulator is all there is and is used instead. Nothing is written when neither has anything:
    all-zero attributes would assert the run cost nothing, which a run that died on its first call
    cannot claim.
    """
    spent = _usage_from_error(error)
    # An aggregate that reports no tokens is not an aggregate. RunContextWrapper.usage defaults to an
    # empty Usage, so the attribute is present from the moment the run starts, and an exception before
    # the first paid call carries a full set of zeros. Writing those would assert the run cost
    # nothing, which is the one claim this function's docstring says it must not make.
    if spent is not None and (spent.input or spent.output):
        finish_root_span(span, config, spent)
        return spent
    if run_usage.reported:
        finish_root_span(span, config, run_usage.total)
        return run_usage.total
    return None


def _run_aggregate_usage(run_result: Any) -> SpanUsage | None:
    """The SDK's own total for a completed run, when it reported one.

    ``RunResult.context_wrapper.usage`` is the aggregate the Runner maintains itself, and it is the
    same object :func:`_usage_from_error` reads off a failure. The TypeScript handler uses it for the
    root total and the returned bag, so this does too.

    Preferred over the accumulator the run hooks fill, because the hooks are not guaranteed to fire:
    ``openai-agents`` only added the LLM lifecycle hooks in 0.2.11, and this package's floor is far
    below that. Accumulating from hooks alone handed a caller zeros for a run that really did spend,
    which is a billing figure rather than a telemetry one.

    Returns ``None`` when the aggregate is absent or reports nothing, so the caller falls back to the
    accumulator rather than asserting the run cost nothing.
    """
    context_wrapper = getattr(run_result, "context_wrapper", None)
    usage = getattr(context_wrapper, "usage", None) if context_wrapper else None
    if usage is None:
        return None
    spent = to_span_usage(usage)
    return spent if (spent.input or spent.output) else None


def _usage_from_error(error: BaseException) -> SpanUsage | None:
    """The run's spend at the point it raised, when the SDK attached one.

    ``AgentsException`` carries ``run_data.context_wrapper.usage``, the same aggregate the success
    path reads off ``result.state.usage``. The tokens a failed run already spent were really
    billed, and the root is the only span a config-scoped cost query can find them on, so dropping
    this would silently zero out a run that failed after several paid turns.

    Read structurally rather than with a provider import: a tool handler's own error propagates
    unwrapped and carries no ``run_data``, and that case has to yield ``None`` so nothing is
    written, rather than asserting the run spent nothing.
    """
    run_data = getattr(error, "run_data", None)
    if run_data is None:
        return None
    context_wrapper = getattr(run_data, "context_wrapper", None)
    usage = getattr(context_wrapper, "usage", None) if context_wrapper else None
    if usage is None:
        return None
    return to_span_usage(usage)


def create_openai_agents_handler(
    *, capture_content: bool | None = None, agent: Any = None
) -> ProviderHandler:
    """Creates a ``ProviderHandler`` for OpenAI via the openai-agents SDK.

    Set *capture_content* to put prompts, model output, tool arguments and tool results on the
    emitted spans. ``None`` (the default) reads the process-wide default at invocation,
    which is on until ``configure`` turns it off. ``True`` or ``False`` overrides that default
    for this handler. Conversation content is PII. An explicit ``False`` emits only metadata,
    meaning models, token counts, timings and tool names.

    Pass *agent*, an OpenAI Agents ``Agent`` the application keeps in code, to run each
    call on a copy of it with the config applied, by the mapping
    ``resolve_openai_agent`` uses: the config's instructions, model, model settings
    and tool selection replace the agent's, and its tools' functions, guardrails,
    handoffs and output type stay. This is how an offline evaluation runs a
    code-defined agent. Without *agent*, the agent is built from the config.
    """
    report_usage("openai-agents.createOpenAIAgentsHandler", PACKAGE_NAME, __version__)
    return _create_openai_agents_handler(capture_content=capture_content, agent=agent)


def _create_openai_agents_handler(
    *, capture_content: bool | None = None, agent: Any = None
) -> ProviderHandler:
    """Non-reporting :func:`create_openai_agents_handler`, used by this package's wrappers."""
    content_override = capture_content
    code_agent = agent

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

        agents_mod = importlib.import_module("agents")
        Runner = agents_mod.Runner

        th = tool_handlers or {}
        vs = variables or {}

        span = start_root_span(config, vs, capture_content=capture_content)
        parent = parent_context_of(span)
        # Cleared once this path (success or failure) has ended the root, so the `finally` below can
        # tell an open root from a closed one without asking the span. A mock span answers
        # `is_recording()` truthily, and the test suites are built on mock spans.
        open_root_span: Any = span

        run_usage = create_run_usage()
        hooks = _SpanningHooks(config, parent, capture_content, run_usage)
        # What a failed run spent, from the SDK's aggregate when the error carries one.
        failed_spend: SpanUsage | None = None
        try:
            agent, prompt, instructions = _build_agent_and_prompt(
                config, user_input, th, vs, history, code_agent
            )
            # Inside the guard, because serialising the prompt raises on anything that is not
            # JSON-serialisable and a raise out here would leave the root open: never ended, never
            # exported, and the run gone from AI Config Monitoring with the feature_flag event on it.
            set_input_content_attributes(
                span,
                capture_content,
                system_instructions=instructions,
                messages=to_request_span_messages(prompt),
            )
            max_turns = model_parameters(config).get("max_turns")
            run_kwargs = {"max_turns": max_turns} if max_turns is not None else {}
            result = await Runner.run(agent, prompt, hooks=hooks, **run_kwargs)
            final_output = result.final_output
            set_output_content_attributes(
                span,
                capture_content,
                [text_message("assistant", _stringify_output(final_output))],
            )
            spent = _run_aggregate_usage(result) or run_usage.total
            finish_root_span(span, config, spent)
            succeed_span(span)
            open_root_span = None
            output = (
                final_output
                if config.get("outputFormat")
                else _stringify_output(final_output)
            )
            return {
                "output": output,
                "usage": to_handler_usage(spent),
            }
        except Exception as exc:
            hooks.close_open_spans(exc)
            failed_spend = _write_failed_run_usage(span, config, exc, run_usage)
            fail_span(span, exc)
            open_root_span = None
            raise
        finally:
            # Not an `except`: asyncio.CancelledError is a BaseException, so a timeout or a
            # task.cancel() never reaches the clause above. Without this the chat/execute_tool spans
            # the hooks still had open, and the root itself, would be stranded, and the root is the
            # only span carrying the feature_flag event and the launchdarkly.* attributes, so the
            # whole run would vanish from AI Config Monitoring rather than show as incomplete.
            end_unfinished_spans(hooks.open_model_span, *hooks.open_tool_spans.values())
            if open_root_span is not None and run_usage.reported:
                # The turns that completed were billed, the same reason the failure path reports
                # them.
                finish_root_span(open_root_span, config, run_usage.total)
            # config() tracks these tokens only when the run failed or was cancelled.
            if failed_spend is not None:
                _report_spent_usage(vs, failed_spend)
            elif run_usage.reported:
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
            config,
            user_input,
            tool_handlers or {},
            variables or {},
            history,
            capture_content=effective_capture_content(content_override),
            code_agent=code_agent,
        )

    return _create_handler(
        ("OpenAI", "agent"),
        _call_impl,  # type: ignore[arg-type]
        _stream_impl,  # type: ignore[arg-type]
        capture_content=content_override,
    )


def _stringify_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return str(value)


async def _stream_gen(
    config: AiConfigRep,
    user_input: str,
    tool_handlers: Mapping[str, Callable[..., Any] | NativeTool],
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    *,
    capture_content: bool = False,
    code_agent: Any = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Streams the run, emitting the same span tree as the blocking path.

    A consumer that breaks out of ``async for``, or raises inside the loop body, makes this
    generator run its ``finally`` without ever entering ``except``: ``GeneratorExit`` inherits from
    ``BaseException``, so ``except Exception`` does not see it. Without the cleanup in ``finally``
    the root span, and any still-open ``chat``/``execute_tool`` span, would never be ended.

    Ending the spans is not the whole story here: the ``Runner.run_streamed`` background task keeps
    the agent run going, and spending tokens, after a consumer stops reading. ``finally`` also
    cancels the streamed run itself, mirroring the TypeScript handler's ``AbortController``.
    """
    import importlib

    agents_mod = importlib.import_module("agents")
    Runner = agents_mod.Runner

    span = start_root_span(config, variables, capture_content=capture_content)
    parent = parent_context_of(span)

    agent, prompt, instructions = _build_agent_and_prompt(
        config, user_input, tool_handlers, variables, history, code_agent
    )
    ended: set[int] = set()
    run_usage = create_run_usage()
    hooks = _SpanningHooks(config, parent, capture_content, run_usage)
    streamed: Any = None
    # Whether the vendor's stream ran to the end. Tracked separately from the span, because the
    # teardown below has to cancel the Runner on an install with no spans at all.
    stream_completed = False
    failed_spend: SpanUsage | None = None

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
            system_instructions=instructions,
            messages=to_request_span_messages(prompt),
        )
        max_turns = model_parameters(config).get("max_turns")
        run_kwargs = {"max_turns": max_turns} if max_turns is not None else {}
        streamed = Runner.run_streamed(agent, prompt, hooks=hooks, **run_kwargs)
        full_output = ""

        async for event in streamed.stream_events():
            raw = (
                getattr(event, "data", None)
                if event.type == "raw_response_event"
                else None
            )
            # The next model call is queued only after this turn's tools have
            # run. Unread deltas from this turn are still ahead of that event,
            # so the tool result waits until they have been applied.
            if getattr(raw, "type", None) == "response.created":
                for rich in _take_finished_tools(hooks):
                    yield rich
            if raw is not None:
                for rich in map_responses_event(raw, hooks.emitter, hooks.item_to_call):
                    if rich.get("type") == "TEXT_MESSAGE_CONTENT":
                        full_output += rich.get("delta") or ""
                    yield rich
        for rich in _take_finished_tools(hooks):
            yield rich
        for rich in hooks.emitter.end_text():
            yield rich
        for rich in hooks.emitter.fail_open():
            yield rich

        stream_completed = True
        final_output = streamed.final_output
        output = (
            _stringify_output(final_output) if final_output is not None else full_output
        )

        set_output_content_attributes(
            span, capture_content, [text_message("assistant", output)]
        )
        # Same preference as the blocking path: the Runner's own aggregate, and the hook accumulator
        # only when it reported nothing.
        spent = _run_aggregate_usage(streamed) or run_usage.total
        finish_root_span(span, config, spent)
        mark_ok(span)
        end_span_once(span, ended)

        yield {
            "type": "done",
            "output": output,
            "usage": to_handler_usage(spent),
        }

    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception as exc:
        hooks.close_open_spans(exc)
        failed_spend = _write_failed_run_usage(span, config, exc, run_usage)
        fail_span(span, exc, ended)
        for rich in _take_finished_tools(hooks):
            yield rich
        for rich in hooks.emitter.end_text():
            yield rich
        for rich in hooks.emitter.fail_open():
            yield rich
        raise
    finally:
        # A no-op on the success and failure paths: both already ended their spans through
        # `ended`. On abandonment it is the only chance to close the tree, and the only chance to
        # stop the vendor's run — breaking out of `async for` above only stops us reading; the
        # Runner's own background task keeps calling the model and spending tokens until told to
        # stop.
        # Cancelling the Runner is not telemetry, so it does not sit behind a span. Without the otel
        # extra there is no root span at all, and the guard below would have skipped the cancel
        # entirely: an early break would leave the vendor's background task calling the model and
        # spending money, which is the failure this teardown exists to prevent.
        if streamed is not None and not stream_completed:
            try:
                streamed.cancel()
            except Exception:  # pragma: no cover - best-effort teardown
                pass
        if span is not None and id(span) not in ended:
            hooks.abandon_open_spans(ended, cancelled=cancelled)
            if run_usage.reported:
                finish_root_span(span, config, run_usage.total)
        # config() tracks these tokens only when the run failed, was cancelled or was abandoned.
        if failed_spend is not None:
            _report_spent_usage(variables, failed_spend)
        elif run_usage.reported:
            _report_spent_usage(variables, run_usage.total)
        end_span_once(span, ended, abandoned=True, cancelled=cancelled)


def openai_agents(
    config_key: str,
    user_input: str,
    context: LDContext,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper: creates a handler and calls config(...).invoke()."""
    # Both are lifted out of kwargs: capture_content configures the handler, variables belong to
    # the invocation. Leaving either in would pass it to config(), which takes neither, so a caller
    # asking for content on spans got a TypeError instead of content.
    report_usage("openai-agents.openaiAgents", PACKAGE_NAME, __version__)
    variables = kwargs.pop("variables", None)
    capture_content = kwargs.pop("capture_content", None)
    return _config(
        key=config_key,
        handler=_create_openai_agents_handler(capture_content=capture_content),
        **kwargs,
    ).invoke(user_input, context, variables=variables)
