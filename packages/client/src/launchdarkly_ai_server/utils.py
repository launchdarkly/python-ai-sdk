from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeGuard, cast

from opentelemetry.trace import StatusCode

from .sdk_usage import report_usage
from .types import (
    NATIVE_TOOL_KEY,
    AiConfigRep,
    GraphNode,
    InputTokenDetails,
    NativeTool,
    ProviderHandler,
    UsageDict,
    VariationMeta,
    _HandlerFn,
    _StreamFn,
)

logger = logging.getLogger(__name__)


def create_handler(
    provides_for: tuple[str, Literal["agent", "messages"]],
    fn: _HandlerFn,
    stream_fn: _StreamFn | None = None,
    capture_content: bool | None = None,
    *,
    providers: Sequence[str] | None = None,
) -> ProviderHandler:
    """
    Wraps a plain async callable in a :class:`ProviderHandler` with the given
    ``provides_for`` metadata and optional streaming implementation.

    ``capture_content`` is this handler's override. ``None`` reads the process
    default from :func:`configure` when the value is used. ``True`` or ``False``
    overrides that default.

    ``providers`` is consulted only when ``provides_for`` starts with ``"*"``.
    It limits which ``config.provider.name`` values that wildcard accepts.
    """
    report_usage("client.createHandler")
    return _create_handler(
        provides_for, fn, stream_fn, capture_content, providers=providers
    )


def _create_handler(
    provides_for: tuple[str, Literal["agent", "messages"]],
    fn: _HandlerFn,
    stream_fn: _StreamFn | None = None,
    capture_content: bool | None = None,
    *,
    providers: Sequence[str] | None = None,
) -> ProviderHandler:
    """Non-reporting :func:`create_handler`, used by the package factories.

    Wrapping a :class:`ProviderHandler` again keeps its streaming
    implementation, its explicit ``capture_content`` override, and its
    ``providers`` allowlist unless new ones are passed, as of the moment it
    is wrapped. An unset inner value stays unset.
    """
    if isinstance(fn, ProviderHandler):
        if stream_fn is None:
            stream_fn = fn._stream_fn
        if capture_content is None:
            capture_content = fn._capture_content_override
        if providers is None:
            providers = fn.providers
    return ProviderHandler(
        fn=fn,
        provides_for=provides_for,
        stream_fn=stream_fn,
        capture_content=capture_content,
        providers=providers,
    )


def model_parameters(config: AiConfigRep) -> dict[str, Any]:
    """
    Returns ``config['model']['parameters']`` as a fresh dict, or ``{}`` when it
    is absent or not a usable mapping.

    This is the single place handler packages read provider tuning values from.
    Values are forwarded to the provider as-is, keyed by whatever name the
    LaunchDarkly UI wrote (already snake_case for every Python provider SDK
    here), so no case conversion happens on the way through. Callers must
    filter the result to their own forwarded-keys list (see
    ``parameter_forwarding.select_forwarded_parameters``) before merging it
    into a provider call; nothing else here is safe to forward as-is.

    Never reads ``model.custom`` — that field is not forwarded to providers.
    """
    model = config.get("model") if isinstance(config, dict) else None
    parameters = model.get("parameters") if isinstance(model, dict) else None
    return dict(parameters) if isinstance(parameters, dict) else {}


def wildcard_covers(handler: Any, provider: str | None) -> bool:
    """Whether a ``"*"`` handler accepts *provider*. An allowlist is a filter; an absent one accepts every name."""
    key = handler_key(handler)
    if key is None or key[0] != "*":
        return False
    allow = getattr(handler, "providers", None)
    if allow is None:
        return True
    return provider is not None and provider in tuple(allow)


def best_wildcard(handlers: list[Any], provider: str | None, mode: str) -> Any | None:
    """
    The ``"*"`` handler of *mode* that accepts *provider*.

    A scoped list beats an unscoped wildcard. Among scoped lists that contain
    the name, the shorter list wins, and equal lengths keep the earlier
    registration.
    """
    scoped: list[tuple[int, int, Any]] = []
    unscoped: Any | None = None
    for index, handler in enumerate(handlers):
        key = handler_key(handler)
        if key is None or key[1] != mode:
            continue
        if not wildcard_covers(handler, provider):
            continue
        allow = getattr(handler, "providers", None)
        if allow is None:
            if unscoped is None:
                unscoped = handler
            continue
        scoped.append((len(tuple(allow)), index, handler))
    if scoped:
        scoped.sort(key=lambda item: (item[0], item[1]))
        return scoped[0][2]
    return unscoped


def select_mode_handler(
    handlers: list[Any], provider: str | None, mode: str
) -> Any | None:
    """Exact ``(provider, mode)`` first, then the best wildcard of that mode.

    *mode* is compared after :func:`normalize_mode`, through :func:`handler_key`.
    """
    mode = normalize_mode(mode)
    if provider:
        exact = next(
            (
                handler
                for handler in handlers
                if handler_key(handler) == (provider, mode)
            ),
            None,
        )
        if exact is not None:
            return exact
    return best_wildcard(handlers, provider, mode)


def covers_provider_name(handler: Any, provider: str | None) -> bool:
    """True when the handler names *provider* or its wildcard allowlist contains it, in any mode."""
    key = handler_key(handler)
    if key is None or provider is None:
        return False
    if key[0] == provider:
        return True
    return wildcard_covers(handler, provider)


def validate_max_retries(max_retries: int | None) -> int | None:
    """Checks a handler factory's ``max_retries`` option and returns it unchanged.

    ``None`` means the option was not given, so the vendor default applies. Any other value must be
    a non-negative ``int``; ``0`` is a valid count. ``bool`` is refused even though it subclasses
    ``int``, since ``max_retries=True`` is a mistake rather than one retry. Factories call this at
    construction, so a bad value fails when the handler is built rather than on its first call.

    Raises ``TypeError`` for a non-integer and ``ValueError`` for a negative integer. Both messages
    name the option.
    """
    if max_retries is None:
        return None
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise TypeError(
            f"max_retries must be a non-negative int or None, got {type(max_retries).__name__}"
        )
    if max_retries < 0:
        raise ValueError(f"max_retries must be non-negative, got {max_retries}")
    return max_retries


#: Cross-region inference-profile prefixes Bedrock accepts in front of a model id: ``global`` and
#: every geography AWS documents for system-defined inference profiles
#: (https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html).
BEDROCK_INFERENCE_PROFILE_PREFIXES = (
    "global.",
    "us.",
    "us-gov.",
    "eu.",
    "apac.",
    "au.",
    "jp.",
    "ca.",
    "in.",
)


def bedrock_model_id(model_id: str, region: Any) -> str:
    """
    Returns a Bedrock *model_id* with ``model.region`` prepended once as its
    cross-region inference-profile prefix: ``("anthropic.claude-x", "us")`` is
    ``"us.anthropic.claude-x"``.

    AI Config variations store that prefix (``us``, ``global``, ...) in
    ``model.region``. *model_id* is returned unchanged when *region* is empty,
    when it already starts with a cross-region prefix or with *region*, and for
    an ARN. Callers decide whether the model is a Bedrock one; this never looks
    at the provider.

    *region* is that short inference-profile prefix, not an AWS Region:
    ``us-east-1`` would be prepended as-is and Bedrock would reject the id.
    """
    prefix = region.strip().rstrip(".") if isinstance(region, str) else ""
    if (
        not prefix
        or not model_id
        or model_id.startswith(BEDROCK_INFERENCE_PROFILE_PREFIXES)
        or model_id.startswith((f"{prefix}.", "arn:"))
    ):
        return model_id
    return f"{prefix}.{model_id}"


def litellm_model_name(config: AiConfigRep) -> str:
    """
    Returns the LiteLLM ``model`` string for *config*, with a Bedrock
    ``model.region`` applied through :func:`bedrock_model_id`.

    A ``bedrock/`` name gets the prefix on its last segment, so
    ``bedrock/anthropic.claude-x`` and ``bedrock/converse/anthropic.claude-x``
    both work. A bare name gets it only when the provider is Bedrock. Any other
    name, and any name containing an ARN, is returned as configured.
    """
    model = config.get("model") if isinstance(config, dict) else None
    model = model if isinstance(model, dict) else {}
    name = str(model.get("name") or "")
    region = model.get("region")
    if name.startswith("bedrock/"):
        if "arn:" in name:
            return name
        route, _, model_id = name.rpartition("/")
        return f"{route}/{bedrock_model_id(model_id, region)}"
    provider = config.get("provider") if isinstance(config, dict) else None
    provider_name = provider.get("name") if isinstance(provider, dict) else None
    if str(provider_name or "").lower() == "bedrock" and "/" not in name:
        return bedrock_model_id(name, region)
    return name


def collapse_messages_to_instructions(config: AiConfigRep) -> AiConfigRep:
    """
    When only an agent handler is available for a messages-mode config, collapse
    all messages into a single ``instructions`` string so the agent handler receives
    a well-formed prompt without requiring a separate messages client to be
    registered. The original config is returned unchanged when ``instructions`` is
    already present or there are no messages.
    """
    messages = config.get("messages") or []
    if not messages or config.get("instructions"):
        return config
    instructions = "\n\n".join(m.get("content", "") for m in messages)
    return {**config, "instructions": instructions, "messages": []}


def normalize_mode(mode: str | None) -> Literal["agent", "messages"]:
    """
    Maps a variation mode string to the two handler mode values.
    ``'agent'`` → ``'agent'``; everything else → ``'messages'``.
    """
    return "agent" if mode == "agent" else "messages"


def handler_key(
    handler: Any,
) -> tuple[str, Literal["agent", "messages"]] | None:
    """Return the normalized ``(provider, mode)`` identity for *handler*.

    ``completion`` and ``messages`` are the same mode. A list tag is accepted
    the same as a tuple. Online and offline share this helper:
    :func:`select_handler` matches on it, :meth:`Registry.register` replaces on
    it, online judges (``run_judges`` / ``run_judge``) match on it, and the
    evaluations harness rejects duplicates on it.
    """
    provides_for = getattr(handler, "provides_for", None)
    if (
        isinstance(provides_for, tuple | list)
        and len(provides_for) == 2
        and isinstance(provides_for[0], str)
    ):
        return (provides_for[0], normalize_mode(provides_for[1]))
    return None


def registration_key(
    handler: Any,
) -> tuple[tuple[str, str], tuple[str, ...] | None] | None:
    """
    Handler identity for :class:`Registry` and the evaluations duplicate check.

    :func:`handler_key` (provider plus normalized mode, so ``completion`` and
    ``messages`` collide), plus the allowlist as a set on a ``"*"`` handler.
    Order and repeated names do not make a new identity. Routing ignores the
    list on an exact handler, so it is not part of that handler's identity.
    """
    key = handler_key(handler)
    if key is None:
        return None
    providers = getattr(handler, "providers", None)
    if key[0] != "*" or providers is None:
        return (key, None)
    return (key, tuple(sorted(set(providers))))


def number_or_zero(value: Any) -> int:
    """Coerces a provider-reported token count to a finite number, defaulting to 0.

    Provider SDKs report usage as loosely typed bags where a field may be absent, ``None``, or (in
    streaming paths) a partially populated value. Every count that reaches a span or a usage total
    should pass through here.

    An emitted 0 is bad. An emitted ``NaN`` is worse, because the metric guard tests whether the
    total is greater than zero, and that test is false for ``NaN``, so the metric is dropped
    silently rather than reported low.

    Replaces the bare ``int(...)`` this module used to do, which raised on ``None``.
    """
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return 0
    return int(parsed)


#: Provider usage field names, tried in order; the first row whose input *and* output keys are both
#: present wins. Cache fields list every spelling we accept, because providers disagree (Anthropic
#: ``cache_creation_input_tokens``, Bedrock Converse ``cacheWriteInputTokens``) and an unlisted
#: spelling is silently dropped from the total.
#:
#: Contract for handlers: this fold is provider-blind, so it always adds the cache fields on top of
#: the input field. A handler must therefore return *either* raw usage with the cache fields intact
#: (Anthropic-style reporting, where cache is genuinely additional), *or* an input figure that
#: already includes cache with the cache fields omitted (OpenAI- and LangChain-style reporting).
#: Returning a pre-folded input *alongside* the cache fields double-counts the cached portion.
_USAGE_KEY_PAIRS: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    (
        "input_tokens",
        "output_tokens",
        ("cache_read_input_tokens",),
        ("cache_creation_input_tokens",),
    ),
    (
        "inputTokens",
        "outputTokens",
        ("cacheReadInputTokens",),
        ("cacheCreationInputTokens", "cacheWriteInputTokens"),
    ),
    ("input", "output", (), ()),
]


def _read_cache_field(usage: dict[str, Any], keys: tuple[str, ...]) -> int:
    """Sums every accepted spelling of a cache field, so an alias never silently reads as 0."""
    return sum(number_or_zero(usage.get(key)) for key in keys)


def parse_usage(usage: dict[str, Any]) -> dict[str, Any]:
    """Normalises token counts from three possible key-pair shapes, folding cache tokens in.

    Always computes ``total`` from ``input + output``; never trusts a ``total`` field from the raw
    object. A provider-supplied total can include tokens that appear in neither input nor output,
    which would make the figure derivable on five handlers and not on the sixth.

    ``input`` is the inclusive total: every accepted cache spelling is added on top of the reported
    input figure. See the contract note on ``_USAGE_KEY_PAIRS``.

    When the matched row defines cache keys and at least one of them is present, the result also
    carries ``input_details`` with ``uncached``, ``cache_read`` and ``cache_creation``.

    An unrecognised bag returns all zeros rather than raising.
    """
    for input_key, output_key, cache_read_keys, cache_creation_keys in _USAGE_KEY_PAIRS:
        if input_key in usage and output_key in usage:
            cache_read = _read_cache_field(usage, cache_read_keys)
            cache_creation = _read_cache_field(usage, cache_creation_keys)
            uncached = number_or_zero(usage[input_key])
            inp = uncached + cache_read + cache_creation
            out = number_or_zero(usage[output_key])
            result: dict[str, Any] = {"input": inp, "output": out, "total": inp + out}
            has_details = bool(cache_read_keys or cache_creation_keys) and any(
                key in usage for key in (*cache_read_keys, *cache_creation_keys)
            )
            if has_details:
                result["input_details"] = {
                    "uncached": uncached,
                    "cache_read": cache_read,
                    "cache_creation": cache_creation,
                }
            return result
    return {"input": 0, "output": 0, "total": 0}


def to_usage_dict(usage: dict[str, Any]) -> UsageDict:
    """Builds the public :class:`UsageDict` from a :func:`parse_usage` result.

    Shared because ``invoke`` and the judge runner both need it and both used to build the dataclass
    by hand from three keys, which silently dropped the cache breakdown the moment ``parse_usage``
    started reporting one. A caller reading ``input_details`` off a blocking call got ``None`` while
    the streaming path handed back the nested dict, so the two paths disagreed about the same run.
    """
    details = usage.get("input_details")
    return UsageDict(
        input=usage.get("input", 0),
        output=usage.get("output", 0),
        total=usage.get("total", 0),
        input_details=(
            InputTokenDetails(
                uncached=details.get("uncached", 0),
                cache_read=details.get("cache_read", 0),
                cache_creation=details.get("cache_creation", 0),
            )
            if isinstance(details, dict)
            else None
        ),
    )


@dataclass
class SpanUsage:
    """The provider-neutral token counts a span reports, after the caller applied its cache rule.

    ``input`` is the *inclusive* total: whether cache tokens were already counted inside the
    provider's input figure (OpenAI, LangChain) or reported alongside it and folded in by the caller
    (Anthropic), by the time a value reaches this type the folding is done.

    That is the whole point of the type existing. See :func:`add_cached_tokens_to_input`.
    """

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_creation: int = 0


def add_cached_tokens_to_input(raw_usage: dict[str, Any]) -> SpanUsage:
    """Adds a provider's cached-token counts into its input total.

    Providers describe the same call two different ways. Anthropic reports cache reads and cache
    writes as buckets *beside* ``input_tokens``, so ``input_tokens`` counts only the new tokens: a
    turn that read 19,971 tokens from cache and wrote 3,580 more reports ``input_tokens: 3``, when
    the model actually processed 23,554. OpenAI and LangChain report one input figure that already
    contains the cached tokens, with a subset breakdown alongside.

    This is for the first kind. Applying it to the second would count the cached tokens twice, which
    is why the rule lives at the call site and not inside :func:`set_usage_span_attributes`.

    Not named for Anthropic: Bedrock Converse reports the same way, and the shape is the reason it
    applies, not the vendor.
    """
    cache_read = number_or_zero(raw_usage.get("cache_read_input_tokens"))
    cache_creation = number_or_zero(raw_usage.get("cache_creation_input_tokens"))
    return SpanUsage(
        input=number_or_zero(raw_usage.get("input_tokens"))
        + cache_read
        + cache_creation,
        output=number_or_zero(raw_usage.get("output_tokens")),
        cache_read=cache_read,
        cache_creation=cache_creation,
    )


def to_handler_usage(usage: SpanUsage) -> dict[str, int]:
    if not (usage.cache_read or usage.cache_creation):
        return {"input_tokens": usage.input, "output_tokens": usage.output}
    return {
        "input_tokens": usage.input - usage.cache_read - usage.cache_creation,
        "output_tokens": usage.output,
        "cache_read_input_tokens": usage.cache_read,
        "cache_creation_input_tokens": usage.cache_creation,
    }


@dataclass
class RunUsage:
    """A run's accumulated token spend, for the ``invoke_agent`` root.

    The root is the only span carrying ``launchdarkly.*`` and the ``feature_flag`` event, so it is
    the span a config-scoped query finds. Without a run total on it, that query returns nothing:
    summing the children requires having already found them.

    Provider-blind on purpose. It sums four numbers and remembers whether anything was added. The
    cache-folding rule that differs per provider has already been applied by the time a
    :class:`SpanUsage` exists, so each handler maps its own bag first and this stays shared.

    The two Anthropic handlers deliberately do not use it. Their run total has to stay in Anthropic's
    own field names with the cache buckets *unfolded*, because it is also the handler's return value
    and :func:`parse_usage` folds it exactly once; handing back a :class:`SpanUsage` there would
    count the cache twice.
    """

    total: SpanUsage = field(default_factory=SpanUsage)
    _turns: int = 0

    @property
    def reported(self) -> bool:
        """Whether any turn reported usage at all.

        The failure path needs this to tell "no call completed" from "a call completed and reported
        zero". Only the second may be written to a span: all-zero attributes assert the run cost
        nothing, which a run whose first call died mid-flight cannot claim, whereas an absent
        attribute correctly says "unknown".

        Counted rather than derived by testing the total for zero, so a provider reporting a
        genuinely empty bag stays distinguishable.
        """
        return self._turns > 0

    def add(self, turn: SpanUsage | None) -> None:
        """Adds one turn. ``None`` is a no-op and does not count as reported."""
        if turn is None:
            return
        self._turns += 1
        self.total.input += turn.input
        self.total.output += turn.output
        self.total.cache_read += turn.cache_read
        self.total.cache_creation += turn.cache_creation


def create_run_usage() -> RunUsage:
    """A fresh run accumulator. Present so call sites read the same as the TypeScript SDK's."""
    return RunUsage()


def lang_chain_span_usage(usage: dict[str, Any] | None) -> SpanUsage | None:
    """One LangChain ``usage_metadata`` bag as :class:`SpanUsage`, or ``None`` when it reports nothing.

    LangChain already includes cached tokens in ``input_tokens``, so nothing is folded here. Shared
    because both LangChain handlers read the identical shape, and because ``None`` for an empty bag
    is what keeps a turn the provider said nothing about from registering as reported: the callback
    path hands over ``{}`` rather than nothing when a provider omits usage entirely.
    """
    if not usage:
        return None
    if usage.get("input_tokens") is None and usage.get("output_tokens") is None:
        return None
    details = usage.get("input_token_details") or {}
    return SpanUsage(
        input=number_or_zero(usage.get("input_tokens")),
        output=number_or_zero(usage.get("output_tokens")),
        cache_read=number_or_zero(details.get("cache_read")),
        cache_creation=number_or_zero(details.get("cache_creation")),
    )


def set_usage_span_attributes(span: Any, usage: SpanUsage) -> None:
    """Writes the OpenTelemetry ``gen_ai.usage.*`` token attributes onto a span.

    Always writes all seven attributes, every time, including zeros. Consumers group and aggregate
    on the complete set, and an *absent* attribute drops a span from those queries entirely, which
    reads as "this call had no cached tokens" when it actually means "this handler forgot to say". A
    provider with no cache-creation concept still reports 0.

    ``total`` is always ``input + output``. Providers that report their own total are deliberately
    not trusted here.

    This helper does **not** know each provider's cache accounting, and must not learn it. Anthropic
    reports cache tokens alongside input, so its callers fold them in; OpenAI and LangChain already
    count cache tokens inside input, so their callers pass the reported figure through untouched.
    Both arrive here as an inclusive ``input``. Centralising that rule would silently double-count
    for two providers out of three.

    The last two are OpenLLMetry aliases for the same two numbers. They belong here rather than
    beside the completion text so they cannot disagree with the canonical attributes above:
    computed at a call site off the raw input field, the alias undercounted Anthropic by every
    cached token, because on Anthropic that field excludes the cache. One writer, one number.
    """
    inp = number_or_zero(usage.input)
    out = number_or_zero(usage.output)
    span.set_attribute("gen_ai.usage.input_tokens", inp)
    span.set_attribute("gen_ai.usage.output_tokens", out)
    span.set_attribute("gen_ai.usage.total_tokens", inp + out)
    span.set_attribute(
        "gen_ai.usage.cache_read.input_tokens", number_or_zero(usage.cache_read)
    )
    span.set_attribute(
        "gen_ai.usage.cache_creation.input_tokens", number_or_zero(usage.cache_creation)
    )
    span.set_attribute("gen_ai.usage.prompt_tokens", inp)
    span.set_attribute("gen_ai.usage.completion_tokens", out)


def set_model_identity_attributes(
    span: Any,
    provider_name: str,
    request_model: str,
    legacy_system: str | None = None,
) -> None:
    """Writes the model identity attributes that every LLM span carries.

    Both spellings of the provider key are emitted on purpose. ``gen_ai.system`` is the pre-1.37
    semconv name and is what handlers shipped before the span hierarchy landed;
    ``gen_ai.provider.name`` is the current name. Emitting only the new key would silently break
    dashboards written against the old one, and emitting only the old one leaves us off-spec, so
    both go out until the next major.

    ``legacy_system`` exists because the two keys do not always want the same value. The LangChain
    handlers ship ``gen_ai.system = 'langchain'``, but ``gen_ai.provider.name`` means *who served
    the model* and its semconv enum has no ``langchain`` member, so those handlers pass the real
    provider for the new key and keep the framework name on the old one.
    """
    span.set_attribute(
        "gen_ai.system", provider_name if legacy_system is None else legacy_system
    )
    span.set_attribute("gen_ai.provider.name", provider_name)
    span.set_attribute("gen_ai.request.model", request_model)


#: ``error.type`` on a run, or a span in it, that the application cancelled: a
#: ``CancelledError`` (a timeout, ``task.cancel()``) or a stream the caller stopped reading.
CANCELLED_ERROR_TYPE = "cancelled"


def error_type_of(error: BaseException | None) -> str:
    """The ``error.type`` a failure carries.

    ``cancelled`` for a cancellation (``asyncio.CancelledError``, or the ``GeneratorExit`` a
    stream gets when its caller stops reading), otherwise the exception's class name, the same
    value the evaluation runner and code-defined runs write.
    """
    if error is None or isinstance(error, (asyncio.CancelledError, GeneratorExit)):
        return CANCELLED_ERROR_TYPE
    return type(error).__name__


def status_code_of(error: BaseException | None) -> int | None:
    """The HTTP status a provider error carries, when it has one.

    Reads ``status_code`` or ``status`` on the error, then ``response.status_code``: the
    OpenAI and Anthropic clients, LiteLLM and httpx all expose one of these.
    """
    for name in ("status_code", "status"):
        value = getattr(error, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _set_error_attributes(
    span: Any, error: BaseException | None, *, error_type: str | None = None
) -> None:
    """Writes ``error.type`` and, when the error has one, ``http.response.status_code``.

    *error_type* overrides the value :func:`error_type_of` derives, except for a cancellation
    (``CancelledError``, or the ``GeneratorExit`` of an abandoned stream): that is always
    ``cancelled`` and also gets ``launchdarkly.run.cancelled``, so a tool span's ``tool_error``
    never replaces it. Sets no status and ends nothing: each handler's own failure
    helper does that, so this is the one line every one of them shares. A ``None`` span is a
    no-op.
    """
    if span is None:
        return
    if error is not None and isinstance(error, (asyncio.CancelledError, GeneratorExit)):
        span.set_attribute("launchdarkly.run.cancelled", True)
        # A cancellation wins over a caller's override, such as a tool span's ``tool_error``.
        error_type = None
    span.set_attribute("error.type", error_type or error_type_of(error))
    status = status_code_of(error)
    if status is not None:
        span.set_attribute("http.response.status_code", status)


def _mark_cancelled(span: Any) -> None:
    """Sets *span* ERROR as a cancelled run: ``error.type`` ``cancelled`` and
    ``launchdarkly.run.cancelled``. Does not end it."""
    span.set_attribute("launchdarkly.run.cancelled", True)
    span.set_attribute("error.type", CANCELLED_ERROR_TYPE)
    span.set_status(StatusCode.ERROR, CANCELLED_ERROR_TYPE)


def end_span_once(
    span: Any, tracker: set[int], abandoned: bool = False, cancelled: bool = False
) -> None:
    """Ends a span exactly once, even when the caller cannot know whether an earlier path ended it.

    The streaming handlers need this: a consumer that breaks out of ``async for``, or throws inside
    the loop body, makes the generator run its ``finally`` without ever entering ``except``, so the
    cleanup path and the success path can both reach the same span. Ending twice is silently ignored
    by the OTel SDK but recorded as a diagnostic error, and would also hide a genuine leak, so the
    guard is explicit.

    *tracker* holds ``id(span)`` rather than the span itself, because an OTel span is not guaranteed
    hashable across implementations.

    A span ended with *abandoned* or *cancelled* belongs to a run the application cancelled: a
    consumer that stopped reading the stream, or a ``CancelledError`` (a timeout, ``task.cancel()``).
    Both are failures. The span is set ``ERROR`` with ``error.type`` ``cancelled`` and
    ``launchdarkly.run.cancelled``, which agrees with LaunchDarkly's own metrics: ``config()``
    tracks ``$ld:ai:generation:error`` for the same run. A consumer that stopped reading also gets
    ``launchdarkly.stream.abandoned``, so the two causes stay distinguishable. A span another path
    already ended is left as that path ended it.

    Ending the span is not always enough. Two handlers also hold a vendor generator or run that must
    be closed or cancelled in the same ``finally``. See TELEMETRY-CONTRACT.md section 6.

    A ``None`` span is a no-op, matching every other helper in this family. Handlers hold ``None``
    whenever the OpenTelemetry SDK is absent, and a cleanup path in a ``finally`` is the last place
    that should have to remember it.
    """
    if span is None:
        return
    key = id(span)
    if key in tracker:
        return
    tracker.add(key)
    if cancelled or abandoned:
        _mark_cancelled(span)
        if abandoned and not cancelled:
            span.set_attribute("launchdarkly.stream.abandoned", True)
    span.end()


def end_unfinished_spans(*spans: Any) -> None:
    """Ends every span still open, for an exception no ``except Exception`` can catch.

    ``asyncio.CancelledError`` inherits from ``BaseException``, deliberately, so a timeout or a
    ``task.cancel()`` walks straight past every ``except Exception`` a handler writes. The blocking
    paths ended their spans only from those clauses, so a cancelled run exported nothing at all: not a
    wrong attribute, no span. The root carries the ``feature_flag`` event and every ``launchdarkly.*``
    attribute, so a stranded root means the whole run never reaches AI Config Monitoring.

    Call this from a ``finally``, not from an ``except``. The point is the paths an ``except`` cannot
    see.

    A cancelled run is a failed run. Each span is set ``ERROR`` with ``error.type`` ``cancelled``
    and marked ``launchdarkly.run.cancelled``, the same as :func:`end_span_once` does for a
    cancelled stream, and the same run that ``config()`` tracks ``$ld:ai:generation:error`` for.

    A span another path already ended is skipped. ``is_recording()`` is ``False`` once ``end()`` has
    run, so this is a no-op on the success path and cannot end a span twice. Setting an attribute after
    ``end()`` logs a warning, which is why the check comes first. A ``None`` span is a no-op, matching
    every other helper in this family.

    This has no TypeScript counterpart, and needs none. An aborted request there rejects its promise
    and the ``catch`` catches it. Only Python routes cancellation around a handler's guards.
    """
    for span in spans:
        if span is None or not span.is_recording():
            continue
        _mark_cancelled(span)
        span.end()


#: The SDK-owned ``variables`` key holding a call's spent-usage sink. ``execute_and_track`` and
#: ``execute_and_stream`` set it; a caller-supplied value never reaches a handler.
_SPENT_USAGE_KEY = "__ld_spent_usage"


def _report_spent_usage(
    variables: Mapping[str, Any] | None, usage: Mapping[str, Any] | SpanUsage | None
) -> None:
    """Tells ``config()`` the tokens a run had spent when it failed or was cancelled.

    A handler calls this on every path that ends its run without returning: an exception, a
    ``CancelledError``, or a stream its caller stopped reading. *usage* is the run total so far,
    either the same raw usage bag the handler would have returned on success (parsed with
    :func:`parse_usage`, so the cache rule is the same) or a :class:`SpanUsage` whose ``input``
    already includes the cache. Each call replaces the last, so call it with the total, not a
    delta. ``config()`` then tracks those tokens once, alongside ``$ld:ai:generation:error``.

    Call it only when a turn reported usage (``RunUsage.reported``): a failure before any usage
    sends no token events. A ``None`` *usage*, or *variables* that did not come from
    ``config()``, is a no-op.
    """
    if usage is None or not variables:
        return
    sink = variables.get(_SPENT_USAGE_KEY)
    if not isinstance(sink, dict):
        return
    if isinstance(usage, SpanUsage):
        sink["usage"] = {
            "input": number_or_zero(usage.input),
            "output": number_or_zero(usage.output),
            "total": number_or_zero(usage.input) + number_or_zero(usage.output),
        }
    else:
        sink["usage"] = parse_usage(dict(usage))


def _spent_usage(sink: dict[str, Any] | None) -> dict[str, Any] | None:
    """The parsed usage a handler reported through :func:`_report_spent_usage`, if any."""
    if not sink:
        return None
    usage = sink.get("usage")
    return usage if isinstance(usage, dict) else None


def parse_template(template: str, variables: dict[str, Any]) -> str:
    """
    Replaces ``{{variable}}`` placeholders in *template* with values from
    *variables*. Supports dot-notation for nested access (e.g. ``{{user.name}}``).
    Unrecognised placeholders are left as-is.
    """

    def _resolve(match: re.Match[str]) -> str:
        path = match.group(1)
        value: Any = variables
        for key in path.split("."):
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return match.group(0)  # leave placeholder unchanged
        if value is None:
            return match.group(0)
        return str(value)

    return re.sub(r"\{\{([\w.]+)\}\}", _resolve, template)


def to_ld_context(client: Any, context: dict[str, Any]) -> Any:
    """
    Convert a plain-dict ``LDContext`` to an ``ldclient.Context`` for the real
    SDK. Only converts when the client is an actual ``ldclient.LDClient``
    instance — mock clients used in tests receive the dict unchanged.
    """
    try:
        import ldclient as _ld

        if isinstance(client, _ld.LDClient):
            return _ld.Context.from_dict(context)
    except Exception:
        pass
    return context


def select_handler(
    config: AiConfigRep,
    meta: VariationMeta,
    handlers: list[ProviderHandler],
    *,
    strict: bool = True,
) -> ProviderHandler:
    """
    Selects a handler from *handlers* based on the provider and mode in *config*/*meta*.

    Resolution order:
    1. Exact ``(provider, mode)`` match. A ``providers`` list on an exact handler is ignored.
    2. Wildcard ``("*", mode)`` whose ``providers`` list contains the name. The
       shortest list wins; equal lengths keep the earlier registration.
    3. Unscoped wildcard ``("*", mode)`` (``providers`` is ``None``).
    4. (Non-strict only) Provider-only match, then single-handler fallback.
       A sole handler whose allowlist omits the name is not used.

    When *strict* is ``True`` (default, used by ``config()``), steps 1–3 are tried
    and a descriptive error is raised if none match.

    When *strict* is ``False`` (used by ``graph()``), resolution falls back
    progressively through the provider-only match and the single-handler fallback.
    """
    provider = (
        (config.get("provider") or {}).get("name") if isinstance(config, dict) else None
    )
    if not provider:
        raise ValueError("Provider not found")

    mode = normalize_mode(meta.get("mode") if isinstance(meta, dict) else None)

    chosen = select_mode_handler(handlers, provider, mode)
    if chosen is not None:
        return cast(ProviderHandler, chosen)

    if strict:
        has_coverage = any(
            covers_provider_name(handler, provider) for handler in handlers
        )
        if not has_coverage:
            raise ValueError(f"Handler for provider {provider} not found")
        raise ValueError(f"Handler for provider {provider} with mode {mode} not found")

    by_provider = next(
        (
            h
            for h in handlers
            if (key := handler_key(h)) is not None and key[0] == provider
        ),
        None,
    )
    if by_provider:
        return by_provider

    if len(handlers) == 1:
        only = handlers[0]
        allow = getattr(only, "providers", None)
        if allow is not None and provider not in tuple(allow):
            raise ValueError(f"Handler for provider {provider} not found")
        return only

    raise ValueError(f"Handler for provider {provider} not found")


def model_stamps_from_meta(meta: Any) -> dict[str, Any]:
    """
    Copies the pinned model-config identity (``modelKey``, ``modelVersion``)
    from a variation's ``_ldMeta`` into a dict that can be merged into
    ``TrackData``. Keys are omitted (never set to ``None``) when absent; an
    empty ``modelKey`` is treated as absent and ``modelVersion`` is coerced to
    ``int``. Gonfalon's cost attribution reads these two fields from every
    ``$ld:ai:*`` event payload.
    """
    if not isinstance(meta, dict):
        return {}
    stamps: dict[str, Any] = {}
    model_key = meta.get("modelKey")
    if isinstance(model_key, str) and model_key:
        stamps["modelKey"] = model_key
    model_version = _coerce_model_version(meta.get("modelVersion"))
    if model_version is not None:
        stamps["modelVersion"] = model_version
    return stamps


def _coerce_model_version(value: Any) -> int | None:
    """
    Coerces an ``_ldMeta.modelVersion`` value to ``int``. Accepts ``int``
    (but not ``bool``), integral ``float`` and integer-looking ``str``;
    returns ``None`` for anything else. ``_ldMeta`` is an untyped flag payload,
    so a malformed value must be dropped rather than abort the invocation.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def omit_model_stamps(track_data: Mapping[str, Any]) -> dict[str, Any]:
    """
    Returns a copy of ``track_data`` without ``modelKey`` / ``modelVersion``.
    Used when overlaying a judge's ``track_data`` on its parent's so a judge
    without a pinned model config does not inherit the parent's identity.
    """
    return {
        k: v for k, v in track_data.items() if k not in ("modelKey", "modelVersion")
    }


def make_track_data(node: GraphNode, graph_key: str, run_id: str) -> dict[str, Any]:
    """
    Builds the standard tracking payload for a graph node event.
    Shared by all native graph adapters (openai-agents, claude-agents, langchain-agents).
    """
    from .tracking import _try_get_environment_id  # late import: tracking imports utils

    meta = node.meta if isinstance(node.meta, dict) else {}
    config = node.config if isinstance(node.config, dict) else {}
    track_data: dict[str, Any] = {
        "runId": run_id,
        "configKey": node.key,
        "variationKey": meta.get("variationKey", ""),
        "version": meta.get("version", 1),
        "modelName": config.get("model", {}).get("name", ""),
        "providerName": config.get("provider", {}).get("name", ""),
        **model_stamps_from_meta(meta),
        "graphKey": graph_key,
    }
    environment_id = _try_get_environment_id()
    if environment_id:
        track_data["environmentId"] = environment_id
    return track_data


def make_graph_track_data(graph_key: str, run_id: str) -> dict[str, Any]:
    """
    Builds the tracking payload for a native graph run as a whole.

    The graph flag is itself the AI Config the trace belongs to, so its key is
    both the config key and the graph key -- the same choice ``graph.py`` makes
    for the SDK's own graph runner. There is no model or variation to report: a
    graph flag carries a topology, and ``GraphDefinition`` does not expose its
    ``_ldMeta``.

    Native graph adapters pass this to ``set_ld_span_attributes`` so the
    ``launchdarkly.graph`` span can be found by an AI Config Monitoring query.
    """
    from .tracking import _try_get_environment_id  # late import: tracking imports utils

    track_data: dict[str, Any] = {
        "runId": run_id,
        "configKey": graph_key,
        "variationKey": "",
        "version": 1,
        "modelName": "",
        "providerName": "",
        "graphKey": graph_key,
    }
    environment_id = _try_get_environment_id()
    if environment_id:
        track_data["environmentId"] = environment_id
    return track_data


def _usable_context_key(value: Any) -> str | None:
    return value if isinstance(value, str) and value != "" else None


def _escape_canonical_part(value: str) -> str:
    return value.replace("%", "%25").replace(":", "%3A")


def _compact_context_keys_json(keys: dict[str, str]) -> str:
    """Compact JSON of per-kind keys in lexicographic kind order."""
    parts = [
        f"{json.dumps(kind, ensure_ascii=False)}:{json.dumps(keys[kind], ensure_ascii=False)}"
        for kind in sorted(keys)
    ]
    return "{" + ",".join(parts) + "}"


def _context_identity_from_ld_context(
    ld_context: Any,
) -> tuple[str, dict[str, str]] | None:
    """Canonical key plus per-kind map, or None when there is no usable identity.

    Never raises.
    """
    try:
        if not isinstance(ld_context, dict):
            return None

        if ld_context.get("kind") == "multi":
            raw: dict[str, str] = {}
            for kind, value in ld_context.items():
                if kind in ("kind", "_meta") or not isinstance(value, dict):
                    continue
                key = _usable_context_key(value.get("key"))
                if key is not None:
                    raw[kind] = key
            kinds = sorted(raw)
            if not kinds:
                return None
            keys = {kind: raw[kind] for kind in kinds}
            canonical = ":".join(
                f"{_escape_canonical_part(kind)}:{_escape_canonical_part(raw[kind])}"
                for kind in kinds
            )
            return canonical, keys

        key = _usable_context_key(ld_context.get("key"))
        if key is None:
            return None
        if "kind" not in ld_context:
            kind = "user"
        else:
            kind_value = ld_context["kind"]
            if not isinstance(kind_value, str) or not kind_value:
                return None
            kind = kind_value
        keys = {kind: key}
        canonical = (
            key
            if kind == "user"
            else f"{_escape_canonical_part(kind)}:{_escape_canonical_part(key)}"
        )
        return canonical, keys
    except Exception:
        return None


_SPAN_ATTRIBUTES_KEY = "__ld_span"
_NO_FEATURE_FLAG_EVENT_KEY = "__ld_no_feature_flag_event"


def _without_span_attributes(variables: dict[str, Any] | None) -> dict[str, Any]:
    return {
        k: v
        for k, v in (variables or {}).items()
        if k not in (_SPAN_ATTRIBUTES_KEY, _NO_FEATURE_FLAG_EVENT_KEY, _SPENT_USAGE_KEY)
    }


def set_ld_span_attributes(
    span: Any, variables: dict[str, Any] | None, *, capture_content: bool | None = None
) -> None:
    """
    Sets LaunchDarkly config-identifying attributes on an OTel span and emits
    the ``feature_flag`` span event required by the AI Config Monitoring Traces
    tab.

    Reads the ``__ld`` entry injected into *variables* by
    ``execute_and_track`` / ``execute_and_stream``, so handlers never need to
    receive ``TrackData`` directly. Context identity is read from
    ``variables.ldContext``, never from ``TrackData``.

    Span attributes (LLM dashboard discovery and custom queries):

    * ``launchdarkly.operation.type`` = ``'gen_ai'``
    * ``launchdarkly.config.key``     = configKey
    * ``launchdarkly.variation.key``  = variationKey
    * ``launchdarkly.run.id``         = runId
    * ``launchdarkly.graph.key``      = graphKey  (only when present)
    * ``launchdarkly.environment.id`` = environmentId  (only when present; the
      same value as the event's ``feature_flag.set.id``, and written even when
      the event is left off, as on a shadow's root, so Monitoring can still
      scope the trace to an environment)
    * ``context.contextKeys.<kind>``  = raw per-kind key (when ldContext has identity)

    Span event (required for AI Config Monitoring Traces tab correlation):
    ``name='feature_flag'`` with ``feature_flag.key``,
    ``feature_flag.provider.name``, ``feature_flag.result.variant`` (the
    served variation key, when non-empty), ``feature_flag.result.value``
    (see below), ``feature_flag.set.id`` (when
    ``LD_ENVIRONMENT_ID`` is set or the TS SDK auto-resolved it),
    ``feature_flag.context.id``, and ``feature_flag.contextKeys`` (when
    ``ldContext`` has a usable identity).

    ``feature_flag.result.value`` follows content capture. With
    *capture_content* on and the raw variation in ``variables['__ldValue']``,
    it is ``json.dumps`` of that variation, as the ``ldotel`` tracing hook
    writes it with value inclusion on. Otherwise, when the variation key is
    non-empty, it is ``json.dumps`` of the key, so a prompt never leaves the
    process without consent. Otherwise it is omitted (native-graph spans).
    *capture_content* left as ``None`` trusts the core: ``execute_and_track``
    and ``execute_and_stream`` only pass ``__ldValue`` to a handler whose
    effective setting is on, so the value is written whenever it is present.
    Only an explicit ``False`` suppresses it.
    """
    span.set_attribute("launchdarkly.operation.type", "gen_ai")
    if not variables:
        return
    ld = variables.get("__ld")
    if not ld:
        return
    span.set_attribute("launchdarkly.config.key", ld.get("configKey", ""))
    span.set_attribute("launchdarkly.variation.key", ld.get("variationKey", ""))
    span.set_attribute("launchdarkly.run.id", ld.get("runId", ""))
    if ld.get("graphKey"):
        span.set_attribute("launchdarkly.graph.key", ld["graphKey"])
    environment_id = ld.get("environmentId")
    if environment_id:
        span.set_attribute("launchdarkly.environment.id", environment_id)
    extra = variables.get(_SPAN_ATTRIBUTES_KEY)
    if isinstance(extra, dict):
        for name, value in extra.items():
            span.set_attribute(name, value)

    feature_flag_attrs: dict[str, str] = {
        "feature_flag.key": ld.get("configKey", ""),
        "feature_flag.provider.name": "LaunchDarkly",
    }
    variation_key = ld.get("variationKey")
    if isinstance(variation_key, str) and variation_key:
        feature_flag_attrs["feature_flag.result.variant"] = variation_key
    if capture_content is not False and variables.get("__ldValue") is not None:
        feature_flag_attrs["feature_flag.result.value"] = json.dumps(
            variables["__ldValue"]
        )
    elif isinstance(variation_key, str) and variation_key:
        feature_flag_attrs["feature_flag.result.value"] = json.dumps(variation_key)
    if environment_id:
        feature_flag_attrs["feature_flag.set.id"] = environment_id

    identity = _context_identity_from_ld_context(variables.get("ldContext"))
    if identity is not None:
        canonical, keys = identity
        feature_flag_attrs["feature_flag.context.id"] = canonical
        feature_flag_attrs["feature_flag.contextKeys"] = _compact_context_keys_json(
            keys
        )
        for kind, key in keys.items():
            span.set_attribute(f"context.contextKeys.{kind}", key)

    if not variables.get(_NO_FEATURE_FLAG_EVENT_KEY):
        span.add_event("feature_flag", feature_flag_attrs)


def parse_json_with_possible_fences(raw_text: str) -> Any | None:
    """
    Parses a JSON string that may be wrapped in markdown code fences
    (` ```json ` or bare ` ``` `). Also handles text with a preamble before
    the fence block. Returns ``None`` if the text cannot be parsed as valid
    JSON after fence removal.
    """
    trimmed = raw_text.strip()

    try:
        return json.loads(trimmed)
    except (json.JSONDecodeError, ValueError):
        pass

    # Strip leading/trailing fences (text starts with the fence)
    stripped = re.sub(r"^```json\r?\n", "", trimmed)
    stripped = re.sub(r"^```\r?\n", "", stripped)
    stripped = re.sub(r"\r?\n```$", "", stripped)
    stripped = stripped.strip()

    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        pass

    # Find a code fence block anywhere in the text (preamble before the fence)
    fence_match = re.search(r"```(?:json)?\r?\n([\s\S]*?)\r?\n```", trimmed)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except (json.JSONDecodeError, ValueError):
            pass

    return None


_warned_native_tools: set[str] = set()


def is_function_tool(handler: Any, name: str) -> TypeGuard[Callable[..., Any]]:
    """
    Whether a handler may send ``handler`` to the model as a function tool. A ``NativeTool``,
    or the tracking stub ``wrap_tool_handlers`` makes from one, is a provider built-in, never a
    function tool: a handler with no built-in for it skips it, warning once per tool key.
    """
    if isinstance(handler, NativeTool) or isinstance(
        getattr(handler, NATIVE_TOOL_KEY, None), NativeTool
    ):
        if name not in _warned_native_tools:
            _warned_native_tools.add(name)
            logger.warning(
                'Skipping native tool "%s": this handler has no built-in tool for it.',
                name,
            )
        return False
    return callable(handler)


def _resolve_output_format_response(
    raw_response: Any, output_format: dict[str, Any] | None
) -> Any:
    """
    Attempts to parse JSON from *raw_response* when ``output_format`` is set.
    Returns the parsed dict when successful, or the raw string when the model
    did not produce valid JSON (best-effort — agents and streaming responses
    cannot guarantee structured output).
    """
    if not output_format:
        return raw_response if raw_response is not None else ""
    if not isinstance(raw_response, str):
        return raw_response
    parsed = parse_json_with_possible_fences(raw_response)
    return parsed if parsed is not None else raw_response
