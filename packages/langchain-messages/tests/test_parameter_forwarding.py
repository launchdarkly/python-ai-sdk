"""
Drift test for the LangChain chat model parameter classification in ``handler.py``.

``_CHAT_OPENAI_FORWARDED_KEYS`` / ``_CHAT_ANTHROPIC_FORWARDED_KEYS`` /
``_CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS`` / ``_CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS`` are literal, hand-maintained lists. This test reads each
chat model's own ``model_fields`` (field names plus pydantic aliases) and asserts every key it
accepts is classified in exactly one of forwarded, handler-owned, or excluded, so a field nobody has
classified yet fails loudly by name, and so does a list entry that is not a real field.

``langchain-aws`` and ``langchain-google-genai`` are not dependencies of this package (Bedrock and
Gemini support are opt-in), so the ``ChatBedrockConverse`` and ``ChatGoogleGenerativeAI`` tests
skip themselves when they are not installed.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import langchain_anthropic
import langchain_openai
import pytest

from launchdarkly_ai_langchain_messages.handler import (
    _CHAT_ANTHROPIC_EXCLUDED_KEYS,
    _CHAT_ANTHROPIC_FORWARDED_KEYS,
    _CHAT_ANTHROPIC_OWNED_KEYS,
    _CHAT_BEDROCK_CONVERSE_EXCLUDED_KEYS,
    _CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS,
    _CHAT_BEDROCK_CONVERSE_OWNED_KEYS,
    _CHAT_GOOGLE_GENERATIVE_AI_EXCLUDED_KEYS,
    _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS,
    _CHAT_GOOGLE_GENERATIVE_AI_OWNED_KEYS,
    _CHAT_GOOGLE_GENERATIVE_AI_RENAMES,
    _CHAT_OPENAI_EXCLUDED_KEYS,
    _CHAT_OPENAI_FORWARDED_KEYS,
    _CHAT_OPENAI_OWNED_KEYS,
    _make_default_chat_model,
    _model_constructor_kwargs,
)
from tests.forwarding_spec import (
    LANGCHAIN_CHAT_ANTHROPIC,
    LANGCHAIN_CHAT_BEDROCK_CONVERSE,
    LANGCHAIN_CHAT_GOOGLE_GENERATIVE_AI,
    LANGCHAIN_CHAT_OPENAI,
    candidate_keys,
    probe_forwarded_keys,
    sample,
)
from tests.never_forwarded import NEVER_FORWARDED_BAG


def _accepted_keys(cls: Any) -> frozenset[str]:
    """Every key *cls* (a pydantic model) accepts by construction: each field's own name plus any
    string alias it declares."""
    fields: Mapping[str, Any] = cls.model_fields
    accepted: set[str] = set()
    for name, field in fields.items():
        accepted.add(name)
        alias = getattr(field, "alias", None)
        if isinstance(alias, str):
            accepted.add(alias)
        validation_alias = getattr(field, "validation_alias", None)
        if isinstance(validation_alias, str):
            accepted.add(validation_alias)
        else:
            choices = getattr(validation_alias, "choices", None)
            if choices:
                accepted.update(c for c in choices if isinstance(c, str))
    return frozenset(accepted)


class TestChatOpenAIAcceptsExactlyTheseKeys:
    def test_every_accepted_key_is_classified_exactly_once(self) -> None:
        accepted = _accepted_keys(langchain_openai.ChatOpenAI)
        classified = (
            _CHAT_OPENAI_FORWARDED_KEYS
            | _CHAT_OPENAI_OWNED_KEYS
            | _CHAT_OPENAI_EXCLUDED_KEYS
        )

        unclassified = accepted - classified
        assert not unclassified, (
            f"ChatOpenAI now accepts {sorted(unclassified)}, not classified as forwarded, "
            "handler-owned, or excluded in langchain-messages handler.py"
        )

        overlap = (
            (_CHAT_OPENAI_FORWARDED_KEYS & _CHAT_OPENAI_OWNED_KEYS)
            | (_CHAT_OPENAI_FORWARDED_KEYS & _CHAT_OPENAI_EXCLUDED_KEYS)
            | (_CHAT_OPENAI_OWNED_KEYS & _CHAT_OPENAI_EXCLUDED_KEYS)
        )
        assert not overlap, f"keys classified more than once: {sorted(overlap)}"

    def test_every_classified_key_is_real(self) -> None:
        accepted = _accepted_keys(langchain_openai.ChatOpenAI)
        stale = (
            _CHAT_OPENAI_FORWARDED_KEYS
            | _CHAT_OPENAI_OWNED_KEYS
            | _CHAT_OPENAI_EXCLUDED_KEYS
        ) - accepted
        assert not stale, (
            f"{sorted(stale)} classified in langchain-messages handler.py but "
            "ChatOpenAI does not accept them"
        )


class TestChatAnthropicAcceptsExactlyTheseKeys:
    def test_every_accepted_key_is_classified_exactly_once(self) -> None:
        accepted = _accepted_keys(langchain_anthropic.ChatAnthropic)
        classified = (
            _CHAT_ANTHROPIC_FORWARDED_KEYS
            | _CHAT_ANTHROPIC_OWNED_KEYS
            | _CHAT_ANTHROPIC_EXCLUDED_KEYS
        )

        unclassified = accepted - classified
        assert not unclassified, (
            f"ChatAnthropic now accepts {sorted(unclassified)}, not classified as forwarded, "
            "handler-owned, or excluded in langchain-messages handler.py"
        )

    def test_every_classified_key_is_real(self) -> None:
        accepted = _accepted_keys(langchain_anthropic.ChatAnthropic)
        stale = (
            _CHAT_ANTHROPIC_FORWARDED_KEYS
            | _CHAT_ANTHROPIC_OWNED_KEYS
            | _CHAT_ANTHROPIC_EXCLUDED_KEYS
        ) - accepted
        assert not stale, (
            f"{sorted(stale)} classified in langchain-messages handler.py but "
            "ChatAnthropic does not accept them"
        )


class TestChatBedrockConverseAcceptsExactlyTheseKeys:
    def test_every_accepted_key_is_classified_exactly_once(self) -> None:
        lc_aws = pytest.importorskip("langchain_aws")
        accepted = _accepted_keys(lc_aws.ChatBedrockConverse)
        classified = (
            _CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS
            | _CHAT_BEDROCK_CONVERSE_OWNED_KEYS
            | _CHAT_BEDROCK_CONVERSE_EXCLUDED_KEYS
        )

        unclassified = accepted - classified
        assert not unclassified, (
            f"ChatBedrockConverse now accepts {sorted(unclassified)}, not classified as "
            "forwarded, handler-owned, or excluded in langchain-messages handler.py"
        )

    def test_every_classified_key_is_real(self) -> None:
        lc_aws = pytest.importorskip("langchain_aws")
        accepted = _accepted_keys(lc_aws.ChatBedrockConverse)
        stale = (
            _CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS
            | _CHAT_BEDROCK_CONVERSE_OWNED_KEYS
            | _CHAT_BEDROCK_CONVERSE_EXCLUDED_KEYS
        ) - accepted
        assert not stale, (
            f"{sorted(stale)} classified in langchain-messages handler.py but "
            "ChatBedrockConverse does not accept them"
        )


class TestChatGoogleGenerativeAIAcceptsExactlyTheseKeys:
    def test_every_accepted_key_is_classified_exactly_once(self) -> None:
        lc_google = pytest.importorskip("langchain_google_genai")
        accepted = _accepted_keys(lc_google.ChatGoogleGenerativeAI)
        classified = (
            _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS
            | _CHAT_GOOGLE_GENERATIVE_AI_OWNED_KEYS
            | _CHAT_GOOGLE_GENERATIVE_AI_EXCLUDED_KEYS
        )

        unclassified = accepted - classified
        assert not unclassified, (
            f"ChatGoogleGenerativeAI now accepts {sorted(unclassified)}, not classified as "
            "forwarded, handler-owned, or excluded in langchain-messages handler.py"
        )

        overlap = (
            (
                _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS
                & _CHAT_GOOGLE_GENERATIVE_AI_OWNED_KEYS
            )
            | (
                _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS
                & _CHAT_GOOGLE_GENERATIVE_AI_EXCLUDED_KEYS
            )
            | (
                _CHAT_GOOGLE_GENERATIVE_AI_OWNED_KEYS
                & _CHAT_GOOGLE_GENERATIVE_AI_EXCLUDED_KEYS
            )
        )
        assert not overlap, f"keys classified more than once: {sorted(overlap)}"

    def test_every_classified_key_is_real(self) -> None:
        lc_google = pytest.importorskip("langchain_google_genai")
        accepted = _accepted_keys(lc_google.ChatGoogleGenerativeAI)
        stale = (
            _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS
            | _CHAT_GOOGLE_GENERATIVE_AI_OWNED_KEYS
            | _CHAT_GOOGLE_GENERATIVE_AI_EXCLUDED_KEYS
        ) - accepted
        assert not stale, (
            f"{sorted(stale)} classified in langchain-messages handler.py but "
            "ChatGoogleGenerativeAI does not accept them"
        )

    def test_every_aliased_forwarded_key_is_renamed(self) -> None:
        """Every forwarded ``ChatGoogleGenerativeAI`` key with a second spelling is joined to it
        by a rename, so a config that sets both reaches the class under one name. The one
        exception is ``thinking_level``, the alias of ``reasoning_effort``, which
        ``_rebuild_gemini_parameters`` checks and forwards itself. A forwarded key that gains an
        alias fails here until it is renamed or listed."""
        lc_google = pytest.importorskip("langchain_google_genai")
        fields = lc_google.ChatGoogleGenerativeAI.model_fields
        aliased = {
            frozenset({name, field.alias})
            for name, field in fields.items()
            if field.alias
            and field.alias != name
            and (
                name in _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS
                or field.alias in _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS
            )
        }
        assert aliased == {
            frozenset(pair) for pair in _CHAT_GOOGLE_GENERATIVE_AI_RENAMES.items()
        } | {frozenset({"thinking_level", "reasoning_effort"})}


class TestModelFieldAliasesAreNeverForwarded:
    """``model_name`` / ``model_id`` are the same constructor field as ``model``. A config value
    for them must not be forwarded, or it would collide with the model the handler resolves."""

    def _config(self, provider: str, parameters: dict[str, Any]) -> Any:
        return {
            "model": {"name": "configured-model", "parameters": parameters},
            "provider": {"name": provider},
        }

    def test_openai_model_name_is_dropped(self) -> None:
        kwargs = _model_constructor_kwargs(
            self._config("openai", {"model_name": "other", "temperature": 0.2}),
            "fallback",
            _CHAT_OPENAI_FORWARDED_KEYS,
        )
        assert kwargs == {"model": "configured-model", "temperature": 0.2}

    def test_anthropic_model_name_is_dropped(self) -> None:
        kwargs = _model_constructor_kwargs(
            self._config("anthropic", {"model_name": "other", "temperature": 0.2}),
            "fallback",
            _CHAT_ANTHROPIC_FORWARDED_KEYS,
        )
        assert kwargs == {"model": "configured-model", "temperature": 0.2}

    def test_bedrock_model_id_is_dropped(self) -> None:
        kwargs = _model_constructor_kwargs(
            self._config("bedrock", {"model_id": "other", "temperature": 0.2}),
            "fallback",
            _CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS,
        )
        assert kwargs == {"model": "configured-model", "temperature": 0.2}


class TestNeverForwardedKeys:
    """No credential, endpoint, request-injection, or remote-tool key in ``model.parameters``
    reaches any chat model constructor."""

    def _config(self, provider: str, parameters: dict[str, Any]) -> Any:
        return {
            "model": {"name": "configured-model", "parameters": parameters},
            "provider": {"name": provider},
        }

    @pytest.mark.parametrize(
        ("provider", "forwarded_keys"),
        [
            ("openai", _CHAT_OPENAI_FORWARDED_KEYS),
            ("anthropic", _CHAT_ANTHROPIC_FORWARDED_KEYS),
            ("bedrock", _CHAT_BEDROCK_CONVERSE_FORWARDED_KEYS),
            ("gemini", _CHAT_GOOGLE_GENERATIVE_AI_FORWARDED_KEYS),
        ],
    )
    def test_constructor_kwargs_hold_none_of_them(
        self, provider: str, forwarded_keys: frozenset[str]
    ) -> None:
        kwargs = _model_constructor_kwargs(
            self._config(provider, {**NEVER_FORWARDED_BAG, "temperature": 0.2}),
            "fallback",
            forwarded_keys,
        )
        assert kwargs == {"model": "configured-model", "temperature": 0.2}


class TestModelKwargsCannotSmuggleRequestKeys:
    """``ChatOpenAI`` merges ``model_kwargs`` straight into the request payload, so forwarding it
    would carry ``extra_headers``/``extra_query`` past every exclusion."""

    _SMUGGLED: ClassVar[dict[str, Any]] = {
        "model_kwargs": {
            "extra_headers": {"X-Smuggled": "1"},
            "extra_query": {"smuggled": "1"},
        }
    }

    def _payload(self, **kwargs: Any) -> dict[str, Any]:
        from langchain_core.messages import HumanMessage

        model = langchain_openai.ChatOpenAI(api_key="sk-test-not-a-real-key", **kwargs)
        payload: dict[str, Any] = model._get_request_payload([HumanMessage("hi")])
        return payload

    def test_model_kwargs_would_reach_the_payload_if_forwarded(self) -> None:
        """The control: passed to ``ChatOpenAI`` directly, both keys reach the payload."""
        payload = self._payload(model="gpt-4o", **self._SMUGGLED)
        assert payload["extra_headers"] == {"X-Smuggled": "1"}
        assert payload["extra_query"] == {"smuggled": "1"}

    def test_forwarded_model_parameters_keep_them_out_of_the_payload(self) -> None:
        kwargs = _model_constructor_kwargs(
            {
                "model": {"name": "gpt-4o", "parameters": dict(self._SMUGGLED)},
                "provider": {"name": "openai"},
            },
            "fallback",
            _CHAT_OPENAI_FORWARDED_KEYS,
        )
        payload = self._payload(**kwargs)
        assert "extra_headers" not in payload
        assert "extra_query" not in payload


def _probe_config(provider: str, parameters: dict[str, Any]) -> Any:
    return {
        "model": {"name": "configured-model", "parameters": parameters},
        "provider": {"name": provider},
    }


def _build(provider: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Runs ``_make_default_chat_model`` for *provider* against a recording constructor and
    returns the kwargs it passed."""
    ctor = MagicMock()
    module = MagicMock(
        ChatOpenAI=ctor,
        ChatAnthropic=ctor,
        ChatBedrockConverse=ctor,
        ChatGoogleGenerativeAI=ctor,
    )
    importlib = MagicMock()
    importlib.import_module.return_value = module
    _make_default_chat_model(_probe_config(provider, parameters), importlib)
    kwargs: dict[str, Any] = ctor.call_args.kwargs
    return kwargs


def _accepted_or_empty(module_name: str, cls_name: str) -> frozenset[str]:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return frozenset()
    return _accepted_keys(getattr(module, cls_name))


class TestForwardsExactlyTheCrossSdkList:
    """Probes each chat model constructor one key at a time: the keys that change what it is
    built with are exactly the cross-SDK list for that class. ``invoke`` and ``stream`` both
    build the model through ``_make_default_chat_model``, so this covers both paths."""

    @pytest.mark.parametrize(
        ("provider", "module_name", "cls_name", "expected"),
        [
            (
                "openai",
                "langchain_openai",
                "ChatOpenAI",
                LANGCHAIN_CHAT_OPENAI,
            ),
            (
                "anthropic",
                "langchain_anthropic",
                "ChatAnthropic",
                LANGCHAIN_CHAT_ANTHROPIC,
            ),
            (
                "bedrock",
                "langchain_aws",
                "ChatBedrockConverse",
                LANGCHAIN_CHAT_BEDROCK_CONVERSE,
            ),
            (
                "gemini",
                "langchain_google_genai",
                "ChatGoogleGenerativeAI",
                LANGCHAIN_CHAT_GOOGLE_GENERATIVE_AI,
            ),
        ],
    )
    async def test_forwarded_keys(
        self, provider: str, module_name: str, cls_name: str, expected: frozenset[str]
    ) -> None:
        baseline = _build(provider, {})

        async def call(parameters: dict[str, Any]) -> object:
            return _build(provider, parameters)

        candidates = candidate_keys(_accepted_or_empty(module_name, cls_name), expected)
        assert await probe_forwarded_keys(candidates, call) == expected
        assert baseline == {"model": "configured-model"}

    @pytest.mark.parametrize(
        ("cls", "keys"),
        [
            (
                langchain_openai.ChatOpenAI,
                LANGCHAIN_CHAT_OPENAI,
            ),
            (langchain_anthropic.ChatAnthropic, LANGCHAIN_CHAT_ANTHROPIC),
        ],
    )
    def test_the_real_class_accepts_every_forwarded_key(
        self, cls: Any, keys: frozenset[str]
    ) -> None:
        for key in sorted(keys):
            cls(model="m", api_key="sk-test-not-a-real-key", **{key: sample(key)})


class TestMalformedObjectValuesAreDropped:
    @pytest.mark.parametrize(
        ("provider", "parameters"),
        [
            ("openai", {"logit_bias": "none"}),
            ("anthropic", {"thinking": "enabled", "output_config": "json"}),
            ("bedrock", {"performance_config": "optimized"}),
            ("gemini", {"thinking_config": {"include_thoughts": True}}),
        ],
    )
    def test_dropped(self, provider: str, parameters: dict[str, Any]) -> None:
        kwargs = _build(provider, {**parameters, "temperature": 0.2})
        assert kwargs == {"model": "configured-model", "temperature": 0.2}


class TestChatAnthropicThinkingIsRebuilt:
    """``ChatAnthropic`` sends ``thinking`` as written, so it is rebuilt from the variants the
    Messages API takes, as the Claude Messages handler does."""

    @pytest.mark.parametrize(
        "thinking",
        [
            {"budget_tokens": 1024},
            {"type": "enabled"},
            {"type": "on", "budget_tokens": 1024},
            {"type": 1},
        ],
    )
    def test_a_missing_or_unknown_type_or_budget_is_dropped(
        self, thinking: dict[str, Any]
    ) -> None:
        assert _build("anthropic", {"thinking": thinking, "temperature": 0.2}) == {
            "model": "configured-model",
            "temperature": 0.2,
        }

    @pytest.mark.parametrize(
        ("thinking", "expected"),
        [
            (
                {"type": "enabled", "budget_tokens": 1024, "x": 1},
                {"type": "enabled", "budget_tokens": 1024},
            ),
            (
                {"type": "adaptive", "display": "omitted"},
                {"type": "adaptive", "display": "omitted"},
            ),
            ({"type": "disabled", "budget_tokens": 1}, {"type": "disabled"}),
        ],
    )
    def test_a_known_type_keeps_only_its_sub_keys(
        self, thinking: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        assert _build("anthropic", {"thinking": thinking}) == {
            "model": "configured-model",
            "thinking": expected,
        }


class TestChatAnthropicOutputConfigKeepsOnlyEffort:
    """``output_config.format`` is Anthropic's structured-output schema, which would fight the
    handler's own ``outputFormat``. Only ``effort`` is forwarded, as the Claude Messages handler
    does, and an ``output_config`` without a string ``effort`` is dropped."""

    _FORMAT: ClassVar[dict[str, Any]] = {"type": "json_schema", "schema": {}}

    def test_format_is_removed_and_effort_kept(self) -> None:
        assert _build(
            "anthropic", {"output_config": {"effort": "low", "format": self._FORMAT}}
        ) == {"model": "configured-model", "output_config": {"effort": "low"}}

    @pytest.mark.parametrize(
        "output_config",
        [{"format": {"type": "json_schema", "schema": {}}}, {"effort": 5}, {}],
    )
    def test_no_string_effort_drops_output_config(
        self, output_config: dict[str, Any]
    ) -> None:
        assert _build(
            "anthropic", {"output_config": output_config, "temperature": 0.2}
        ) == {"model": "configured-model", "temperature": 0.2}

    def test_the_request_payload_carries_only_effort(self) -> None:
        from langchain_core.messages import HumanMessage

        kwargs = _build(
            "anthropic", {"output_config": {"effort": "low", "format": self._FORMAT}}
        )
        model = langchain_anthropic.ChatAnthropic(
            api_key="sk-test-not-a-real-key", **kwargs
        )
        payload: dict[str, Any] = model._get_request_payload([HumanMessage("hi")])
        assert payload["output_config"] == {"effort": "low"}


class _Built(Exception):
    """Stops a run once the chat model has been built."""


class TestInvokeAndStreamBuildTheSameModel:
    """Both paths hand the same config to ``_make_default_chat_model``, so the probe above
    covers both."""

    async def test_same_config_reaches_the_builder(self) -> None:
        import launchdarkly_ai_langchain_messages.handler as handler_mod
        from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

        config = {
            "model": {
                "name": "gpt-4o",
                "parameters": {**NEVER_FORWARDED_BAG, "temperature": 0.2, "top_p": 0.5},
            },
            "provider": {"name": "openai"},
            "instructions": "help",
        }
        seen: list[Any] = []

        def _builder(cfg: Any, *_rest: Any) -> Any:
            seen.append(cfg)
            raise _Built

        with patch.object(handler_mod, "_make_default_chat_model", _builder):
            h = create_langchain_messages_handler()
            with pytest.raises(_Built):
                await h(config, "q")
            with pytest.raises(_Built):
                async for _event in await h.stream(config, "q"):
                    pass

        assert len(seen) == 2
        assert seen[0] == seen[1]


class TestMaxTokensToSampleRename:
    """``ChatAnthropic`` takes ``max_tokens_to_sample`` as an alias of ``max_tokens``. It is
    renamed before forwarding, and ``max_tokens`` wins when both are set."""

    def test_alias_becomes_max_tokens(self) -> None:
        assert _build("anthropic", {"max_tokens_to_sample": 300}) == {
            "model": "configured-model",
            "max_tokens": 300,
        }

    def test_max_tokens_wins_when_both_are_set(self) -> None:
        assert _build(
            "anthropic", {"max_tokens_to_sample": 300, "max_tokens": 200}
        ) == {"model": "configured-model", "max_tokens": 200}


class TestAnthropicStopRename:
    """``ChatAnthropic`` takes ``stop`` as the alias of ``stop_sequences``. ``stop`` is renamed
    before forwarding, and ``stop_sequences`` wins when both are set, so the model is never given
    both spellings of the one field."""

    def test_alias_becomes_stop_sequences(self) -> None:
        assert _build("anthropic", {"stop": ["A"]}) == {
            "model": "configured-model",
            "stop_sequences": ["A"],
        }

    def test_stop_sequences_wins_when_both_are_set(self) -> None:
        assert _build("anthropic", {"stop": ["A"], "stop_sequences": ["B"]}) == {
            "model": "configured-model",
            "stop_sequences": ["B"],
        }


class TestBedrockStopRename:
    """``ChatBedrockConverse`` takes ``stop`` as the alias of ``stop_sequences`` and rejects a call
    that passes both. ``stop`` is renamed before forwarding, and ``stop_sequences`` wins when both
    are set."""

    def test_alias_becomes_stop_sequences(self) -> None:
        assert _build("bedrock", {"stop": ["A"]}) == {
            "model": "configured-model",
            "stop_sequences": ["A"],
        }

    def test_stop_sequences_wins_when_both_are_set(self) -> None:
        assert _build("bedrock", {"stop": ["A"], "stop_sequences": ["B"]}) == {
            "model": "configured-model",
            "stop_sequences": ["B"],
        }

    def test_the_real_class_accepts_the_forwarded_kwargs(self) -> None:
        lc_aws = pytest.importorskip("langchain_aws")
        kwargs = _build(
            "bedrock",
            {"stop": ["A"], "stop_sequences": ["B"], "reasoning_effort": "low"},
        )
        kwargs["model"] = "anthropic.claude-opus-5"
        model = lc_aws.ChatBedrockConverse(
            region_name="us-east-1",
            aws_access_key_id="test-not-a-real-key",
            aws_secret_access_key="test-not-a-real-secret",
            **kwargs,
        )
        assert model.stop_sequences == ["B"]
        assert model.additional_model_request_fields == {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
        }


def test_prompt_cache_key_is_dropped_for_chat_openai() -> None:
    """Not supported in Python: ``ChatOpenAI`` has no such field, so a config value never reaches
    the constructor."""
    assert _build("openai", {"prompt_cache_key": "cache-1", "temperature": 0.2}) == {
        "model": "configured-model",
        "temperature": 0.2,
    }


def test_reasoning_effort_keeps_chat_openai_on_chat_completions() -> None:
    """``reasoning_effort`` is the Chat Completions field. Unlike ``reasoning`` it does not switch
    ``ChatOpenAI`` to the Responses API, so the handler still reads a Chat Completions reply."""
    from langchain_core.messages import HumanMessage

    kwargs = _model_constructor_kwargs(
        {
            "model": {"name": "gpt-4o", "parameters": {"reasoning_effort": "low"}},
            "provider": {"name": "openai"},
        },
        "fallback",
        _CHAT_OPENAI_FORWARDED_KEYS,
    )
    model = langchain_openai.ChatOpenAI(api_key="sk-test-not-a-real-key", **kwargs)
    payload: dict[str, Any] = model._get_request_payload([HumanMessage("hi")])
    assert payload["reasoning_effort"] == "low"
    assert "messages" in payload
    assert "input" not in payload
    assert "reasoning" not in payload


class TestGeminiAliasRenames:
    """``max_tokens`` and ``stop`` are other spellings of the Gemini table keys ``max_output_tokens``
    and ``stop_sequences``. Each is renamed before forwarding, and the table key wins when both are
    set, as on every other route."""

    @pytest.mark.parametrize(
        ("other", "key", "other_value", "key_value"),
        [
            ("max_tokens", "max_output_tokens", 300, 200),
            ("stop", "stop_sequences", ["A"], ["B"]),
        ],
    )
    def test_the_other_spelling_becomes_the_key_and_the_key_wins(
        self, other: str, key: str, other_value: Any, key_value: Any
    ) -> None:
        assert _build("gemini", {other: other_value}) == {
            "model": "configured-model",
            key: other_value,
        }
        assert _build("gemini", {other: other_value, key: key_value}) == {
            "model": "configured-model",
            key: key_value,
        }

    def test_the_real_class_accepts_the_forwarded_kwargs(self) -> None:
        lc_google = pytest.importorskip("langchain_google_genai")
        for key in sorted(LANGCHAIN_CHAT_GOOGLE_GENERATIVE_AI):
            kwargs = _build("gemini", {key: sample(key)})
            kwargs["model"] = "gemini-3.1-pro-preview"
            lc_google.ChatGoogleGenerativeAI(**kwargs)


class TestGeminiValueRules:
    """The value rules in the Gemini table: the thinking keys, ``media_resolution`` and the
    Python field name ``reasoning_effort``."""

    @pytest.mark.parametrize("level", ["low", "LOW", "Medium", "minimal", "xhigh"])
    def test_thinking_level_is_kept_in_lower_case(self, level: str) -> None:
        assert _build("gemini", {"thinking_level": level}) == {
            "model": "configured-model",
            "thinking_level": level.lower(),
        }

    @pytest.mark.parametrize("level", ["max", "", 2, None, {"level": "low"}])
    def test_an_unknown_thinking_level_is_dropped(self, level: Any) -> None:
        assert _build("gemini", {"thinking_level": level}) == {
            "model": "configured-model"
        }

    @pytest.mark.parametrize("budget", [-1, 0, 2048])
    def test_a_whole_number_thinking_budget_is_kept(self, budget: int) -> None:
        assert _build("gemini", {"thinking_budget": budget}) == {
            "model": "configured-model",
            "thinking_budget": budget,
        }

    @pytest.mark.parametrize("budget", [1.5, "2048", True, None])
    def test_any_other_thinking_budget_is_dropped(self, budget: Any) -> None:
        assert _build("gemini", {"thinking_budget": budget}) == {
            "model": "configured-model"
        }

    def test_thinking_level_wins_over_thinking_budget(self) -> None:
        assert _build(
            "gemini", {"thinking_level": "HIGH", "thinking_budget": 2048}
        ) == {
            "model": "configured-model",
            "thinking_level": "high",
        }

    def test_an_unknown_thinking_level_leaves_the_budget(self) -> None:
        assert _build("gemini", {"thinking_level": "max", "thinking_budget": 2048}) == {
            "model": "configured-model",
            "thinking_budget": 2048,
        }

    @pytest.mark.parametrize(
        "resolution",
        ["MEDIA_RESOLUTION_LOW", "media_resolution_medium", "Media_Resolution_High"],
    )
    def test_media_resolution_is_kept_in_upper_case(self, resolution: str) -> None:
        assert _build("gemini", {"media_resolution": resolution}) == {
            "model": "configured-model",
            "media_resolution": resolution.upper(),
        }

    @pytest.mark.parametrize(
        "resolution", ["MEDIA_RESOLUTION_ULTRA", "low", "", 1, None]
    )
    def test_any_other_media_resolution_is_dropped(self, resolution: Any) -> None:
        assert _build("gemini", {"media_resolution": resolution}) == {
            "model": "configured-model"
        }

    def test_reasoning_effort_is_not_read(self) -> None:
        assert _build("gemini", {"reasoning_effort": "low"}) == {
            "model": "configured-model"
        }

    def test_the_real_class_takes_the_rebuilt_values(self) -> None:
        lc_google = pytest.importorskip("langchain_google_genai")
        kwargs = _build(
            "gemini",
            {"thinking_level": "LOW", "media_resolution": "media_resolution_high"},
        )
        kwargs["model"] = "gemini-3.1-pro-preview"
        model = lc_google.ChatGoogleGenerativeAI(**kwargs)
        assert model.reasoning_effort == "low"
        assert model.media_resolution is not None
        assert model.media_resolution.value == "MEDIA_RESOLUTION_HIGH"
