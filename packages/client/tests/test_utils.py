"""
Tests for parse_template, parse_json_with_possible_fences,
parse_usage, normalize_mode, create_handler.
"""

from typing import Any

import pytest

from launchdarkly_ai_server import (
    ProviderHandler,
    create_handler,
    make_track_data,
    model_stamps_from_meta,
    normalize_mode,
    omit_model_stamps,
    parse_json_with_possible_fences,
    parse_template,
    parse_usage,
    validate_max_retries,
)
from launchdarkly_ai_server.utils import (
    bedrock_litellm_name,
    bedrock_model_id,
    litellm_model_name,
    make_graph_track_data,
    model_parameters,
)

# ---------------------------------------------------------------------------
# ?3.1 parse_template
# ---------------------------------------------------------------------------


class TestParseTemplate:
    def test_simple_substitution(self) -> None:
        assert parse_template("Hello {{name}}", {"name": "world"}) == "Hello world"

    def test_multiple_placeholders(self) -> None:
        result = parse_template(
            "{{greeting}} {{name}}", {"greeting": "Hi", "name": "Alice"}
        )
        assert result == "Hi Alice"

    def test_unknown_placeholder_preserved(self) -> None:
        result = parse_template("Hello {{missing}}", {})
        assert result == "Hello {{missing}}"

    def test_dot_notation_access(self) -> None:
        result = parse_template("Hi {{user.name}}", {"user": {"name": "Alice"}})
        assert result == "Hi Alice"

    def test_partial_dot_notation_miss(self) -> None:
        result = parse_template("{{user.missing}}", {"user": {}})
        assert result == "{{user.missing}}"

    def test_deeply_nested_value(self) -> None:
        result = parse_template("{{a.b.c}}", {"a": {"b": {"c": 42}}})
        assert result == "42"

    def test_non_string_value_coerced(self) -> None:
        assert parse_template("{{n}}", {"n": 123}) == "123"
        assert parse_template("{{b}}", {"b": True}) == "True"

    def test_empty_variables_map(self) -> None:
        result = parse_template("Hello {{name}}", {})
        assert result == "Hello {{name}}"

    def test_no_placeholders_in_template(self) -> None:
        result = parse_template("Hello world", {"name": "ignored"})
        assert result == "Hello world"


# ---------------------------------------------------------------------------
# ?3.2 parse_json_with_possible_fences
# ---------------------------------------------------------------------------


class TestParseJsonWithPossibleFences:
    def test_plain_json(self) -> None:
        assert parse_json_with_possible_fences('{"a":1}') == {"a": 1}

    def test_fenced_with_json_tag(self) -> None:
        result = parse_json_with_possible_fences('```json\n{"a":1}\n```')
        assert result == {"a": 1}

    def test_fenced_with_bare_backticks(self) -> None:
        result = parse_json_with_possible_fences('```\n{"a":1}\n```')
        assert result == {"a": 1}

    def test_whitespace_around_fences(self) -> None:
        result = parse_json_with_possible_fences('```json\n\n{"a":1}\n\n```')
        assert result == {"a": 1}

    def test_invalid_json_returns_none(self) -> None:
        assert parse_json_with_possible_fences("not json") is None

    def test_invalid_json_no_error_log(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        parse_json_with_possible_fences("not json")
        captured = capsys.readouterr()
        assert "Error" not in captured.err
        assert "error" not in captured.err

    def test_nested_json_objects_and_arrays(self) -> None:
        data = {"a": [1, {"b": True}]}
        import json

        result = parse_json_with_possible_fences(json.dumps(data))
        assert result == data

    def test_windows_crlf_json_fence(self) -> None:
        result = parse_json_with_possible_fences('```json\r\n{"a":1}\r\n```')
        assert result == {"a": 1}

    def test_windows_crlf_bare_fence(self) -> None:
        result = parse_json_with_possible_fences('```\r\n{"a":1}\r\n```')
        assert result == {"a": 1}

    def test_leading_whitespace_before_fence(self) -> None:
        result = parse_json_with_possible_fences('  ```json\n{"a":1}\n```')
        assert result == {"a": 1}


# ---------------------------------------------------------------------------
# ?3.3 parse_usage
# ---------------------------------------------------------------------------


class TestParseUsage:
    def test_input_tokens_output_tokens(self) -> None:
        result = parse_usage({"input_tokens": 10, "output_tokens": 5})
        assert result == {"input": 10, "output": 5, "total": 15}

    def test_camel_case_keys(self) -> None:
        result = parse_usage({"inputTokens": 10, "outputTokens": 5})
        assert result == {"input": 10, "output": 5, "total": 15}

    def test_short_keys(self) -> None:
        result = parse_usage({"input": 10, "output": 5})
        assert result == {"input": 10, "output": 5, "total": 15}

    def test_total_is_computed(self) -> None:
        result = parse_usage({"input_tokens": 3, "output_tokens": 7})
        assert result["total"] == 10

    def test_unknown_keys_returns_zeros(self) -> None:
        result = parse_usage({"foo": 1, "bar": 2})
        assert result == {"input": 0, "output": 0, "total": 0}

    def test_first_matching_pair_wins(self) -> None:
        result = parse_usage(
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "inputTokens": 99,
                "outputTokens": 99,
            }
        )
        assert result["input"] == 10
        assert result["output"] == 5


# ---------------------------------------------------------------------------
# ?3.4 normalize_mode
# ---------------------------------------------------------------------------


class TestNormalizeMode:
    def test_agent_stays_agent(self) -> None:
        assert normalize_mode("agent") == "agent"

    def test_completion_becomes_messages(self) -> None:
        assert normalize_mode("completion") == "messages"

    def test_judge_becomes_messages(self) -> None:
        assert normalize_mode("judge") == "messages"

    def test_none_becomes_messages(self) -> None:
        assert normalize_mode(None) == "messages"

    def test_unrecognized_string_becomes_messages(self) -> None:
        assert normalize_mode("unknown") == "messages"


# ---------------------------------------------------------------------------
# ?3.15 create_handler
# ---------------------------------------------------------------------------


class TestCreateHandler:
    def test_attaches_provides_for(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "ok"}

        h = create_handler(("MyProvider", "messages"), fn)
        assert h.provides_for == ("MyProvider", "messages")

    def test_providers_defaults_to_none(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "ok"}

        h = create_handler(("*", "messages"), fn)
        assert h.providers is None

    def test_attaches_providers(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "ok"}

        h = create_handler(("*", "messages"), fn, providers=["Bedrock", "Anthropic"])
        assert h.provides_for == ("*", "messages")
        assert h.providers == ("Bedrock", "Anthropic")

    def test_rejects_an_empty_provider_list(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "ok"}

        with pytest.raises(ValueError, match="providers"):
            create_handler(("*", "messages"), fn, providers=[])

    def test_rejects_a_blank_provider_name(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "ok"}

        with pytest.raises(ValueError, match="providers"):
            create_handler(("*", "messages"), fn, providers=["Bedrock", ""])

    @pytest.mark.parametrize("name", [" Bedrock", "Bedrock ", "\tBedrock"])
    def test_rejects_a_provider_name_with_surrounding_whitespace(
        self, name: str
    ) -> None:
        async def fn(*args: object, **kwargs: object) -> dict:
            return {"output": "ok"}

        with pytest.raises(ValueError, match="providers"):
            create_handler(("*", "messages"), fn, providers=[name])

    def test_rejects_a_bare_string(self) -> None:
        async def fn(*args: object, **kwargs: object) -> dict:
            return {"output": "ok"}

        with pytest.raises(ValueError, match="providers"):
            create_handler(("*", "messages"), fn, providers="Bedrock")

    def test_drops_repeated_names_keeping_first_seen_order(self) -> None:
        async def fn(*args: object, **kwargs: object) -> dict:
            return {"output": "ok"}

        h = create_handler(
            ("*", "messages"), fn, providers=["Bedrock", "Anthropic", "Bedrock"]
        )
        assert h.providers == ("Bedrock", "Anthropic")

    def test_provider_handler_validates_and_copies_providers(self) -> None:
        async def fn(*args: object, **kwargs: object) -> dict:
            return {"output": "ok"}

        with pytest.raises(ValueError, match="providers"):
            ProviderHandler(fn, ("*", "messages"), providers=[])
        names = ["Bedrock"]
        h = ProviderHandler(fn, ("*", "messages"), providers=names)
        names.append("OpenAI")
        assert h.providers == ("Bedrock",)

    def test_provider_handler_takes_providers_by_keyword_only(self) -> None:
        async def fn(*args: object, **kwargs: object) -> dict:
            return {"output": "ok"}

        with pytest.raises(TypeError):
            ProviderHandler(fn, ("*", "messages"), None, None, ["Bedrock"])  # type: ignore[misc]

    def test_returns_callable(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "ok"}

        h = create_handler(("MyProvider", "messages"), fn)
        assert callable(h)

    async def test_callable_behaves_identically(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "test-output"}

        h = create_handler(("MyProvider", "messages"), fn)
        result = await h({}, "hi", {}, {})  # type: ignore[arg-type]
        assert result["output"] == "test-output"

    def test_works_with_agent_mode(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {}

        h = create_handler(("MyProvider", "agent"), fn)
        assert h.provides_for == ("MyProvider", "agent")

    def test_works_with_messages_mode(self) -> None:
        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {}

        h = create_handler(("MyProvider", "messages"), fn)
        assert h.provides_for == ("MyProvider", "messages")

    def test_returned_handler_wraps_original_callable(self) -> None:
        """In Python, create_handler returns a ProviderHandler wrapper (a callable class)
        that holds the original function. The returned object is callable and callable
        invocation reaches the original function. This is the Python adaptation of the
        TS 'same callable reference' spec."""

        async def fn(
            config: object,
            user_input: object,
            tool_handlers: object,
            variables: object,
            history: object = None,
        ) -> dict:  # type: ignore[override]
            return {"output": "original"}

        h = create_handler(("MyProvider", "messages"), fn)
        assert callable(h)
        # The original function is accessible via _fn attribute
        assert h._fn is fn


class TestMakeTrackData:
    """Model stamps — shared node-trackData builder for native graph adapters."""

    def _node(self, meta: dict) -> Any:
        from launchdarkly_ai_server.types import GraphNode

        return GraphNode(
            key="node-a",
            config={"model": {"name": "gpt-4"}, "provider": {"name": "OpenAI"}},
            meta=meta,
        )

    def test_copies_model_key_and_version_from_meta(self) -> None:
        td = make_track_data(
            self._node(
                {
                    "variationKey": "v1",
                    "version": 1,
                    "modelKey": "my-model",
                    "modelVersion": 3,
                }
            ),
            "graph-key",
            "run-1",
        )
        assert td["modelKey"] == "my-model"
        assert td["modelVersion"] == 3
        assert td["graphKey"] == "graph-key"

    def test_omits_model_key_and_version_when_absent(self) -> None:
        td = make_track_data(
            self._node({"variationKey": "v1", "version": 1}), "graph-key", "run-1"
        )
        assert "modelKey" not in td
        assert "modelVersion" not in td

    def test_carries_the_environment_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LD_ENVIRONMENT_ID", "env-abc")
        td = make_track_data(
            self._node({"variationKey": "v1", "version": 1}), "graph-key", "run-1"
        )
        assert td["environmentId"] == "env-abc"

    def test_omits_environment_id_when_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LD_ENVIRONMENT_ID", raising=False)
        td = make_track_data(
            self._node({"variationKey": "v1", "version": 1}), "graph-key", "run-1"
        )
        assert "environmentId" not in td


class TestMakeGraphTrackData:
    """The payload a native graph adapter puts on its ``launchdarkly.graph`` span."""

    def test_uses_the_graph_key_as_the_config_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LD_ENVIRONMENT_ID", "env-abc")
        assert make_graph_track_data("graph-key", "run-1") == {
            "runId": "run-1",
            "configKey": "graph-key",
            "variationKey": "",
            "version": 1,
            "modelName": "",
            "providerName": "",
            "graphKey": "graph-key",
            "environmentId": "env-abc",
        }

    def test_omits_environment_id_when_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LD_ENVIRONMENT_ID", raising=False)
        assert "environmentId" not in make_graph_track_data("graph-key", "run-1")


class TestModelStampsFromMeta:
    """Model stamps — malformed ``modelVersion`` is omitted, never raises."""

    def test_copies_int_version_and_non_empty_key(self) -> None:
        assert model_stamps_from_meta({"modelKey": "m", "modelVersion": 3}) == {
            "modelKey": "m",
            "modelVersion": 3,
        }

    @pytest.mark.parametrize("value", ["3", 3.0])
    def test_coerces_integral_string_and_float(self, value: Any) -> None:
        assert model_stamps_from_meta({"modelVersion": value}) == {"modelVersion": 3}

    @pytest.mark.parametrize(
        "value",
        ["abc", "1.5", 1.5, {}, [], None, True, False, float("nan"), "", "   "],
    )
    def test_omits_malformed_version_without_raising(self, value: Any) -> None:
        stamps = model_stamps_from_meta({"modelVersion": value, "modelKey": "m"})
        assert "modelVersion" not in stamps
        assert stamps["modelKey"] == "m"

    @pytest.mark.parametrize("value", [123, {}, ["a"], True, ""])
    def test_omits_non_string_or_empty_model_key(self, value: Any) -> None:
        stamps = model_stamps_from_meta({"modelKey": value, "modelVersion": 1})
        assert "modelKey" not in stamps
        assert stamps["modelVersion"] == 1

    def test_non_dict_meta_returns_empty(self) -> None:
        assert model_stamps_from_meta(None) == {}
        assert model_stamps_from_meta("nope") == {}


class TestOmitModelStamps:
    def test_removes_only_the_two_stamp_keys(self) -> None:
        td = {"runId": "r", "graphKey": "g", "modelKey": "m", "modelVersion": 1}
        assert omit_model_stamps(td) == {"runId": "r", "graphKey": "g"}

    def test_does_not_mutate_input(self) -> None:
        td = {"runId": "r", "modelKey": "m"}
        omit_model_stamps(td)
        assert td == {"runId": "r", "modelKey": "m"}


class TestModelParameters:
    def test_returns_the_parameters_dict(self) -> None:
        config = {"model": {"name": "gpt-4o", "parameters": {"temperature": 0.2}}}
        assert model_parameters(config) == {"temperature": 0.2}

    def test_returns_a_fresh_dict_not_the_original(self) -> None:
        original = {"temperature": 0.2}
        config = {"model": {"name": "gpt-4o", "parameters": original}}
        result = model_parameters(config)
        result["temperature"] = 99
        assert original["temperature"] == 0.2

    @pytest.mark.parametrize(
        "model",
        [None, {}, {"name": "gpt-4o"}, {"name": "gpt-4o", "parameters": None}],
    )
    def test_returns_empty_dict_when_parameters_absent(self, model: Any) -> None:
        config: dict[str, Any] = {}
        if model is not None:
            config["model"] = model
        assert model_parameters(config) == {}

    @pytest.mark.parametrize("parameters", ["not-a-dict", 1, ["a", "b"], True])
    def test_returns_empty_dict_when_parameters_not_a_mapping(
        self, parameters: Any
    ) -> None:
        config = {"model": {"name": "gpt-4o", "parameters": parameters}}
        assert model_parameters(config) == {}

    def test_ignores_non_dict_config(self) -> None:
        assert model_parameters("not-a-config") == {}  # type: ignore[arg-type]

    def test_never_reads_custom(self) -> None:
        config = {
            "model": {
                "name": "gpt-4o",
                "parameters": {"temperature": 0.2},
                "custom": {"secret": "value"},
            }
        }
        result = model_parameters(config)
        assert "secret" not in result
        assert "custom" not in result


# ---------------------------------------------------------------------------
# is_function_tool
# ---------------------------------------------------------------------------


def test_is_function_tool_accepts_a_callable_and_rejects_a_missing_handler() -> None:
    from launchdarkly_ai_server import is_function_tool

    assert is_function_tool(lambda: 1, "fn") is True
    assert is_function_tool(None, "missing") is False


def test_is_function_tool_rejects_a_native_tool_and_its_stub_warning_once_per_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from launchdarkly_ai_server import NativeTool, is_function_tool, wrap_tool_handlers

    native = NativeTool("WebSearch")
    stub = wrap_tool_handlers({"utils-web": native}, {"kind": "user", "key": "u"}, {})[
        "utils-web"
    ]
    assert callable(stub)
    with caplog.at_level("WARNING"):
        assert is_function_tool(stub, "utils-web") is False
        assert is_function_tool(native, "utils-web") is False
        assert is_function_tool(native, "utils-other") is False
    assert [r.getMessage() for r in caplog.records] == [
        'Skipping native tool "utils-web": this handler has no built-in tool for it.',
        'Skipping native tool "utils-other": this handler has no built-in tool for it.',
    ]


class TestValidateMaxRetries:
    """A factory refuses a value that is not a non-negative int, naming the option."""

    @pytest.mark.parametrize("value", [None, 0, 1, 7, 50])
    def test_accepts_none_and_non_negative_ints(self, value: int | None) -> None:
        assert validate_max_retries(value) == value

    @pytest.mark.parametrize("value", [True, False, 2.0, "3", [3]])
    def test_refuses_non_integers_with_type_error(self, value: Any) -> None:
        with pytest.raises(TypeError, match="max_retries"):
            validate_max_retries(value)

    @pytest.mark.parametrize("value", [-1, -50])
    def test_refuses_negatives_with_value_error(self, value: int) -> None:
        with pytest.raises(ValueError, match="max_retries"):
            validate_max_retries(value)


class TestBedrockModelId:
    @pytest.mark.parametrize(
        ("model_id", "region", "expected"),
        [
            ("anthropic.claude-opus-5-5", "us", "us.anthropic.claude-opus-5-5"),
            ("anthropic.claude-opus-5-5", "global", "global.anthropic.claude-opus-5-5"),
            ("anthropic.claude-opus-5-5", " eu. ", "eu.anthropic.claude-opus-5-5"),
            ("us.anthropic.claude-opus-5-5", "us", "us.anthropic.claude-opus-5-5"),
            (
                "global.anthropic.claude-opus-5-5",
                "us",
                "global.anthropic.claude-opus-5-5",
            ),
            (
                "us-gov.anthropic.claude-opus-5-5",
                "us",
                "us-gov.anthropic.claude-opus-5-5",
            ),
            ("apac.anthropic.claude-opus-5-5", "us", "apac.anthropic.claude-opus-5-5"),
            ("ca.anthropic.claude-haiku-5-5", "us", "ca.anthropic.claude-haiku-5-5"),
            ("in.anthropic.claude-haiku-5-5", "us", "in.anthropic.claude-haiku-5-5"),
            ("sa.anthropic.claude-haiku-5-5", "sa", "sa.anthropic.claude-haiku-5-5"),
            ("au.anthropic.claude-haiku-5-5", "eu", "au.anthropic.claude-haiku-5-5"),
            ("jp.anthropic.claude-haiku-5-5", "eu", "jp.anthropic.claude-haiku-5-5"),
            ("eu.anthropic.claude-haiku-5-5", "us", "eu.anthropic.claude-haiku-5-5"),
            ("anthropic.claude-haiku-5-5", "ca", "ca.anthropic.claude-haiku-5-5"),
            ("anthropic.claude-haiku-5-5", "in", "in.anthropic.claude-haiku-5-5"),
            ("anthropic.claude-opus-5-5", None, "anthropic.claude-opus-5-5"),
            ("anthropic.claude-opus-5-5", "", "anthropic.claude-opus-5-5"),
            ("anthropic.claude-opus-5-5", 3, "anthropic.claude-opus-5-5"),
            (
                "arn:aws:bedrock:us-east-1:1:inference-profile/x",
                "us",
                "arn:aws:bedrock:us-east-1:1:inference-profile/x",
            ),
            ("", "us", ""),
        ],
    )
    def test_prefix_is_applied_once(
        self, model_id: str, region: Any, expected: str
    ) -> None:
        assert bedrock_model_id(model_id, region) == expected


@pytest.mark.parametrize(
    ("name", "prefix", "expected"),
    [
        ("amazon.nova-micro-v1:0", "us", "bedrock/us.amazon.nova-micro-v1:0"),
        (
            "Bedrock.anthropic.claude-haiku-4-5-20251001-v1:0",
            "us",
            "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        ),
        ("us.amazon.nova-micro-v1:0", "us", "bedrock/us.amazon.nova-micro-v1:0"),
        ("bedrock/amazon.nova-micro-v1:0", None, "bedrock/amazon.nova-micro-v1:0"),
    ],
)
def test_bedrock_litellm_name(name: str, prefix: str | None, expected: str) -> None:
    assert bedrock_litellm_name(name, prefix) == expected


class TestLitellmModelName:
    @staticmethod
    def _config(name: str, provider: str = "LiteLLM", **model: Any) -> dict[str, Any]:
        return {"provider": {"name": provider}, "model": {"name": name, **model}}

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            (
                "bedrock/anthropic.claude-opus-5-5",
                "bedrock/us.anthropic.claude-opus-5-5",
            ),
            (
                "bedrock/converse/anthropic.claude-opus-5-5",
                "bedrock/converse/us.anthropic.claude-opus-5-5",
            ),
            (
                "bedrock/us.anthropic.claude-opus-5-5",
                "bedrock/us.anthropic.claude-opus-5-5",
            ),
            (
                "bedrock/arn:aws:bedrock:us-east-1:1:application-inference-profile/abc",
                "bedrock/arn:aws:bedrock:us-east-1:1:application-inference-profile/abc",
            ),
        ],
    )
    def test_bedrock_slash_form_prefixes_the_model_id(
        self, name: str, expected: str
    ) -> None:
        assert litellm_model_name(self._config(name, region="us")) == expected

    def test_bare_name_is_prefixed_for_the_bedrock_provider(self) -> None:
        config = self._config("anthropic.claude-opus-5-5", "Bedrock", region="global")
        assert litellm_model_name(config) == "global.anthropic.claude-opus-5-5"

    def test_no_region_keeps_the_name(self) -> None:
        assert (
            litellm_model_name(self._config("bedrock/anthropic.claude-opus-5-5"))
            == "bedrock/anthropic.claude-opus-5-5"
        )
        assert (
            litellm_model_name(self._config("anthropic.claude-opus-5-5", "Bedrock"))
            == "anthropic.claude-opus-5-5"
        )

    def test_non_bedrock_ignores_the_region(self) -> None:
        assert (
            litellm_model_name(self._config("anthropic/claude-sonnet-4", region="us"))
            == "anthropic/claude-sonnet-4"
        )
        assert (
            litellm_model_name(self._config("gpt-4o", "OpenAI", region="us"))
            == "gpt-4o"
        )
        assert (
            litellm_model_name(
                self._config("anthropic/claude-x", "Bedrock", region="us")
            )
            == "anthropic/claude-x"
        )

    def test_missing_model_is_an_empty_name(self) -> None:
        assert litellm_model_name({"provider": {"name": "Bedrock"}}) == ""
