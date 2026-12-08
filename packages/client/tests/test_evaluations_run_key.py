from __future__ import annotations

import hashlib
import re

import pytest

from launchdarkly_ai_server import make_run_key

_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_KEY_MAX_LENGTH = 128


def assert_valid_offline_key(key: str) -> None:
    assert len(key) <= _KEY_MAX_LENGTH
    assert _KEY_RE.fullmatch(key)


class TestMakeRunKey:
    def test_builds_the_model_selector_prefix(self) -> None:
        key = make_run_key("k3f9a2", "OpenAI", "gpt-4.1-mini")
        assert key == "model-selector-k3f9a2-openai-gpt-4.1-mini"
        assert_valid_offline_key(key)

    def test_slugifies_colon_and_slash(self) -> None:
        key = make_run_key(
            "sweep1",
            "Bedrock",
            "us.anthropic.claude-3-5-sonnet-20241022-v1:0",
        )
        assert key == (
            "model-selector-sweep1-bedrock-us.anthropic.claude-3-5-sonnet-20241022-v1-0"
        )
        assert_valid_offline_key(key)

        key = make_run_key("ab12cd", "Custom/Provider", "org/model-name")
        assert key == "model-selector-ab12cd-custom-provider-org-model-name"
        assert_valid_offline_key(key)

    def test_slugifies_other_disallowed_characters(self) -> None:
        key = make_run_key("id1", "Open AI", "gpt 4o!")
        assert key == "model-selector-id1-open-ai-gpt-4o"
        assert_valid_offline_key(key)

    def test_truncates_long_keys_and_appends_body_hash(self) -> None:
        long_model = "x" * 200
        body = f"sweep-provider-{long_model}"
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
        key = make_run_key("sweep", "provider", long_model)
        assert len(key) == 128
        assert key.startswith("model-selector-")
        assert key.endswith(digest)
        assert_valid_offline_key(key)

    def test_hash_is_of_the_untruncated_body(self) -> None:
        provider = "p" * 40
        model = "m" * 80
        body = f"sid-{provider}-{model}"
        expected = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
        key = make_run_key("sid", provider, model)
        assert key.endswith(expected)
        assert len(key) == 128

    def test_rejects_empty_segments(self) -> None:
        with pytest.raises(ValueError, match="empty after slugify"):
            make_run_key(" ", "OpenAI", "gpt-4o")
        with pytest.raises(ValueError, match="empty after slugify"):
            make_run_key("sid", "!!!", "gpt-4o")
