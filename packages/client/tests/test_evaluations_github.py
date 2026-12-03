from __future__ import annotations

import json
from pathlib import Path

import pytest

from launchdarkly_ai_server.evaluations.github import (
    detect_github_context,
    is_pull_request_number,
    read_event_file_utf8,
    resolve_github_context,
)
from launchdarkly_ai_server.evaluations.types import GitHubContext

SHA = "0123456789abcdef0123456789abcdef01234567"


def actions(**overrides: str) -> dict[str, str]:
    return {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "launchdarkly/python-ai-sdk",
        "GITHUB_SHA": SHA,
        **overrides,
    }


def no_file(path: str) -> str:
    raise FileNotFoundError(path)


class TestDetectGitHubContext:
    def test_outside_github_actions_detects_nothing(self) -> None:
        assert detect_github_context({}, no_file) is None
        assert detect_github_context(actions(GITHUB_ACTIONS="false"), no_file) is None

    def test_reads_repository_and_commit(self) -> None:
        assert detect_github_context(actions(), no_file) == {
            "repository": "launchdarkly/python-ai-sdk",
            "commit_sha": SHA,
        }

    def test_reads_the_pull_request_number_from_a_merge_ref(self) -> None:
        def read(path: str) -> str:
            return json.dumps({"pull_request": {"number": 99}})

        assert detect_github_context(
            actions(GITHUB_REF="refs/pull/123/merge", GITHUB_EVENT_PATH="/e.json"),
            read,
        ) == {
            "repository": "launchdarkly/python-ai-sdk",
            "commit_sha": SHA,
            "pull_request_number": 123,
        }

    def test_falls_back_to_pull_request_number_in_the_event_file(self) -> None:
        paths: list[str] = []

        def read(path: str) -> str:
            paths.append(path)
            return json.dumps(
                {"action": "opened", "pull_request": {"number": 42, "head": {}}}
            )

        context = detect_github_context(
            actions(GITHUB_REF="refs/heads/main", GITHUB_EVENT_PATH="/e.json"), read
        )
        assert context is not None
        assert context["pull_request_number"] == 42
        assert paths == ["/e.json"]

    @pytest.mark.parametrize(
        "ref",
        [
            "refs/heads/main",
            "refs/tags/v1.0.0",
            "refs/pull/12/head",
            "refs/pull/abc/merge",
        ],
    )
    def test_no_pull_request_number_for_a_non_pr_ref_and_push_event(
        self, ref: str
    ) -> None:
        def read(path: str) -> str:
            return json.dumps({"ref": ref})

        context = detect_github_context(
            actions(GITHUB_REF=ref, GITHUB_EVENT_PATH="/e.json"), read
        )
        assert context is not None
        assert "pull_request_number" not in context

    @pytest.mark.parametrize(
        "body",
        [
            "not json",
            "",
            "null",
            "[]",
            '{"pull_request":null}',
            '{"pull_request":{"number":"7"}}',
            '{"pull_request":{"number":true}}',
        ],
    )
    def test_skips_the_pull_request_number_for_a_bad_event_file(
        self, body: str
    ) -> None:
        context = detect_github_context(
            actions(GITHUB_EVENT_PATH="/e.json"), lambda path: body
        )
        assert context is not None
        assert "pull_request_number" not in context

    def test_skips_the_pull_request_number_for_a_missing_event_file(self) -> None:
        context = detect_github_context(actions(GITHUB_EVENT_PATH="/e.json"), no_file)
        assert context == {
            "repository": "launchdarkly/python-ai-sdk",
            "commit_sha": SHA,
        }

    def test_without_an_event_path_reads_no_file(self) -> None:
        def read(path: str) -> str:
            raise AssertionError("read the event file")

        assert detect_github_context(actions(), read) is not None

    def test_drops_values_launchdarkly_would_reject(self) -> None:
        assert (
            detect_github_context(
                actions(
                    GITHUB_REPOSITORY="not a repo",
                    GITHUB_SHA="XYZ",
                    GITHUB_REF="refs/pull/0/merge",
                ),
                no_file,
            )
            == {}
        )

    def test_drops_a_pull_request_number_above_the_postgres_integer_max(
        self,
    ) -> None:
        over = detect_github_context(
            actions(GITHUB_REF="refs/pull/2147483648/merge"), no_file
        )
        at_max = detect_github_context(
            actions(GITHUB_REF="refs/pull/2147483647/merge"), no_file
        )
        assert over is not None
        assert "pull_request_number" not in over
        assert at_max is not None
        assert at_max["pull_request_number"] == 2_147_483_647

    def test_reads_os_environ_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in actions().items():
            monkeypatch.setenv(name, value)
        assert detect_github_context(read_event_file=no_file) == {
            "repository": "launchdarkly/python-ai-sdk",
            "commit_sha": SHA,
        }

    def test_reads_a_real_event_file(self, tmp_path: Path) -> None:
        event = tmp_path / "event.json"
        event.write_text(json.dumps({"pull_request": {"number": 7}}), "utf-8")
        context = detect_github_context(actions(GITHUB_EVENT_PATH=str(event)))
        assert context is not None
        assert context["pull_request_number"] == 7

    def test_a_missing_real_event_file_does_not_raise(self, tmp_path: Path) -> None:
        context = detect_github_context(
            actions(GITHUB_EVENT_PATH=str(tmp_path / "missing.json"))
        )
        assert context is not None
        assert "pull_request_number" not in context

    def test_read_event_file_utf8_reads_text(self, tmp_path: Path) -> None:
        event = tmp_path / "event.json"
        event.write_text("{}", "utf-8")
        assert read_event_file_utf8(str(event)) == "{}"


class TestIsPullRequestNumber:
    @pytest.mark.parametrize("value", [1, 42, 2_147_483_647])
    def test_accepts_integers_in_range(self, value: int) -> None:
        assert is_pull_request_number(value)

    @pytest.mark.parametrize("value", [0, -1, 2_147_483_648, 1.0, 1.5, True, "7", None])
    def test_rejects_everything_else(self, value: object) -> None:
        assert not is_pull_request_number(value)


DETECTED: GitHubContext = {
    "repository": "launchdarkly/python-ai-sdk",
    "commit_sha": SHA,
    "pull_request_number": 5,
}


class TestResolveGitHubContext:
    def test_uses_the_detected_values_with_no_option(self) -> None:
        assert resolve_github_context(None, DETECTED) == DETECTED

    def test_a_field_the_caller_sets_wins(self) -> None:
        assert resolve_github_context(
            {"pull_request_number": 8, "repository": "acme/app"},
            DETECTED,
        ) == {
            "repository": "acme/app",
            "commit_sha": SHA,
            "pull_request_number": 8,
        }

    def test_false_turns_provenance_off(self) -> None:
        assert resolve_github_context(False, DETECTED) is None

    def test_nothing_resolved_is_none(self) -> None:
        assert resolve_github_context(None, None) is None
        assert resolve_github_context({}, {}) is None

    def test_caller_fields_are_used_outside_github_actions(self) -> None:
        assert resolve_github_context({"commit_sha": "abc1234"}, None) == {
            "commit_sha": "abc1234"
        }
