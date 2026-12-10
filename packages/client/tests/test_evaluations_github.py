from __future__ import annotations

import pytest

from launchdarkly_ai_server.evaluations.github import (
    evaluation_run_create_body,
    is_commit_sha,
    is_repository,
)

SHA = "0123456789abcdef0123456789abcdef01234567"


def actions(**overrides: str) -> dict[str, str]:
    return {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "launchdarkly/python-ai-sdk",
        "GITHUB_SHA": SHA,
        **overrides,
    }


class TestEvaluationRunCreateBody:
    def test_outside_github_actions_is_api(self) -> None:
        assert evaluation_run_create_body(dataset_id=None, env={}) == {"source": "api"}
        assert evaluation_run_create_body(
            dataset_id="dataset-id", env={"GITHUB_ACTIONS": "false"}
        ) == {"source": "api", "datasetId": "dataset-id"}

    def test_github_actions_sends_source_and_detected_fields(self) -> None:
        assert evaluation_run_create_body(dataset_id=None, env=actions()) == {
            "source": "github",
            "repository": "launchdarkly/python-ai-sdk",
            "commitSha": SHA,
        }

    def test_github_actions_keeps_dataset_id(self) -> None:
        assert evaluation_run_create_body(dataset_id="dataset-id", env=actions()) == {
            "source": "github",
            "repository": "launchdarkly/python-ai-sdk",
            "commitSha": SHA,
            "datasetId": "dataset-id",
        }

    def test_omits_missing_repository_or_commit(self) -> None:
        assert evaluation_run_create_body(
            dataset_id=None,
            env={"GITHUB_ACTIONS": "true"},
        ) == {"source": "github"}

    def test_drops_values_launchdarkly_would_reject(self) -> None:
        assert evaluation_run_create_body(
            dataset_id=None,
            env=actions(
                GITHUB_REPOSITORY="not a repo",
                GITHUB_SHA="XYZ",
            ),
        ) == {"source": "github"}

    def test_reads_os_environ_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in actions().items():
            monkeypatch.setenv(name, value)
        assert evaluation_run_create_body(dataset_id=None) == {
            "source": "github",
            "repository": "launchdarkly/python-ai-sdk",
            "commitSha": SHA,
        }


class TestValidators:
    def test_repository_accepts_owner_name(self) -> None:
        assert is_repository("acme/support-bot")

    def test_commit_sha_accepts_lowercase_hex(self) -> None:
        assert is_commit_sha("9fceb02")
        assert is_commit_sha(SHA)

    def test_rejects_bad_shapes(self) -> None:
        assert not is_repository("support-bot")
        assert not is_commit_sha("ABC1234")
        assert not is_commit_sha("abcdef")
