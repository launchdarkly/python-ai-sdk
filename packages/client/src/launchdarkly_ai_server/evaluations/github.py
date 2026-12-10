"""GitHub Actions provenance for evaluation run creation.

When ``GITHUB_ACTIONS`` is ``"true"``, run creation records ``source: "github"``
and, when present and valid, the repository and commit from the job environment.
Detection never raises: a value LaunchDarkly would reject is dropped rather than
sent, so it cannot fail a run.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

_REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_REPOSITORY_MAX_LENGTH = 200
_COMMIT_SHA_PATTERN = re.compile(r"[0-9a-f]{7,64}")


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value.strip() if value is not None else None


def is_repository(value: object) -> bool:
    """True when ``value`` is an ``owner/name`` repository LaunchDarkly accepts."""
    return (
        isinstance(value, str)
        and len(value) <= _REPOSITORY_MAX_LENGTH
        and _REPOSITORY_PATTERN.fullmatch(value) is not None
    )


def is_commit_sha(value: object) -> bool:
    """True when ``value`` is a lowercase hex commit SHA of 7 to 64 characters."""
    return isinstance(value, str) and _COMMIT_SHA_PATTERN.fullmatch(value) is not None


def evaluation_run_create_body(
    *,
    dataset_id: str | None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build the POST body for creating an evaluation run.

    Outside GitHub Actions the source is ``api``. Inside GitHub Actions
    (``GITHUB_ACTIONS=true``) the source is ``github``, and ``GITHUB_REPOSITORY`` /
    ``GITHUB_SHA`` are copied as ``repository`` / ``commitSha`` when they match
    LaunchDarkly's create-run rules.
    """
    if env is None:
        env = os.environ
    if env.get("GITHUB_ACTIONS") == "true":
        body: dict[str, Any] = {"source": "github"}
        repository = _env_value(env, "GITHUB_REPOSITORY")
        if is_repository(repository):
            body["repository"] = repository
        commit_sha = _env_value(env, "GITHUB_SHA")
        if is_commit_sha(commit_sha):
            body["commitSha"] = commit_sha
    else:
        body = {"source": "api"}
    if dataset_id is not None:
        body["datasetId"] = dataset_id
    return body
