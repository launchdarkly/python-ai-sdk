"""GitHub Actions provenance for evaluation runs.

Records which repository, commit and pull request a run came from. Detection
reads the variables GitHub Actions sets on every job and never raises, so it
can never fail a run.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, TypeGuard

from .types import GitHubContext

ReadEventFile = Callable[[str], str]
"""Reads the event payload file at ``GITHUB_EVENT_PATH``. May raise."""

_PULL_REQUEST_REF = re.compile(r"refs/pull/(\d+)/merge")
_REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_REPOSITORY_MAX_LENGTH = 200
_COMMIT_SHA_PATTERN = re.compile(r"[0-9a-f]{7,64}")
# Largest value the server's Postgres ``integer`` column holds.
_PULL_REQUEST_NUMBER_MAX = 2_147_483_647


def is_repository(value: object) -> TypeGuard[str]:
    """True when ``value`` is an ``owner/name`` repository LaunchDarkly accepts."""
    return (
        isinstance(value, str)
        and len(value) <= _REPOSITORY_MAX_LENGTH
        and _REPOSITORY_PATTERN.fullmatch(value) is not None
    )


def is_commit_sha(value: object) -> TypeGuard[str]:
    """True when ``value`` is a lowercase hex commit SHA of 7 to 64 characters."""
    return isinstance(value, str) and _COMMIT_SHA_PATTERN.fullmatch(value) is not None


def is_pull_request_number(value: object) -> TypeGuard[int]:
    """True when ``value`` is an integer from 1 to 2147483647.

    ``bool`` is rejected even though it subclasses ``int``.
    """
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= _PULL_REQUEST_NUMBER_MAX
    )


def read_event_file_utf8(path: str) -> str:
    """Read a file as UTF-8. The default :data:`ReadEventFile`."""
    return Path(path).read_text(encoding="utf-8")


def _pull_request_from_event(
    path: str | None, read_event_file: ReadEventFile
) -> int | None:
    if not path:
        return None
    try:
        event: Any = json.loads(read_event_file(path))
    except Exception:
        # A missing or unreadable event file only costs the PR number.
        return None
    pull_request = event.get("pull_request") if isinstance(event, dict) else None
    number = pull_request.get("number") if isinstance(pull_request, dict) else None
    return number if is_pull_request_number(number) else None


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value.strip() if value is not None else None


def detect_github_context(
    env: Mapping[str, str] | None = None,
    read_event_file: ReadEventFile = read_event_file_utf8,
) -> GitHubContext | None:
    """Detect the GitHub Actions job this process runs in.

    Returns ``None`` outside GitHub Actions (``GITHUB_ACTIONS`` is not
    ``"true"``), and otherwise the values it found. A value that LaunchDarkly
    would reject is dropped rather than sent, so detection never fails a run.

    The pull request number comes from ``GITHUB_REF``
    (``refs/pull/<n>/merge``) and otherwise from ``pull_request.number`` in the
    event payload at ``GITHUB_EVENT_PATH``, which covers
    ``pull_request_target``.
    """
    if env is None:
        env = os.environ
    if env.get("GITHUB_ACTIONS") != "true":
        return None
    context: GitHubContext = {}
    repository = _env_value(env, "GITHUB_REPOSITORY")
    if is_repository(repository):
        context["repository"] = repository
    commit_sha = _env_value(env, "GITHUB_SHA")
    if is_commit_sha(commit_sha):
        context["commit_sha"] = commit_sha
    ref_match = _PULL_REQUEST_REF.fullmatch(_env_value(env, "GITHUB_REF") or "")
    ref_number = int(ref_match.group(1)) if ref_match else None
    pull_request_number = (
        ref_number
        if is_pull_request_number(ref_number)
        else _pull_request_from_event(
            _env_value(env, "GITHUB_EVENT_PATH"), read_event_file
        )
    )
    if pull_request_number is not None:
        context["pull_request_number"] = pull_request_number
    return context


def resolve_github_context(
    option: GitHubContext | Literal[False] | None,
    detected: GitHubContext | None,
) -> GitHubContext | None:
    """Merge detected provenance with the caller's ``github`` run option.

    A field the caller sets wins over the detected one; ``False`` turns GitHub
    provenance off. Returns ``None`` when no field resolved, so the run is an
    ordinary API run.
    """
    if option is False:
        return None
    caller: GitHubContext = option or {}
    found: GitHubContext = detected or {}
    merged: GitHubContext = {}
    repository = caller.get("repository", found.get("repository"))
    if repository is not None:
        merged["repository"] = repository
    commit_sha = caller.get("commit_sha", found.get("commit_sha"))
    if commit_sha is not None:
        merged["commit_sha"] = commit_sha
    pull_request_number = caller.get(
        "pull_request_number", found.get("pull_request_number")
    )
    if pull_request_number is not None:
        merged["pull_request_number"] = pull_request_number
    return merged or None
