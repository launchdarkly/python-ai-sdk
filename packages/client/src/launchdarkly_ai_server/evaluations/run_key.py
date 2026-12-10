"""Stable offline-evaluation keys for a model-selector sweep.

Keys follow ``model-selector-<sweepId>-<provider>-<model>``, match the
ai-evaluator key charset, and stay within 128 characters so create accepts them.
"""

from __future__ import annotations

import hashlib
import re

_RUN_KEY_PREFIX = "model-selector-"
_RUN_KEY_MAX_LENGTH = 128
# Replace anything outside the offline-evaluation key charset after lowercasing
# and mapping ``:`` / ``/`` to ``-``.
_SLUG_DISALLOWED = re.compile(r"[^a-z0-9._-]+")
_SLUG_DASH_RUNS = re.compile(r"-{2,}")


def _slugify(value: str) -> str:
    """Lowercase and fold a segment into ``[a-z0-9._-]``."""
    text = value.strip().lower().replace(":", "-").replace("/", "-")
    text = _SLUG_DISALLOWED.sub("-", text)
    text = _SLUG_DASH_RUNS.sub("-", text).strip(".-_")
    if not text:
        raise ValueError("run key segment must not be empty after slugify")
    return text


def make_run_key(sweep_id: str, provider: str, model: str) -> str:
    """Build an offline-evaluation key for one model in a selector sweep.

    Format: ``model-selector-<sweepId>-<provider>-<model>``. Each segment is
    lowercased and slugified to ``[a-z0-9._-]`` (``:`` and ``/`` become ``-``).
    The result is at most 128 characters and starts with an alphanumeric. When
    the key would exceed 128 characters, the body
    (``<sweepId>-<provider>-<model>`` after slugify) is truncated and an
    8-character sha256 of the untruncated body is appended.
    """
    body = f"{_slugify(sweep_id)}-{_slugify(provider)}-{_slugify(model)}"
    key = f"{_RUN_KEY_PREFIX}{body}"
    if len(key) <= _RUN_KEY_MAX_LENGTH:
        return key
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
    room = _RUN_KEY_MAX_LENGTH - len(_RUN_KEY_PREFIX) - len(digest)
    return f"{_RUN_KEY_PREFIX}{body[:room]}{digest}"
