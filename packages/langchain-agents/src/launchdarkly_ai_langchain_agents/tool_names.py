from __future__ import annotations

import re
from collections.abc import Collection

from launchdarkly_ai_server import AiConfigRep

_NOVA_MODEL = re.compile(r"(?:^|[./:])amazon\.nova(?:[-.]|$)")
_NOVA_TOOL_NAME = re.compile(r"[a-zA-Z0-9_]{1,64}")


def nova_tool_aliases(
    config: AiConfigRep,
    reserved_names: Collection[str] = (),
    *,
    names: Collection[str] | None = None,
) -> dict[str, str]:
    provider = (config.get("provider") or {}).get("name") or ""
    model = (config.get("model") or {}).get("name") or ""
    if provider.lower() != "bedrock" or not _NOVA_MODEL.search(model):
        return {}

    keys = set(names if names is not None else config.get("tools") or {})
    used = set(reserved_names)
    unchanged = {
        key for key in keys if _NOVA_TOOL_NAME.fullmatch(key) and key not in used
    }
    used.update(unchanged)
    aliases: dict[str, str] = {}
    for key in sorted(keys - unchanged):
        base = re.sub(r"[^a-zA-Z0-9_]", "_", key) or "tool"
        alias = base[:64]
        index = 2
        while alias in used:
            suffix = f"_{index}"
            alias = base[: 64 - len(suffix)] + suffix
            index += 1
        aliases[key] = alias
        used.add(alias)
    return aliases
