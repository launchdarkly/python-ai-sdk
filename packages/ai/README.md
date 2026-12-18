# `launchdarkly-ai-python`

Convenience barrel package for the LaunchDarkly AI Python SDK. Re-exports the complete public API of [`launchdarkly-ai-server`](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md) — install this instead of `launchdarkly-ai-server` for the simplest setup.

## Installation

```bash
pip install "launchdarkly-ai-python[ld]" launchdarkly-ai-openai-messages
```

To enable trace export to the LaunchDarkly Observability dashboard, install the `otel` extras group:

```bash
pip install "launchdarkly-ai-python[otel]"
```

`init_client()` detects the OTel packages at runtime and configures tracing automatically. If the extras are not installed, a single warning is logged and all AI calls continue normally with no-op spans.

## Usage

Import everything from `launchdarkly_ai_python` instead of `launchdarkly_ai_server`:

```python
import asyncio
from launchdarkly_ai_python import config, graph, resolve_graph
from launchdarkly_ai_python import init_client, shutdown, global_registry
from launchdarkly_ai_openai_messages import create_openai_messages_handler

async def main():
    result = await config(
        key="my-ai-config-flag",
        handler=create_openai_messages_handler(),
    ).invoke("What is feature flagging?", {"kind": "user", "key": "user-123"})

    print(result.response)
    await shutdown()

asyncio.run(main())
```

## `inspect_config(key, context)`

Reads an AI Config flag variation **without invoking any AI provider**. Re-exported from `launchdarkly-ai-server` — see the [full reference there](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md#inspect_configkey-context).

```python
from launchdarkly_ai_python import inspect_config

result = await inspect_config("my-ai-config-flag", {"kind": "user", "key": "user-123"})
if result["enabled"]:
    print(result["config"]["model"]["name"])
```

Never raises. Returns `{"enabled": bool, "config": dict | None, "meta": dict | None}`.

## Agent Skills

Agent Skills (`get_skill`, `write_skills`, `watch_skills` and the rest) are re-exported from this
package's root. They come from `launchdarkly-ai-server`, which this package requires at 1.4.0 or
later, so upgrading this package brings a new enough server along:

```bash
pip install --upgrade launchdarkly-ai-python
```

## Experimental features

Experimental features are not re-exported from this package. They live in
`launchdarkly-ai-server`, the package this one depends on, and need a `launchdarkly-ai-server`
release that includes them. Import them from `launchdarkly_ai_server.experimental`; if that
import fails, upgrade `launchdarkly-ai-server` itself: this package only requires 1.4.0 or
later, and an experimental feature can need a newer release.

Shadow requests is core, so this package re-exports `run_shadow`, `ShadowTask` and
`ShadowResult`, and `config()` runs shadows itself. These re-exports need
`launchdarkly-ai-server` 1.3.0 or later, the first release with shadow requests in core, and this
package's 1.4.0 floor covers that. The deprecated
`launchdarkly_ai_server.experimental.shadow_requests` module stays until the next major release.

Evaluations from Code is core, so this package re-exports it. Like Agent Skills, it needs
`launchdarkly-ai-server` 1.0.0 or later.

Code-defined prompts (`resolve_prompt`, `ResolvedPrompt` and `ResolvedSource`) are re-exported
too. They need `launchdarkly-ai-server` 1.4.0 or later, the first release that has them; this
package requires that floor. See the
[evaluations guide](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md#run-an-evaluation-from-code).

---

All exports, types, and behaviors are identical to `launchdarkly-ai-server`. See the [core client README](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md) for the full API reference.
