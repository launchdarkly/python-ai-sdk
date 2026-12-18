# `launchdarkly-ai-server` — Core Client

The core package for the LaunchDarkly AI Python SDK. It owns the LaunchDarkly client lifecycle, telemetry pipeline, all shared types, and the primary entry points that handler packages depend on.

All handler packages (`launchdarkly-ai-*`) depend on this package.

> **Tip:** for the simplest install, use [`launchdarkly-ai-python`](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/ai/README.md) instead. It re-exports this package's full API and is the recommended default for most applications.

## Installation

### Without telemetry

```bash
pip install "launchdarkly-ai-server[ld]"
```

`launchdarkly-server-sdk` is an optional dependency, installed by the `[ld]` extra — include it for standard usage, or pass a pre-initialized client to `init_client(client=...)` if you bring your own.

The SDK works fully without the OpenTelemetry packages — feature flags evaluate, handlers run, and LaunchDarkly AI events are tracked. Spans are created as no-ops. If you call `init_client()` without the OTel packages installed, the SDK logs a single warning and continues normally.

### With telemetry (recommended for production)

To export traces to the LaunchDarkly Observability dashboard (or any OTLP-compatible backend), install the `otel` extras group:

```bash
pip install "launchdarkly-ai-server[ld,otel]"
```

No code changes are required — `init_client()` detects the packages at runtime and sets up the tracer provider automatically.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `LD_SDK_KEY` | Yes | LaunchDarkly server-side SDK key |
| `LD_BASE_URI` | No | Override the LaunchDarkly polling base URI (e.g. for staging). `LaunchDarklySkillStore` reads it too when given no URI option |
| `LD_STREAM_URI` | No | Override the streaming URI. `LaunchDarklySkillStore` reads it too when given no URI option |
| `LD_EVENTS_URI` | No | Override the events URI |
| `LD_SERVICE_NAME` | No | OTel `service.name` resource attribute (default: `python-sdk`) |
| `LD_ENVIRONMENT` | No | `deployment.environment` resource attribute attached to telemetry |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | No | OTLP endpoint override (default: LaunchDarkly Observability backend) |
| `LD_API_TOKEN` | For evaluations | API key used by the evaluations management API |
| `LD_SDK_KEY` | For evaluations | SDK key whose event transport carries generation results to LaunchDarkly |
| `LD_API_BASE_URI` | No | Evaluations management API host override; intentionally separate from `LD_BASE_URI` |
| `LD_UI_BASE_URI` | No | LaunchDarkly application host for evaluation-run links (default: `https://app.launchdarkly.com`). Set it for a non-production project, or its runs still link to the production app |

`init_client()` also sets the `launchdarkly.project_id` resource attribute to the resolved SDK key, not the project's ID.

### Run an evaluation from code

> **Requires `launchdarkly-ai-server` 1.2.0 or later** for keyed offline-evaluation
> reconcile (`GET` / `POST` / `PATCH` on `…/offline-evaluations`). Earlier
> releases create a new evaluation on every `run()` via legacy `…/evaluations`.
> If you install `launchdarkly-ai-python`, upgrade `launchdarkly-ai-server` too,
> because upgrading `launchdarkly-ai-python` alone can leave an older one in place:
> `pip install --upgrade "launchdarkly-ai-server>=1.2.0"`.
>
> From 1.2.0, the reconcile `PATCH` is retried on a 429, a 5xx response, a timeout
> or a connection error, with the same backoff as a `GET`.

The evaluations harness reads an LD-hosted dataset, reconciles a keyed offline evaluation (stable `key`), creates an API-source run, and invokes your handler once per row. Rows can then be scored by LaunchDarkly judges and local scorer functions; see [Score rows with judges and scorers](#score-rows-with-judges-and-scorers). Each success or error queues a `$ld:ai:offline-evals:generation` custom event containing the evaluation, run, dataset, and row identifiers plus output or error (`errorMessage` is included for `ERROR` rows), nested `usage.inputTokens`/`usage.outputTokens` (plus `usage.cacheReadInputTokens`/`usage.cacheCreationInputTokens` when the handler reports cache tokens; `inputTokens` still includes them), timing, and stable hashes. Dataset-owned input, expected output, metadata, and variables are not duplicated in the event. Each queued event is logged at `INFO` on the `launchdarkly_ai_server.evaluations.runner` logger with its RFC3339 UTC `emittedAt` timestamp and stable `eventId`, making it possible to compare SDK emission time with ClickHouse arrival time once that logger is enabled. The same `emittedAt` value is included in the event payload. Events are flushed before the summary is fetched and the call returns; handlers are never rerun to retry event delivery. Pass/fail is derived from LaunchDarkly's run summary.

Each row is also exported as one trace on the tracer provider `init_client` registered: a `launchdarkly.dataset_row` root with the generation, its tool calls, and each criterion's `evaluate` span beneath it, all sharing the row's `gen_ai.conversation.id`. A provider handler traces its own call; for a plain function the runner writes the `chat` and `execute_tool` spans. Prompts, output, tool payloads, and judge explanations follow the same [`capture_content`](#process-wide-defaults) gate as every other span. The built-in default sends them. Setting capture to false removes them, including on these evaluation spans. The `$ld:ai:offline-evals:*` events still carry no transcript.

Management API requests go to the `api_base_uri` option, then `LD_API_BASE_URI`, then `https://app.launchdarkly.com`; `LD_BASE_URI` is never used, because it may point at a relay proxy. Result links use `ui_base_uri`, then `LD_UI_BASE_URI`, then `https://app.launchdarkly.com`; this is independent of `LD_API_BASE_URI`. At either level a blank value counts as unset, and a trailing `/` is stripped. After flushing generation events, the harness polls the run summary endpoint until passed + failed + error rows fully account for a nonzero total with no pending rows, polling every `poll_interval_seconds` (default 2s) up to `poll_timeout_seconds` (default 180s); pass either to `run()` to widen both for large datasets. The summary endpoint does not return run state, so `RunSummary` exposes row counts, plus each criterion's counts and pass-rate outcome in `criteria` where LaunchDarkly reports them. When the summary reports a criterion with a pass rate threshold (every criterion has one by default, see below), the harness then waits up to 30s for LaunchDarkly's verdict on the run and returns it as `result.verdict` (`"pass"` or `"fail"`). `result.passed` follows the verdict. The run fails when any criterion's pass rate, with errored rows counted against it, is below its threshold. Criteria without a pass rate threshold are left out of the verdict. If no verdict arrives, or LaunchDarkly returns a verdict this release does not recognise, `verdict` is `None`, a warning is logged, and `passed` falls back to the row counts: the run passes only when the completed summary has no failed, error, or pending rows. A pass rate threshold of `1.0` gets the all-rows gate the same way that no threshold does. An unrecognised verdict ends the wait at once, because LaunchDarkly records a run's verdict only once. The same row rule applies when LaunchDarkly reports no pass rate threshold for the run. `failed_rows` counts rows whose criteria were scored and did not meet their threshold, so a gate that ignored it would exit 0 on a run where every row failed its judge. Pass a **stable** evaluation `key` matching `^[a-z0-9][a-z0-9._-]*$` (at most 128 characters; validated before any network I/O — timestamp keys with `:` from older examples no longer work): `run()` GETs `…/offline-evaluations/{key}`, creates with POST (`key` + `name`) when missing, or always PATCHes a full config snapshot when the evaluation already exists (the server decides whether anything changed; PATCH omits `name` so a UI rename survives CI) — there is no PUT. Each call still creates a new run under the evaluation id.

```python
import asyncio
import sys

from launchdarkly_ai_openai_messages import create_openai_messages_handler
from launchdarkly_ai_server import init_evaluations


async def main() -> int:
    evals = init_evaluations(project_key="my-project")  # LD_API_TOKEN required; LD_SDK_KEY unless a client is already initialized
    result = await evals.run(
        key="support-qa",
        dataset="support-golden",
        handler=create_openai_messages_handler(),
        generation={
            "provider": "OpenAI",
            "model": "gpt-4o",
            "mode": "completion",
            "messages": [{"role": "system", "content": "You are a support agent."}],
        },
    )
    print(result.url, result.summary)
    return 0 if result.passed else 1


sys.exit(asyncio.run(main()))
```

`project_key` is supplied during initialization, either as an argument to `init_evaluations()` or through `LD_PROJECT_KEY`. `generation` requires `provider`, `model`, and `mode`. `generation` is a `TypedDict`, so you pass a plain `dict` and import no type.

**Choose the mode.** Use `"completion"` when the prompt is a list of `messages` and the handler sends one request to a chat or messages API, for example `create_openai_messages_handler()`. Use `"agent"` when the prompt is one `instructions` string and an agent framework runs the model, for example OpenAI Agents, Claude Agents, or LangChain agents. If you are not sure, use the mode of the AI Config in LaunchDarkly. The mode has no default.

**The prompt must match the handler.** A messages handler needs `messages`, and an agent handler needs `instructions`. The harness does not convert one into the other: a mismatch raises before any network I/O, and the error names the field the handler needs.

**Pass one handler as `handler` or a list as `handlers`, not both.** Each handler must declare `provides_for`; the provider packages' `create_*_handler()` factories and `create_handler()` set it. The generation config and every judge select a handler from the list by provider and mode, with the same rule as `config()`: a handler that names the provider wins over a `"*"` handler, and the mode must match exactly. To evaluate your own application code, wrap it with `create_handler((provider, mode), fn)`.

**Start from an AI Config.** Pass `ai_config=AIConfig(key=..., variation=...)` instead of a full `generation`. The harness reads the AI Config's mode first, then the variation, then the model config it links, and runs each check as soon as the read that supplies its input returns. The mode selects the prompt field: `instructions` in agent mode, `messages` in completion and judge mode. `generation` can then override single fields, except `mode`. The harness never retries a handler invocation because doing so could repeat tool side effects. Its retries apply only to LaunchDarkly management API requests.

Generation and criterion events are the only path by which row results reach LaunchDarkly, so `init_evaluations()` raises rather than creating a run that can never complete unless it can resolve an event transport: either an SDK key (`sdk_key` or `LD_SDK_KEY`) or a client already initialized through `init_client(client=...)`. Bringing your own client lets a process emit evaluation events without an SDK key in scope. Every generated row is emitted and flushed unconditionally; no feature flag gates event publishing. The harness then polls the summary endpoint until row accounting shows processing is complete.

### Supply the dataset inline

Pass a list of rows as `dataset`, instead of a dataset key, for datasets that live in code or are built at run time rather than stored in LaunchDarkly. Each row is a mapping in the upload wire shape — any of `input`, `expectedOutput`, `variables` and `metadata`, plus an optional `rowIdx` — and its index is its position in the list.

```python
result = await evals.run(
    project_key="my-project",
    key="support-qa",
    dataset=[
        {"input": "How do I reset my password?", "expectedOutput": "Use the reset link."},
        {"input": "Where is order {{order_id}}?", "variables": {"order_id": "A-17"}},
    ],
    handler=create_openai_messages_handler(),
    generation={"provider": "OpenAI", "model": "gpt-4o", "mode": "completion"},
)
```

The rows are uploaded to the run, in batches of up to 500, before any generation starts. They are uploaded unrendered, and `{{...}}` placeholders render exactly as they do for a stored dataset. Every row needs a non-empty `input`, and `variables` and `metadata` must be JSON-encodable with no NaN or Infinity; a malformed row fails the run before any records are created. If an upload batch is rejected, the harness cancels the run — the API offers no way to mark it failed — and raises the upload error. Events from an inline run carry no dataset id.

### Score rows with judges and scorers

Pass `criteria` to `run()` to score every generated row. A `Judge` references an AI Judge config that already exists in LaunchDarkly — the SDK creates no judges and ships none of its own — and a `Scorer` wraps a local function, so a run can mix model-graded and deterministic checks. Each criterion runs once per generated row, bounded by the same `concurrency` as generation, and emits one `$ld:ai:offline-evals:criterion` event per `(row, criterion)` carrying the criterion identity, the judge's variation key and version, the validated score, its reason, usage, and timings.

```python
from launchdarkly_ai_claude_messages import create_claude_messages_handler
from launchdarkly_ai_openai_messages import create_openai_messages_handler
from launchdarkly_ai_server import (
    DatasetRow, Judge, Scorer, init_evaluations,
)


def mentions_policy(row: DatasetRow, output: str | None) -> float:
    return 1.0 if "refund policy" in (output or "").lower() else 0.0


result = await init_evaluations(project_key="my-project").run(
    key="support-qa",
    dataset="support-golden",
    # The generation config uses OpenAI and the judge uses Anthropic, so the
    # list holds a handler for each.
    handlers=[create_openai_messages_handler(), create_claude_messages_handler()],
    generation={"provider": "OpenAI", "model": "gpt-4o", "mode": "completion"},
    criteria=[
        Judge(key="accuracy-judge", threshold=0.8),
        Scorer(name="mentions-policy", fn=mentions_policy),
    ],
)
```

`Scorer.fn` receives the `DatasetRow` the output was generated from plus the generated output, may be sync or async, and must return a **finite number from 0 to 1** — that is the whole contract, and nothing is coerced on your behalf. A scorer answering a yes/no question returns `1.0` or `0.0` itself; a `bool`, a `NaN`, or an out-of-range number is an `invalid_score` result. Returning one score type keeps a threshold comparison meaning the same thing for binary and graded scorers, and keeps a scorer that accidentally returns a non-score from passing silently — every non-empty value is truthy, so `return "high"` would otherwise score 1.0. `Judge.threshold` defaults to 0.5 and `Scorer.threshold` to 1.0 — a perfect score, which is what a yes/no scorer wants — and both take a `pass_rate_threshold`, the share of rows that must pass, which defaults to 0.95. A run where only 95% of rows pass can still pass under that default. To require every row to pass, as releases before the default did, set `pass_rate_threshold=1.0` on every criterion. Errored rows count against the pass rate, so the run then fails unless every row passes every criterion. Judge keys and scorer names share one `criterionType` namespace and must be unique within a run, case-insensitively, because that name is part of each result's deterministic event identity. `Judge.ground_truth_context` overrides what the judge is graded against when the dataset row's expected output is not it.

**The SDK reports scores and never rules on them.** LaunchDarkly derives each row's verdict at ingest by comparing the score against the criterion's stored threshold and success direction, so pass/fail policy is one server-side implementation that applies to every SDK version and to runs already recorded. A judge's direction lives on its AI Config and is injected server-side, keeping the one input a verdict turns on server-attested; a `Scorer` has no LaunchDarkly-side config to read, so it declares its own `success_direction` (default `"higher_is_better"` — set `"lower_is_better"` for a scorer that counts something unwanted, like a regex hit count).

#### Judge the tool trajectory

A judge is shown the tool calls the row made on the way to its output, so a rubric can grade *how* the agent answered and not only *what* it answered — whether it called the right tool, in the right order, with the right arguments, and how it handled a tool that failed.

The harness records this itself: it wraps your tool implementations once per row before handing them to the handler, so every handler package is covered without changes and your tools still return and raise exactly what they did before.

**This is not specific to offline evaluations.** Online judges — both the inline ones sampled by `config().invoke()` and the deferred ones you run from a `JudgeTask` on a background thread — are shown the same trajectory, built by the same function. See [Judges see one conversation](#judges-see-one-conversation).

The trajectory is rendered into **`{{message_history}}`** — the row input, then the trajectory, then the generated output, then the formatting instructions, in that order. There is no separate trajectory variable: `message_history` is already the transcript variable every judge reads, and judges built from the AI Library's default templates reference it, so a trajectory rubric can be written against an existing judge template with no new placeholder.

```
Tools available: lookup_order, issue_refund
Tool calls made while producing the response, in order:
1. lookup_order
   arguments: {"id":"A1"}
   result: order A1 shipped 2026-08-02
2. issue_refund
   arguments: {"id":"A1","amount":19.99}
   error: refund window closed
```

A row with tools that called none of them says so explicitly, which is the finding a tool-selection rubric most needs. A run with no tools adds no block at all, so judges written before trajectories existed read exactly the history they read before.

#### Judges see one conversation

All three judge paths build `{{message_history}}` through a single function, `judge_scoring.build_message_history`:

| Path | Entry point |
| --- | --- |
| Online, inline | `config().invoke()` → `run_judges` |
| Online, deferred | `config(skip_judges=True).invoke()` → `run_judge(task, handlers)` on your own thread |
| Offline | `init_evaluations().run(criteria=[Judge(...)])` |

Each one is the input, then the tool trajectory, then the output, then the `{score, reasoning}` format block, with empty parts skipped. A judge therefore grades the same conversation wherever it runs, which is what makes a rubric portable between a production sample and a dataset replay.

They did not always agree, and that is why this is a single function now: each path used to join its own history. The offline one carried the row input, the inline one carried the user input, and the deferred one carried **neither** — so a deferred judge graded a response with no request beside it. `JudgeTask` gained `user_input` and `trajectory` to close that.

For the deferred path those two fields travel on the task, which stays picklable — the trajectory crosses as the rendered string, not the structured record.

A **graph-level** judge (`graph_judge`) gets no trajectory: it grades a final answer produced across several nodes, and splicing their trajectories together would describe a conversation that never happened. Per-node judges inside a graph do get their own node's.

Two limits keep a trajectory from spending the judge's context window: at most 50 recorded calls per row and 2000 characters per rendered argument bag or result, with anything beyond either reported as a count or marked truncated. Calls past the limit still execute — truncation drops the record, never the work. A `NativeTool` runs inside the provider, so no local wrapper sees it; such a tool is left out of the trajectory and out of the "Tools available" line, since naming a tool whose use cannot be shown would invite a judge to conclude the model ignored it.

A tool result is now judge-prompt input. It stays literal for the same reason the generated output does: the judge config is handed to the handler unrendered and the handler makes exactly one template pass, so a `{{...}}` sequence coming back from a tool is never expanded into the judge prompt.

**Judges are independent AI Configs, so handlers are routed per judge.** A judge may resolve to a different provider or mode than `generation`. Each judge selects its handler from `handler` or `handlers` by its provider and mode, with the same rule as generation. There is no mode fallback: a messages-mode judge never runs on an agent handler. A judge's prompt must also match its handler's mode. Judges get no tools: the harness passes an empty tool map and removes `tools` from the judge config. A wildcard's `providers` list, when set, accepts only those names: an exact provider match wins, then the shortest list that contains the name, then an unscoped `*`.

Judges are resolved through flag delivery, and handlers are matched to them, **before** any evaluation records are created — a missing judge, a judge that no handler covers, or a judge whose prompt does not match its handler fails the run up front rather than after the generation spend. One error lists every judge with a problem. After that point a criterion failure never aborts the run: an unparseable judge response, an out-of-range score, and a raising handler or scorer each become a per-criterion `ERROR` event carrying a top-level `errorMessage` that describes the failure. A row whose generation errored is not scored at all: no judge or scorer runs for it and no criterion event is sent, because its generation `ERROR` event already records the row as failed. Event *delivery* is different: the backend needs one result per `(row, criterion)` to finish row accounting, so if tracking a criterion event fails, every remaining result is still attempted and flushed and then `run()` raises — rather than polling to its timeout with the cause hidden.

The client uses **lazy initialization**: importing the package does not connect to LaunchDarkly. The singleton is created automatically on the first API call that needs it (`config().invoke()`, `graph().invoke()`, `resolve_graph()`, etc.), as long as `LD_SDK_KEY` is set in the environment.

Call `init_client()` explicitly when you want to:
- Pass SDK or telemetry options programmatically (overriding env vars)
- Initialize at startup before the first AI call (e.g. to avoid latency on the first request)
- Fail fast at boot if `LD_SDK_KEY` is missing, rejected, or LaunchDarkly is unreachable

A failed initialization is not cached, so the process recovers without a restart once LaunchDarkly is reachable again. The cost is that while it is not, every call that initializes lazily, `inspect_config()` included, waits up to 10 seconds for a new LaunchDarkly client before it fails. Concurrent calls share one attempt, so they build one client between them and all get its failure. To keep an outage from adding that wait to every request, call `init_client()` at startup and handle its error there.

```python
import asyncio
from launchdarkly_ai_server import init_client, shutdown

async def main():
    # Standard path — auto-discovers launchdarkly-server-sdk.
    client = await init_client({
        "sdkKey": "sdk-...",
        "serviceName": "my-service",
        "environment": "production",
    })

    # Or skip init_client() and let the first model/graph call initialize lazily.

    # Flush telemetry, flush LD events, and close the client.
    await shutdown()

asyncio.run(main())
```

| Export | Description |
|---|---|
| `configure(options=...)` | Set process-wide behavior defaults. Keyword-only. Separate from `init_client`. |
| `init_client(options?)` | Auto-discover and initialize `launchdarkly-server-sdk`. Optional — the first AI API call triggers lazy init when `LD_SDK_KEY` is set. Returns `Awaitable[LDClientInterface]`. Raises `RuntimeError` when the client has not initialized within 10 seconds or its SDK key was rejected; a later call retries. |
| `init_client(client=...)` | **BYOC overload** — accept a pre-initialized `LDClientInterface`. Skips SDK auto-discovery and does not check whether that client has initialized. |
| `get_client()` | Return the initialized `LDClientInterface`. Raises if `init_client` has not completed. |
| `shutdown()` | Flush all events and telemetry, then close the client. Await before process exit. Restores the built-in SDK defaults. |
| `inspect_config(key, context)` | Read an AI Config variation without invoking the model. Never raises. Returns `{"enabled", "config", "meta"}`. |

`init_client` reads these option keys. Each overrides the environment variable of the same
purpose (see [Environment Variables](#environment-variables)); any other key is logged as a
warning and ignored.

| Option | Environment variable | Description |
|---|---|---|
| `sdkKey` | `LD_SDK_KEY` | LaunchDarkly server-side SDK key |
| `baseUri` | `LD_BASE_URI` | Polling base URI. Not used with `client=...` |
| `streamUri` | `LD_STREAM_URI` | Streaming URI. Not used with `client=...` |
| `eventsUri` | `LD_EVENTS_URI` | Events URI. Not used with `client=...` |
| `otlpEndpoint` | `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP endpoint spans are exported to |
| `serviceName` | `LD_SERVICE_NAME` | OTel `service.name` resource attribute |
| `environment` | `LD_ENVIRONMENT` | `deployment.environment` resource attribute |

### Process-wide defaults

`configure` sets behavior for the process. It does not initialize the LaunchDarkly client; call `init_client` for that. Handlers built without an explicit `capture_content` read this value when they run, so one startup call covers every handler. The built-in default is on: prompts, model output, tool payloads, and judge explanations are sent unless you turn capture off. An explicit `True` or `False` on a handler factory or convenience wrapper overrides it, and an explicit `False` removes that text everywhere, including on offline evaluation spans. Call `configure` from process startup, not from request data. It can be replaced until the first AI invocation; after that only the same options are accepted. `shutdown()` restores the built-in default, which is on.

```python
from launchdarkly_ai_server import SDKOptions, configure, init_client, shutdown

async def main():
    # Capture is on unless you turn it off.
    configure(options=SDKOptions(capture_content=False))
    await init_client({"sdkKey": "sdk-...", "serviceName": "my-service"})
    # create_*_handler() with no capture_content argument follows the default above.
    await shutdown()
```

`SDKOptions` is the extension point for further process-wide defaults.

### Give the evaluation tools

Pass `tools` to `run()` as a list of `EvalTool`. Construct one to define a tool in code. Await `evals.tools.get()` to use a tool that already exists in your project's AI library, which reads the tool and pins its version at that point. One list can hold both kinds.

```python
from launchdarkly_ai_server import EvalTool, init_evaluations


def lookup_order(order_id: str) -> str:
    return f"order {order_id} shipped"


evals = init_evaluations(project_key="my-project")

# Read from the AI library now. Pins the version. Raises now if the tool is absent.
search_docs_tool = await evals.tools.get("search_docs", implementation=search_docs)

# Defined here. Needs no tool in LaunchDarkly.
lookup_order_tool = EvalTool(
    key="lookup_order",
    implementation=lookup_order,
    schema={
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
    description="Look up an order by id",
)

result = await evals.run(
    key="support-qa",
    dataset="support-golden",
    handler=create_openai_messages_handler(),
    generation={"provider": "OpenAI", "model": "gpt-4o", "mode": "completion"},
    tools=[search_docs_tool, lookup_order_tool],
)
```

`run()` reads no tool from the API. `tools.get()` is a coroutine, so await it. It reads in a worker thread and does not block the event loop. A constructed `EvalTool` is always inline, because `source` and `version` are not constructor arguments. Only `tools.get()` produces a library tool. Handlers receive the same `{key: callable}` map whichever kind a tool is, so handler code needs no change.

**The list is checked before any network I/O.** A blank key, an uppercase key, a `schema` that is not a JSON object, a schema that is not JSON-serializable (including a `NaN` or `Infinity` value), and a non-callable implementation each fail with zero requests issued. A repeated key fails too, and keys are compared without case. A `NativeTool` is valid only for a library tool, because the provider supplies its schema.

### `config(**args)`

The primary entry point for AI config invocations. Accepts either a single handler or a list of handlers and routes to the correct one at invoke-time based on the flag variation's provider and mode.

```python
import asyncio
from launchdarkly_ai_server import config, shutdown
from launchdarkly_ai_openai_messages import create_openai_messages_handler
from launchdarkly_ai_openai_agents import create_openai_agents_handler
from launchdarkly_ai_claude_agents import create_claude_agents_handler

# Single handler — must match the flag variation's provider+mode, or raises.
caller = config(
    key="my-ai-config-flag",
    handler=create_openai_messages_handler(),
    tool_handlers={"my_tool": my_tool_fn},  # optional: tool implementations
)

async def main():
    result = await caller.invoke(
        "What is feature flagging?",
        {"kind": "user", "key": "user-123"},
        {"user_name": "Alice"},             # optional: template substitutions
    )
    print(result.response)  # str
    print(result.usage)     # {"input": ..., "output": ..., "total": ...}

    # Multiple handlers — routing selects the match by provider + mode.
    router = config(
        key="my-ai-config-flag",
        tool_handlers={"search": search_fn},
        handler=[
            create_openai_messages_handler(),  # provides_for: ["OpenAI", "messages"]
            create_openai_agents_handler(),    # provides_for: ["OpenAI", "agent"]
            create_claude_agents_handler(),    # provides_for: ["Anthropic", "agent"]
        ],
    )
    result2 = await router.invoke("Summarize this document", {"kind": "user", "key": "user-123"})
    print(result2.judge_results)  # judge evaluation results when skip_judges=False (default)
    print(result2.track_data)     # run ID, config key, model name, etc.

    # Multi-turn conversation — pass prior turns as history (4th arg after variables).
    history = [
        {"role": "user", "content": "What is feature flagging?"},
        {"role": "assistant", "content": "Feature flagging is a technique for safely releasing features..."},
    ]
    result3 = await caller.invoke("Can you give me an example?", {"kind": "user", "key": "user-123"}, None, history)
    await shutdown()

asyncio.run(main())
```

#### Failed and cancelled calls

A call that raises sends `$ld:ai:generation:error` and `$ld:ai:duration:total` once, then re-raises. A call your application cancels is a failure too: an `asyncio.CancelledError` during `invoke()` (a timeout or `task.cancel()`), or a `stream()` the caller stops iterating, closes, or cancels. It sends the same two events once, and the `CancelledError` still propagates. A stream counts as cancelled only until the caller has read the handler's whole output: after that the generation stays successful, so a cancel while the judges run, or a close before `agui.stream()` sends `RUN_FINISHED`, does not fail it. When the handler had already spent tokens before the call ended, for example a stream that reported usage and then errored, or an agent run whose first turn succeeded and whose second failed, `config()` also sends those `$ld:ai:tokens:*` events once. A call that failed before any usage was reported sends no token events.

On the trace, the run's root span ends ERROR with `error.type` set to the exception's class name, plus `http.response.status_code` when the error carries an HTTP status. A cancelled call carries `error.type` `cancelled` and `launchdarkly.run.cancelled: true`, and a stream the caller stopped reading also carries `launchdarkly.stream.abandoned: true`. The root carries the usage the run had spent.

#### Deferred judges

With `skip_judges=True`, `invoke()` returns `judge_tasks` instead of running them. Run each with `run_judge(task, handlers)` on your own thread or process, then track the result. A judge that scores several labels in one call (a TypeSafe judge, for example) returns `metrics`: track each entry under its own `eventKey`, and do not also track `evaluation_metric_key`.

```python
from ldclient import Context
from launchdarkly_ai_server import get_client, run_judge

result = await run_judge(task, handlers)
context = Context.from_dict(task.user_context)
if result and result.metrics:
    for metric in result.metrics:
        get_client().track(
            metric["eventKey"],
            context,
            {**result.track_data, "judgeConfigKey": metric["judgeConfigKey"]},
            metric["score"],
        )
elif result and task.evaluation_metric_key:
    get_client().track(task.evaluation_metric_key, context, result.track_data, result.score)
```

### Shadow requests

A shadow request runs a candidate variation on real traffic without serving it. `config().invoke()` and `config().stream()` run shadows on their own: there is nothing to change at the call site. When the context matches a targeting rule or the fallthrough that has shadows attached, and the context is in a shadow's sample, each sampled shadow runs the same input, history and variables on its own variation once the served variation succeeds. Sampling is sticky: a context is in or out of a shadow's sample on every call. The shadow variation's judges score its response, which is then discarded. Its events are the events that variation would send, under `$ld:ai-shadow:*` keys instead of `$ld:ai:*` keys, so no metric built on AI Config events counts shadow traffic unless it reads those keys on purpose. `$ld:ai:tokens:input` is sent as `$ld:ai-shadow:tokens:input`, for example. The events carry the shadow variation's standard fields, the served variation's `runId`, and `isShadow: true`, `primaryVariationKey`, `shadowRequestId`, `ownerKind` and `ownerId`, so you can compare the two runs on the same input. The served call's events are unchanged, and the `run_shadow()` usage event stays on `$ld:ai:sdk:usage`. A shadow never delays or changes the served response, and its failures are only tracked. A shadow that fails, times out, or is cancelled follows the same rules as a `config()` call: `$ld:ai-shadow:generation:error` and `$ld:ai-shadow:duration:total` once, plus the `$ld:ai-shadow:tokens:*` it had already spent.

Shadows run in the background by default, each with a 30 second limit (`shadow_timeout_seconds`). `shutdown()` cancels any that are still running. Pass `skip_shadows=True` to run them yourself instead: `invoke()` returns a picklable `ShadowTask` for each sampled shadow in `shadow_tasks`, the final `stream()` event carries them under `"shadow_tasks"`, and `run_shadow(task, handlers)` runs and tracks one later and never raises. A task's `timeout_seconds` that is not a finite number greater than 0 falls back to 30 seconds.

A background shadow runs on the caller's event loop, so `asyncio.run(config(...).invoke(...))` cancels it when the loop closes and it sends no events. Keep the loop running, or use `skip_shadows=True` and run the tasks from your own worker. `agui.stream()` has no place for the tasks, so with `skip_shadows=True` it neither runs the shadows nor returns them, the same way `skip_judges=True` there runs no judges and returns no judge tasks. A provider's convenience function, such as `openai_messages()`, runs shadows too, but it brings only its own provider's handler, so a shadow on another provider runs only if you pass a `registry` with a handler for it, and is skipped otherwise.

```python
from launchdarkly_ai_server import config, run_shadow

caller = config(key="my-ai-config", handler=[openai_handler, anthropic_handler])
result = await caller.invoke("Summarize this document", {"kind": "user", "key": "user-123"})

# Or hand each shadow to your own queue, and run it from a worker.
caller = config(key="my-ai-config", handler=handlers, skip_shadows=True)
result = await caller.invoke("Summarize this document", {"kind": "user", "key": "user-123"})
for task in result.shadow_tasks:
    queue.put_nowait(task)
shadow = await run_shadow(await queue.get(), handlers)
```

A shadow runs as a plain `invoke()`, even when the served call streamed, with no tools. Its own judges run on its response after it succeeds, with their usual sampling rates, and each score is tracked under the shadow variation with `isShadow: true`, on the judge's metric key in the shadow namespace: `$ld:ai:judge:relevance` is sent as `$ld:ai-shadow:judge:relevance`, a custom key such as `my-relevance` as `$ld:ai-shadow:my-relevance`, and a key already under `$ld:ai-shadow:` as is. Each judge's own model call is shadow traffic too: its generation, duration and token events use `$ld:ai-shadow:*` keys and carry the judge config's own fields plus the five shadow fields. Each judge that fails is logged and skipped, and the others still score. Judges use the client already set up and never start one, so they are skipped after `shutdown()`. `ShadowResult.judge_results` holds the scores, and is present only when at least one judge scored. `skip_judges` applies to the served variation only. Pass handlers for every provider your shadow variations use, since a shadow with no matching handler is skipped. Shadows are selected from the evaluation reason, so the client must have `variation_detail` (`ldclient.LDClient` does); a client without it serves the variation and runs no shadows.

`launchdarkly_ai_server.experimental.shadow_requests` is deprecated. Its `shadow_config()` and `run_shadow()` delegate to `config()` and `run_shadow()`, warn with a `DeprecationWarning`, and stay until the next major release. Replace `shadow_config(...)` with `config(...)`, `shadow_timeout_s=` with `shadow_timeout_seconds=`, and `on_task=` with `skip_shadows=True` and `shadow_tasks`. A task pickled by the experimental `ShadowTask` loads as the core `ShadowTask`, with its `timeout_s` read as `timeout_seconds`.

### Code-defined prompts: `resolve_prompt`

For a prompt you keep in code and send with your own provider SDK. The code's prompt, model, provider and parameters are the default, and LaunchDarkly decides per request. Run your call through `track`, which returns the provider's response unchanged.

```python
from launchdarkly_ai_server import resolve_prompt

resolved = await resolve_prompt(
    SYSTEM_PROMPT,                      # a string or a message list
    key="summarizer",
    context=user,
    linked_variation="code",            # the variation this code is linked to
    model="gpt-5-mini",
    provider="OpenAI",
    parameters={"temperature": 0.2},
    handlers=[openai_handler],          # for the variation's judges and shadows
)
response = await resolved.track(
    lambda: openai.chat.completions.create(
        model=resolved.model,
        messages=[{"role": "system", "content": resolved.prompt}, {"role": "user", "content": text}],
        **resolved.parameters,
    ),
    input=text,
)
```

- **`source`** is `linked` (your values, tracked under the linked variation, when a repository owns it), `variation` (another variation's, or a LaunchDarkly-owned linked variation's, prompt, model, provider and parameters, merged key by key over yours, and its template rendered with `variables` and `ldContext`; only model settings such as `temperature`, `max_tokens` or `reasoning_effort` come from the variation's parameters, never connection settings such as `base_url`, `api_key` or `extra_headers`) or `fallback` (your values, untracked: the config is off, missing, unreachable or invalid, logged once per condition).
- **`track(call, *, input=None, history=None)`** runs `call` (sync or async, no arguments) as one AI run: duration, success or error, and tokens, with an `invoke_agent` root and one `chat` span. Usage and output text are read from OpenAI Chat Completions and Responses, Anthropic Messages, Bedrock Converse and LangChain `AIMessage` responses. An error `call` raises is tracked and raised unchanged; a cancellation is tracked with `error.type` `cancelled`, and a `KeyboardInterrupt` or `SystemExit` is raised and sends nothing, as with `config()`. The run ends exactly when `call` returns or raises, so `run_timeout_seconds` is accepted for parity and never ends a call still in flight. On `fallback`, `call` runs and nothing is recorded. A sampled shadow runs the candidate variation on `input`, after `history` when you pass it (the earlier conversation turns, as `user` / `assistant` messages); it never replays the resolved prompt's own messages, which are a served variation's template.
- **Judges** run in the background after a successful `track`, through `handlers`. **Shadows** run after them, and need both `handlers` and `input`. `skip_judges=True` with `on_judge_task=` and `skip_shadows=True` with `on_shadow_task=` hand you the tasks instead. Deferred judges work with no `handlers`; deferred shadows need them, so `skip_shadows=True` or `on_shadow_task=` without `handlers` raises `ValueError` (a shadow task also needs `input`).
- **Ownership**: Ownership comes from the variation's `_ldMeta.managedInCode`, read on every evaluation: only an explicit `false` (for example after `ldcli sync prompts detach`) makes the linked variation LaunchDarkly-owned, and a missing or non-boolean value means code-owned. A LaunchDarkly-owned linked variation is logged at info once per version.
- **Drift**: when a code-owned linked variation is served and its prompt or model differs from yours, your values still run, the root span carries `launchdarkly.code.drift = true`, and the SDK logs at info once per variation version.
- Raises `ValueError` only for an empty `linked_variation`, a skip flag without its callback, `skip_shadows=True` or `on_shadow_task=` without `handlers`, or a bad timeout. Content capture follows `capture_content`, then `configure()`.

The framework packages have object forms with the same rules: `resolve_openai_agent`, `resolve_claude_agent_options` and `resolve_langchain_prompt`.

### `graph(key, **options)`

Runs a multi-agent workflow defined in a LaunchDarkly agent graph flag. The SDK uses a **model-driven router**: it starts at the root node, presents outgoing edges as handoff choices to the model, and follows whichever edge the model selects. The loop terminates when the model produces a final answer, a leaf is reached, a cycle is detected, or the step cap is hit.

Each node runs through the same tracked path as `config().invoke()`, so every node emits its own telemetry and judges. Graph-level `$ld:ai:graph:*` events wrap the full run. A node that fails, is cancelled, or whose stream the caller abandons reports that failure the way a `config()` call does, including the tokens it had spent, under the node's own run id. The run then sends `$ld:ai:graph:duration:total` and `$ld:ai:graph:invocation_failure` once, and the `launchdarkly.graph` span ends ERROR with `error.type` (`cancelled`, with `launchdarkly.run.cancelled`, when a cancellation ended it). The native graph runners follow the same rules for their nodes.

```python
import asyncio
from launchdarkly_ai_server import graph, shutdown
from launchdarkly_ai_claude_agents import create_claude_agents_handler

async def main():
    g = graph(
        "support-graph",
        handlers=[create_claude_agents_handler()],
        tool_handlers={"search": search_fn},
    )

    result = await g.invoke(
        "I was double charged",
        {"kind": "user", "key": "user-123"},
        {"account_tier": "pro"},  # optional variables
    )

    print(result.response)  # final output
    print(result.usage)     # UsageDict with .input, .output, .total
    await shutdown()

asyncio.run(main())
```

`resolve_graph(key, *, context, **options)` returns a `GraphDefinition` without executing it. The definition carries `enabled` so you can branch on a disabled graph before traversing. `graph(...).invoke()` raises if the graph is disabled.

### `Registry` / `global_registry` / `compose`

A `Registry` bundles handlers and tool implementations that can be shared across `config()`, `graph()`, and `resolve_graph()` calls. Pass it as `registry=...`; local `handler`/`tool_handlers` always take precedence.

```python
from launchdarkly_ai_server import Registry, global_registry, compose, config
from launchdarkly_ai_claude_agents import create_claude_agents_handler

# Build a reusable registry
my_registry = Registry(
    handlers=[create_claude_agents_handler()],
    tools={"my_tool": my_tool_fn},
)

# Or register incrementally
my_registry.register(tools={"another_tool": another_fn})

# Use global_registry as a process-wide default
global_registry.register(handlers=[create_claude_agents_handler()])

# Combine two registries — b wins over a on conflict, neither is mutated
combined = compose(my_registry, another_registry)

router = config(key="my-flag", registry=my_registry)
```

### `inspect_config(key, context)`

Reads an AI Config flag variation **without invoking any AI provider**. Use this for health checks, logging, feature-gate probes, or any situation where you need to know whether a config is enabled or what model it points to — without spending API quota.

```python
import asyncio
from launchdarkly_ai_server import inspect_config

async def main():
    result = await inspect_config("my-ai-config-flag", {"kind": "user", "key": "user-123"})

    if not result["enabled"]:
        print("Flag is off — skipping AI call")
    else:
        print(result["config"]["model"]["name"])  # e.g. "claude-opus-4-5"
        print(result["meta"]["variationKey"])

asyncio.run(main())
```

**Guarantees:**
- Never raises — returns `{"enabled": False, "config": None, "meta": None}` on any error (network failure, bad key, schema mismatch, etc.)
- Does not emit LD telemetry events
- Does not call any AI provider
- Lazily initializes the LD client (same as all other entry points)

| Return key | Type | Description |
|---|---|---|
| `enabled` | `bool` | Whether the flag variation is active |
| `config` | `dict \| None` | The parsed AI config, or `None` when disabled or invalid |
| `meta` | `dict \| None` | Variation metadata (key, version, mode), or `None` when unreachable |

---

### Agent Skills

> **Requires `launchdarkly-ai-server` 1.0.0 or later.** Earlier versions do not include Agent
> Skills in core. If you install `launchdarkly-ai-python`, upgrade `launchdarkly-ai-server` too,
> because upgrading `launchdarkly-ai-python` alone can leave an older one in place:
> `pip install --upgrade "launchdarkly-ai-server>=1.0.0"`.

Skills are versioned `SKILL.md` documents managed in LaunchDarkly and attached to AI Config
variations by reference. The SDK tells you which skills a config references, retrieves their
content, and writes them to `<root>/<key>/SKILL.md`, where agent runtimes such as the Claude
Agent SDK discover them.

```python
import asyncio
import hashlib
from pathlib import Path

from launchdarkly_ai_server import (
    InMemorySkillStore, get_skill, init_client, inspect_config, set_skill_store,
    skill_refs, write_skills,
)

SKILL_MD = "---\nname: PDF Extraction\n---\nExtract text from PDFs.\n"

async def main():
    # A store supplies skill content. InMemorySkillStore is the dict-backed
    # store for local development, testing, and bring-your-own-content use.
    store = InMemorySkillStore()
    store.put({
        "key": "pdf-extraction",
        "version": 2,
        "content": SKILL_MD,
        # sha256, lowercase hex, over the verbatim utf-8 bytes. Content whose
        # hash does not match is withheld.
        "contentHash": hashlib.sha256(SKILL_MD.encode("utf-8")).hexdigest(),
    })
    set_skill_store(store)
    await init_client()

    # 1. Which skills does this config reference? Pure projection — no I/O.
    info = await inspect_config("doc-agent", {"kind": "user", "key": "user-123"})
    if info["config"] is None:
        # The config could not be resolved. skill_refs raises ValueError on
        # None rather than return [], which write_skills would read as "prune
        # every skill it manages". Stop here and keep what is on disk.
        return
    refs = skill_refs(info["config"])          # [SkillReference(key='pdf-extraction', version=2)]

    # 2. Fetch content. Returns None rather than raising when a skill is unavailable.
    skill = await get_skill("pdf-extraction")
    if skill is not None:
        print(skill.content)

    # 3. Write them where the agent runtime will look. Only the leaf directory is
    #    created, so the parent must already exist.
    Path(".claude").mkdir(exist_ok=True)
    report = await write_skills(refs, ".claude/skills")
    for action in report.errors:
        print(f"skill {action.key or '<run>'}: {action.error}")

asyncio.run(main())
```

This reads the config once, which is right at boot. To keep a config's skills on disk as the
config changes, pass `config_skills(key, context)` to `watch_skills` instead; see
[Following an AI Config's changes](#following-an-ai-configs-changes).

**Know what `"*"` asks for.** Passing `"*"` instead of a reference list writes the **whole
project library**, which puts every skill's `description` into the agent's context, including
skills no AI Config references and skills belonging to other teams. `write_skills(skill_refs(...), root)`,
as above, writes only what the resolved variation asked for.

**`skill_refs` validates the `skills` field.** It raises `ValueError` when `skills` is present
but is not a list of `{key, version}` objects (key matching `^[a-z0-9][a-z0-9-]*$`, version an
integer ≥ 1), including `skills: null`. One bad entry rejects the whole field, so
`write_skills` never receives a partial list that would prune skills the config still
references. It also raises when the config itself is not a dict, including the `None` a failed
`inspect_config` returns, so an outage cannot reach `write_skills` as an empty list and prune
every managed skill. A config with no `skills` field returns `[]`. Config parsing does not check `skills`, so a malformed field never fails
`config().invoke()` or other core calls.

**Integrity is not optional.** Content is returned only when its sha256 (lowercase hex, over
the verbatim UTF-8 bytes) matches the delivered `contentHash`, its key and version revalidate,
and it is at most 10 MiB. Anything else is withheld and treated as missing. A retrieval that
withheld anything logs a count at WARN.

**Versions are selected, not filtered.** A store can hold several versions of one key: the
newest of every skill, plus every version a variation pins. `get_skill("k", version=1)` returns
version 1 even when a newer one is held. `all_skills()` and `write_skills("*")` take the newest
version per key, since `<root>/<key>/SKILL.md` is a single path.

**Skills can carry tools.** `Skill.tools` is a tuple of the tool definitions a skill pins, in
the order its author set, each a dict shaped like a value of a variation's `config["tools"]`,
and empty when it has none. When a variation attaches skills, `config()`, `graph()` and the
native graph adapters offer each skill's tools to the provider after the variation's own, in
the variation's skills order, and skip a tool already offered with the same definition.
Register an implementation for a skill tool in `tool_handlers` as you would for a variation
tool: a handler receives the implementations for the variation's tools and its skills' tools,
and no others. If a variation and one of its skills define the same tool, the variation's
definition is used and a warning is logged, even when the two definitions are identical:
LaunchDarkly rejects any tool key shared by a variation and its skills, so a shared key means
stale data. `inspect_config()` and `GraphNode.config` show only
the variation's own tools. A skill that cannot be read, or no configured skill store, adds no
tools and the run goes on. A tool entry that is not a `function` tool with a string `name` and
an object `parameters`, or that repeats a name, is dropped with a warning, and the rest of the
skill is still returned. Each of these warnings is logged once per process, except that a
skill missed before the store has its initial data warns again once it has.

`contentHash` covers only the markdown, not the tools: a skill's tools are protected by the
transport, not by a hash you can check on disk. `write_skills` writes no tools to disk or to
the manifest.

**The root's parent must exist.** `write_skills` creates the root but never its ancestors, so a
typo cannot scatter directories across your project. A missing parent, a root that is a file,
or a root that is a symlink raises `ValueError`. These are caller errors, distinct from the
per-skill `error` actions in the report.

**`write_skills` is a reconcile, not a copy.** It writes only `<root>/<key>/SKILL.md`, records
what it owns in a manifest at `<root>/.launchdarkly-skills.json`, and overwrites or deletes
**only** paths that manifest records.

- A file you placed yourself is reported as an error and left untouched.
- It never writes through a symlink.
- Writes are atomic (temp file, `fsync`, rename) at mode `0644`.
- An unreadable manifest suppresses every destructive action.
- Revocation is pruning: a skill removed from a variation is deleted on the next reconcile.

**One exception: byte-identical files are adopted.** A file at a managed path whose bytes
already equal the resolved content is recorded in the manifest and reported `skipped_current`
instead of refused. This lets a reconcile that crashed after writing a skill file, but before
rewriting the manifest, recover on the next run. A file that differs in any way is still
refused. An adopted file is prunable like any other managed file.

**Platform bound: the descriptor-pinned guarantee is POSIX-only.**

- **POSIX: the swap window is closed.** The managed root is opened once per reconcile
  (`O_RDONLY|O_DIRECTORY|O_NOFOLLOW`, checked with `fstat`) and held until the call returns.
  Every read and write under it (per-skill directories, the manifest, comparisons against an
  existing `SKILL.md`, temp-file cleanup, unlink and `rmdir`) runs relative to that
  descriptor, so a directory swapped for a symlink after its checks cannot redirect or alter a
  write or delete. Ancestors are covered only once the root is open, which is why the
  [checklist below](#privilege-separation-the-agent-must-not-be-able-to-rewrite-its-own-skills)
  denies the agent write access to every ancestor.
- **Windows: the window is narrowed, not closed.** There is no `*at()` syscall family, so
  `write_skills` falls back to a per-component `lstat` check immediately before each step — a
  check-then-use race that an attacker with **write permission on the managed root** can win.
  Reparse-point checks (`GetFileAttributesW` / `FILE_FLAG_OPEN_REPARSE_POINT`) are not
  implemented, and Windows is not a supported or tested platform for this feature.

Treat write permission on the managed root **or any directory above it** as the security
boundary on every platform, and on Windows as the *only* one.

**Some valid keys cannot be directory names.** Each key becomes one directory name, so
`write_skills` rejects, as a per-skill `error` action, a key over 255 bytes and the 22 Windows
reserved device names (`con`, `prn`, `aux`, `nul`, `com1`–`com9`, `lpt1`–`lpt9`). The check
runs on every OS, because a root written from a Linux container is often read from a Windows
host. The key stays valid everywhere else: an AI Config referencing `aux` still parses. If you
have a skill named for a device, rename it.

**Total path length is yours to bound.** The 255-byte limit is per path component, so
`<root>/<key>/SKILL.md` can still exceed Windows' 260-character `MAX_PATH`. Choose a short
managed root on Windows.

#### Detecting integrity failures

Every withheld skill emits one **ERROR** log record on the SDK's logger
(`launchdarkly_ai_server.skills_core`), suitable for SIEM ingestion and alerting. It is
emitted **regardless of telemetry configuration**, so it works even when nothing leaves your
process.

The message is the event name followed by compact JSON, so it is greppable and `jq`-able under
any handler. The same mapping is attached as `extra["ld_skills"]` for structured handlers:

```
ERROR ld.skills.integrity_failure {"action":"withheld","event":"ld.skills.integrity_failure","expected_hash":"0000…0000","language":"python","observed_hash":"5fc8…6ec0","reason":"content hash mismatch","reason_code":"hash_mismatch","skill_key":"pdf-extraction","version":2}
```

**Match on `ld.skills.integrity_failure`.** It is the name LaunchDarkly's AI SDKs share for this
record. A change to the event name, its fields, or its `reason_code` values gets a changelog
entry, so review the changelog before upgrading. JSON keys are sorted, so the line is byte-identical across LaunchDarkly's
AI SDKs for the same input.

| Field | Description |
|---|---|
| `event` | Always `ld.skills.integrity_failure`. |
| `action` | Always `withheld` — the content was not returned to your code. |
| `skill_key` | The skill key **requested**, or `<invalid-key>` when the key was itself malformed. |
| `served_key` | Only on `key_mismatch`: the key the store answered under, redacted like `skill_key`. |
| `served_version` | Only on `version_mismatch`: the version the store answered with, as an integer, or `<invalid-version>`. Never on the same record as `served_key`. |
| `version` | The delivered version, or on `version_mismatch` the version **requested**. Omitted when not a valid version, and on `key_mismatch`. |
| `expected_hash` | The delivered `contentHash`, or `<not-a-sha256-digest>` when it was not one. Omitted when none was delivered. |
| `observed_hash` | The sha256 the SDK computed. Omitted when the failure happened before hashing. |
| `reason_code` | A stable token naming the failure mode — see below. |
| `reason` | Human-readable detail, including byte counts where relevant. |
| `language` | Always `python`. |

Optional fields are **omitted, never `null`**, so an existence check is meaningful. The record
never contains the skill body, any attacker-controllable string that could carry it, or a
filesystem path.

| `reason_code` | Meaning |
|---|---|
| `not_an_object` | The delivered object was not a JSON object. |
| `invalid_key` | The key did not match `^[a-z0-9][a-z0-9-]*$` or exceeded 256 characters. |
| `invalid_version` | The version was not an integer ≥ 1. |
| `missing_content` | `content` was absent or not a string. |
| `missing_content_hash` | `contentHash` was absent or not a string. |
| `not_utf8` | The content string had no UTF-8 encoding, so there are no bytes that could have been hashed. |
| `over_size_cap` | The content exceeded the SDK's local size cap. |
| `hash_mismatch` | The computed sha256 did not match the delivered `contentHash`. |
| `key_mismatch` | The store answered under a different key than requested. Adds `served_key`; records **no** `AgentControl Skill Integrity Failure` signal. |
| `version_mismatch` | The store answered a version pin with a different version. Adds `served_version` (`version` is the one requested); records **no** `AgentControl Skill Integrity Failure` signal. |

**Page on `hash_mismatch`.** It means the delivered bytes are not the bytes LaunchDarkly
hashed, a possible sign of **active tampering**. Treat `expected_hash` / `observed_hash` as
the evidence pair. Most other codes indicate a malformed or truncated payload. If all your
content comes from LaunchDarkly, `over_size_cap` and `not_utf8` should never occur and are
worth alerting on too.

**`key_mismatch` and `version_mismatch` skip the product signal.** Both are detected after
verification passes, and the usual cause is a bug in a custom `SkillStore` adapter (a stale
cache entry, a colliding key, a wrong index lookup) rather than tampering, so neither inflates
LaunchDarkly's integrity counter. Both still write this record, so a rule on
`ld.skills.integrity_failure` catches them. If `LaunchDarklySkillStore` is your only store,
treat them like `hash_mismatch`; behind a custom adapter, suspect the adapter first.

`get_skill` returns `None` for a `version_mismatch` like any other failure, so this record is
the only place it is visible unless you use `get_skill_result`, which reports it as the
`wrong_version` outcome (below).

#### Failing closed on tampering

The log record is for operators; `get_skill_result` is for your application. It runs the same
retrieval, verification, and telemetry as `get_skill`, but reports which of five outcomes
happened instead of collapsing them all to `None`.

```python
from launchdarkly_ai_server import get_skill_result

outcome = await get_skill_result("pdf-extraction")

if outcome.reason == "integrity_failure":
    # Content was delivered and did not verify. Do not degrade quietly.
    raise SystemExit(f"refusing to start: {outcome.detail}")

if outcome.reason == "store_unavailable":
    # The store could not answer at all. Retry, alert, or carry on with what
    # you already have — but this is an outage, not a revocation.
    print(f"skill retrieval unavailable: {outcome.detail}")
elif outcome.reason in ("absent", "wrong_version"):
    # Nothing was tampered with — this skill is simply not available to you.
    print(f"continuing without a skill: {outcome.detail}")
elif outcome.skill is not None:
    print(outcome.skill.content)
```

| `reason` | Meaning |
|---|---|
| `ok` | A verified skill was returned; `.skill` is set and `.detail` is `None`. |
| `absent` | The store answered, and does not hold that key. |
| `integrity_failure` | Content was delivered and did not verify, or the store answered under a different key (`reason_code: key_mismatch`), so it was withheld. **The one to fail closed on.** |
| `store_unavailable` | The store itself could not answer — it raised. An outage, not a deletion. |
| `wrong_version` | The store answered with a version other than the one asked for, so the answer was withheld. Also logged, as `reason_code: version_mismatch`. |

`.detail` is human-readable and safe to log or show an operator: it names the key and the
failure mode, never skill content or a filesystem path. Branch on `.reason`, not `.detail`.
`.skill` is set only when `.reason == "ok"`. `SkillOutcome` is frozen.

**`get_skill` is unchanged.** It still returns `None` for all four failures and never raises
for one. Both accessors run the same code path; `get_skill_result` adds no second log record
or signal, so switching to it does not double-count anything.

`get_skills` and `all_skills` have no outcome-reporting form: they omit entries that could not
be resolved and log a count at WARN. Use `get_skill_result` per key when you need the reason.

#### Receiving skills from LaunchDarkly

`InMemorySkillStore` is for tests and bring-your-own-content. In production, skill content
arrives through `LaunchDarklySkillStore`, which uses LaunchDarkly's SDK-facing FDv2 delivery channel
(the `GET /sdk/poll` and `GET /sdk/stream` endpoints the base SDK's FDv2 data source uses),
authenticated with the environment's server-side SDK key.

```python
import os

from launchdarkly_ai_server import LaunchDarklySkillStore, set_skill_store, watch_skills

store = LaunchDarklySkillStore(os.environ["LD_SDK_KEY"]).start()
if not store.wait_for_skills(timeout=10):
    # No payload arrived. Reconciling now would find an empty store; see below.
    print(f"skill delivery has not answered yet: {store.failed or 'still waiting'}")
set_skill_store(store)

# Materialize now, and re-materialize whenever delivery changes.
report, watcher = await watch_skills("*", ".claude/skills")
try:
    ...
finally:
    watcher.close()
    store.close()
```

**A reconcile that runs before delivery answers does not prune.** A store still waiting for its
first payload looks the same as an environment with no skills, and `write_skills("*")` would
otherwise treat that as every skill revoked and delete the files from a previous run.
`LaunchDarklySkillStore` reports readiness through the optional `is_initialized()`; until it
is true, a reconcile reports the retrieval unavailable (`report.ok` is `False`, and the error
says why) and leaves the disk alone.

**A 422 means this connection will never be assigned a skill payload, and delivery stops.**
Every request declares the payload it wants (`kinds=agent-skill`), and LaunchDarkly answers
HTTP 422 when it will not serve one.

- **Causes:** a view-scoped SDK key, which cannot be assigned a skill payload (use a key that
  is not view-scoped), or Agent Skills delivery not being enabled for your account (contact
  LaunchDarkly support).
- **What the store does:** retrying cannot help, so it gives up. `failed` carries the reason,
  `last_error` is set, and `wait_for_skills` returns `False` immediately instead of at your
  timeout. The 422 does not count toward `connection_failures`, which tracks recoverable
  failures only.
- **Not the empty case:** an environment with zero skills is served an empty payload that
  commits normally.
- **Recovery:** once the cause is fixed, call `start()` on the same store. Only `close()` is
  final: a restart clears `failed`, resets the backoff and `connection_failures`, and held
  content stays readable throughout. Restarting the process also works.

**Nothing above the store changes.** The accessors, verification, and `write_skills` see raw
objects through the `SkillStore` interface and cannot tell which store produced them.

**Server-side only.** Skills are for server-side agent runtimes and skill content is
customer-confidential. A mobile key (`mob-…`) or a client-side environment ID raises from the
constructor.

**The SDK key goes only where you pointed it.** `base_uri` and `stream_uri` must be `https://`
(plain `http://` is allowed only to a loopback host, for a local test double). Redirects are
never followed, so a 3xx stops delivery instead of forwarding the key to the `Location` host.

**Polling and streaming have separate hosts.** By default `/sdk/poll` goes to
`https://sdk.launchdarkly.com` and `/sdk/stream` to `https://stream.launchdarkly.com`. Pass
`base_uri` alone to use one host for both, or `stream_uri` as well to set them independently.
With neither option, the store reads `LD_BASE_URI` and `LD_STREAM_URI` in their place, once, when
it is constructed, the same variables `init_client()` reads. So a process pointed at a staging or
private instance by its environment gets its skills from there too. `LD_BASE_URI` alone moves both
endpoints, as `base_uri` alone does. That differs from `init_client()`, where flag streaming stays
on its default host unless `LD_STREAM_URI` is set.

**`close()` is final.** A closed store still answers from the content it received, but
`start()` afterwards raises, so delivery is guaranteed stopped even if the join times out.
Construct a new store to resume.

**Reads are memory-bounded.** A poll body or streamed event larger than `MAX_RESPONSE_BYTES`
(64 MiB) is dropped without being applied, and delivery stops: the payload's size belongs to the
environment, so a retry would download it again and be refused the same way. `failed` carries
the reason, the store keeps serving what it last held, and `start()` resumes delivery once the
payload is back under the bound.

**Streaming is the default, and it is what makes revocation fast.** A `delete-object` reaches a
live stream in seconds; with `mode="poll"` it arrives within one `poll_interval`. With
`watch_skills("*", ...)`, a revoked skill's `SKILL.md` leaves the disk without a restart. During
an outage the store keeps serving its last content and retries for as long as it runs, and
`write_skills`' default `on_unavailable="keep"` leaves managed files alone, so an outage does
not read as "everything was revoked".

**What reaches the disk depends on what you pass as `skills`.** A fixed list, such as
`skill_refs(config)`, is never re-read, so the watcher cannot see a config change:

| Change in LaunchDarkly | `"*"` | Fixed list | `config_skills(key, context)` |
|---|---|---|---|
| A skill is deleted (possible only once no variation pins it) | Pruned | Stays on disk, reported `error` on every run | Already pruned, when the config stopped referencing it |
| A config moves `pdf-extraction` from v2 to v3 | Unaffected: `"*"` already follows the newest version | v2 stays on disk, reported `error`; v3 is never written | v3 replaces v2 |
| A config stops referencing a skill | Unaffected: `"*"` asks for the whole library | Stays on disk | Pruned |

So a revoked skill leaves the disk under `"*"` and `config_skills`, never under a fixed list.
Keep a fixed list for a set that genuinely does not change for the life of the process.

#### Following an AI Config's changes

`config_skills(key, context)` returns a `SkillSource`: a requested set that is read on every
reconcile instead of being fixed when you call `watch_skills`. The watcher also re-reconciles
when that AI Config changes in the base LaunchDarkly client, so a version bump or an unpinned
skill reaches the disk once changes have been quiet for `debounce`.

```python
from launchdarkly_ai_server import config_skills, init_client, watch_skills

await init_client()  # config_skills needs an initialized client; it never creates one
report, watcher = await watch_skills(
    config_skills("doc-agent", {"kind": "user", "key": "user-123"}),
    ".claude/skills",
)
```

- **A failed evaluation never reads as "no skills".** Each read evaluates the config with
  `variation(key, context, None)`. Only a disabled variation, or a config with no `skills`
  field, answers `[]`, and those are answers from LaunchDarkly, so their skills are pruned. No
  initialized client, a `variation` that raises, the default (a missing flag or a client that
  is not ready), or a malformed variation or `skills` field is a failed read: the reconcile
  reports it as a run-level `error` (or raises, with `on_unavailable="raise"`) and changes
  nothing on disk. There is no retry timer: the next store or config change is the retry,
  and a client that finishes initializing reports a change for every flag.
- **Each read is a real evaluation.** It records an evaluation event in the base SDK, as
  `inspect_config` does: once per reconcile, which the debounce bounds. It sends no AI
  telemetry.
- **Following changes needs the base client's change signal.** The watcher registers one
  `flag_tracker` listener and raises `RuntimeError` when no AI client is initialized, when the
  client has no `flag_tracker` (a client brought to `init_client` that implements only
  `variation`), or when the client is offline. The listener only wakes the watcher; the
  config is read on the watcher's own thread, never on the base SDK's delivery thread.
- **A dropped skill is pruned on the next reconcile whose retrieval is available.** A skill
  the store answers `absent` for keeps its file under its own key, reported `error`, and does
  not stop the dropped skill being pruned in the same run. A store that raises, has not
  received its initial data, or runs out of `timeout` holds the prune until a later run.
- **Daemon mode follows skill-store changes only.** With `use_ldd=True`, or
  `ldclient.datasystem.daemon(...)`, the base client has no data source, so its `flag_tracker`
  never fires and nothing reports it. Call `watcher.notify()` yourself if you learn of config
  changes some other way.
- **Several configs, or a custom resolution, take a hand-built source.**
  `SkillSource(refs, config_keys=(...))` takes a zero-argument function, sync or async,
  returning `SkillReference` values and key strings, plus the config keys whose changes should
  re-read it. Raise from `refs` when you cannot tell; returning `[]` prunes every managed
  skill. An answer that is not a sequence of references and keys, or holds one invalid entry,
  is a failed read too. With `config_keys=()` the watcher subscribes to nothing; call
  `watcher.notify()` from your own change listener. `config_keys` must be a sequence:
  `config_keys="doc-agent"` raises `TypeError`.
- **`timeout` covers the read, with one limit.** An async `refs` still pending at the deadline
  is cancelled. A synchronous one cannot be interrupted, so a slow one uses up the time left
  for the rest of the reconcile.

**Without the watcher, the revocation bound is process lifetime.** If you call `write_skills`
once at boot and never run `watch_skills`, a skill revoked after boot stays on disk, and in the
agent's context, until the process reconciles again. To pull a skill immediately, restart or
re-run `write_skills`. Neither recalls content an agent has already read into a conversation.

**One network timeout, and its default depends on the mode.** `read_timeout` bounds every socket
operation of a request, connecting included. In `mode="poll"` it bounds the whole request
(default 10 seconds); in `mode="stream"` it bounds each wait for the next bytes (default 300
seconds, well beyond LaunchDarkly's heartbeat interval).

**The connection carries only skills.** Every request declares the skill payload, so flag and
segment objects do not arrive on it. Any other object kind is skipped, not rejected, and
counted in `diagnostics.objects_ignored`; a nonzero count means the payload has a kind this
version does not recognise, not that something failed.

> **Beta caveats, worth knowing before you deploy.** Payload signing does not exist on this
> channel yet, so delivery is TLS-only and the content hash establishes self-consistency, not
> origin authenticity. The SDK-facing FDv2 endpoints are available to every account. An
> account without Agent Skills access receives no skill content rather than an error status.
> An HTTP 403 is reported as a fatal error explaining what to check. `ld-relay` does not
> speak the FDv2 endpoints, so relay-only deployments cannot receive skills.

**If every skill comes back empty, check `diagnostics.hashless_objects`.** Objects without a
`contentHash` are withheld, so a nonzero count means skills are being withheld, not that the
environment has none. The store also logs an error per hashless object. There is no fallback
that skips verification.

| Export | Description |
|---|---|
| `config_skills(key, context)` | A `SkillSource` that evaluates AI Config `key` for `context` on every read. Raises from the read, rather than answering `[]`, for anything but a disabled variation or a parsed config. Never initializes the client. See *Following an AI Config's changes* above. |
| `SkillSource(refs, config_keys=())` | A requested set read when it is needed: `refs` is a zero-argument function, sync or async, returning `SkillReference` values and key strings; `config_keys` names the AI Configs whose changes make a watcher read it again. Frozen; `config_keys` is held as a tuple. A non-callable `refs`, a string `config_keys`, or an entry that is not a non-empty string raises `TypeError`. |
| `skill_refs(config)` | Project a config's `skills` array into `list[SkillReference]`. Pure — no client, store, or network needed. Returns `[]` when the field is absent. Raises `ValueError` when the config is not a dict (including the `None` a failed `inspect_config` returns) or the field is present but malformed (including `null`), so neither reaches a pruning reconcile as "no skills". |
| `get_skill(key, *, version=None)` | One verified skill, or `None`. `version=None` means newest available; a specific `version` matches exactly. Raises only when no store is configured. |
| `get_skill_result(key, *, version=None)` | The same retrieval, reporting **why**: a frozen `SkillOutcome` with `.skill`, `.reason` (`ok` / `absent` / `integrity_failure` / `store_unavailable` / `wrong_version`), and `.detail`. See *Failing closed on tampering* above. Raises only when no store is configured. |
| `get_skills(refs)` | Batch form. Accepts `SkillReference` values and bare key strings (string = latest). Results follow input order; missing or unverifiable entries are omitted. |
| `all_skills()` | Every verified skill the store holds, one per key at its newest version. |
| `write_skills(skills, root, *, prune=True, timeout=10.0, on_unavailable="keep")` | Materialize skills under `root`, returning a `ReconcileReport`. `skills` is a sequence of `Skill` / `SkillReference` / key strings, `"*"`, or a `SkillSource`, which is read once; a source that raises or answers anything malformed is an unavailable retrieval. `prune` removes formerly-managed skills no longer requested. `on_unavailable="raise"` raises instead of reporting when content cannot be retrieved. Raises `ValueError` for an unusable root, a negative or non-finite `timeout`, or an unrecognised `on_unavailable`. `timeout=0` is valid and makes every skill report an error. **Performs synchronous filesystem I/O — see the note below.** |
| `SkillStore` | The structural interface content arrives through: `get_object(kind, key, version=None)`, `all_objects(kind)`, optional `is_initialized()`, `add_listener(kind, fn)` / `remove_listener(kind, fn)`. A store without `is_initialized()` is treated as initialized. Both shipped stores deliver only the skill kind, so `add_listener` on any other kind raises. |
| `InMemorySkillStore(objects=None)` | A dict-backed store with `put(raw)`, for local development and testing. Holds several versions of a key. |
| `LaunchDarklySkillStore(sdk_key, *, base_uri=…, stream_uri=…, mode="stream", …)` | The delivery transport: a store fed by LaunchDarkly over the SDK-facing FDv2 channel. `start()`, `wait_for_skills(timeout)`, `is_initialized()`, `close()`, `diagnostics`, `failed`; also a context manager. `close()` is **final** — `start()` afterwards raises. `poll_interval`, `read_timeout`, `initial_backoff` and `max_backoff` must be positive and finite, and `initial_backoff` may not exceed `max_backoff`. **Server-side only.** See *Receiving skills from LaunchDarkly* above. |
| `watch_skills(skills, root, *, debounce=0.5, on_reconcile=None, …)` | `write_skills` plus a re-reconcile on every delivery change, and, for a `SkillSource`, on every change to one of its `config_keys`, so revocation takes effect once changes have been quiet for `debounce` rather than at the next restart. `watcher.notify()` schedules a reconcile through the same debounce. Returns `(initial report, SkillWatcher)`; close the watcher when done. `debounce` is in **seconds**, non-negative and finite. `on_reconcile` receives each *subsequent* report. One watcher per root. |
| `StoreDiagnostics` | What the transport has seen: `payloads_transferred`, `skill_objects_received`, `objects_ignored`, `objects_revoked`, `payloads_ignored`, `hashless_objects`, `connection_failures`, `last_error`. |

Configure the store with `set_skill_store(store)`. It applies on every call, before or after
`init_client`, and `None` is ignored rather than clearing a configured store. Anything else
without callable `get_object` and `all_objects` raises `TypeError`. Replacing a store does not
close the previous one, and a running watcher keeps the store it started with. With none
configured, the accessors raise `RuntimeError` explaining what to do, and `write_skills`
reports the failure (or raises, with `on_unavailable="raise"`). `shutdown()` clears it.

`ReconcileReport.actions` holds one `ReconcileAction` per outcome (`written`, `updated`,
`skipped_current`, `removed`, or `error`), each with `key`, `version`, the resolved `path`, and
`error`. `report.ok` is `True` when no action is an `error`, and `report.errors` lists the
`error` actions. A failure that belongs to the whole run, such as an unreadable manifest, has
the empty string as its `key`.

The fixed on-disk values are exported, so you do not have to hardcode them:
`MANIFEST_FILENAME` (`.launchdarkly-skills.json`, handy for a `.gitignore`), `SKILL_FILENAME`,
and `MANIFEST_VERSION`. So are the closed-set types, for annotating your own helpers:
`ReconcileActionKind` (`written` / `updated` / `skipped_current` / `removed` / `error`),
`OnUnavailable` (`keep` / `raise`), and `SkillOutcomeReason` (`absent` / `integrity_failure` /
`ok` / `store_unavailable` / `wrong_version`).

**`write_skills` blocks.** It is `async` for parity with the other accessors, but awaits
nothing except an async `SkillSource`: all file I/O runs inline and holds the event loop for
the duration. Wrap it in
`asyncio.to_thread` if that matters; `timeout` is checked between steps, not mid-step. Do not
run two reconciles against the same root concurrently — they race on the manifest.

`all_objects` returns one entry per `(key, version)` under keys that are **opaque** to the SDK.
Identity comes from each object's own `key` and `version` fields, so a store can key its map
however its transport does.

> `Skill.content` is `bytes` — the verified verbatim bytes LaunchDarkly delivered, exactly
> what was hashed. The SDK never parses them; to read the frontmatter, decode and parse the
> content yourself.

#### Privilege separation: the agent must not be able to rewrite its own skills

**Run `write_skills` as a different identity than the agent.** Reconcile as one user, run the
agent as another. The reconcile sets modes explicitly rather than from your umask: skill files
and the manifest at `0644` (via `fchmod` on the descriptor, so it cannot be redirected),
per-skill `<root>/<key>/` directories at `0755` (keeping a setgid bit inherited from a setgid
root, so a shared group still propagates), and never the execute bit. Those modes only
protect anything if the two identities differ.

**What to verify, as the identity that will run the agent.** The SDK cannot check this for you
(see below), so make it a deployment step. The agent's identity must have no write access to:

- the managed root itself,
- the per-skill directories `<root>/<key>/` and the files `<root>/<key>/SKILL.md`,
- the manifest at `<root>/.launchdarkly-skills.json`,
- **the root's parent, and every ancestor directory above it.** Write access there lets the
  root be renamed aside and replaced with a symlink, redirecting the reconcile, and the agent's
  own skill lookups, to a directory the agent controls. In the layout `<app>/.claude/skills`
  the parent is `.claude`, which an agent identity is likely to own.

```bash
# Run as the agent's user. Every line should print DENIED.
root=.claude/skills
for target in "$root" "$root/.launchdarkly-skills.json" "$root"/*/ "$root"/*/SKILL.md; do
  [ -e "$target" ] || continue
  if [ -w "$target" ]; then echo "WRITABLE — fix this: $target"; else echo "DENIED: $target"; fi
done

# The root's ancestors, up to /. A writable one is enough to rename the root
# aside and put a symlink where it was, so these matter as much as the root.
ancestor=$(cd "$(dirname "$root")" && pwd)
while :; do
  if [ -w "$ancestor" ]; then echo "WRITABLE ANCESTOR — fix this: $ancestor"; else echo "DENIED: $ancestor"; fi
  [ "$ancestor" = / ] && break
  ancestor=$(dirname "$ancestor")
done
```

The managed root's own mode is **yours, not the SDK's**: `write_skills` creates only that leaf
directory, with your umask, because you chose the path. `chown reconcile-user:agent-group` and
`chmod 0755` on the root is what makes the rest of the tree's modes meaningful.

**Why this is the mitigation that matters.** A `SKILL.md` is agent *instructions*: an agent
that can write its skills directory can rewrite its own instructions, and an agent handling
untrusted input may be induced to. The manifest is more sensitive still, because it tells the
next reconcile which paths the SDK owns and may delete; editing it can keep a revoked skill or
aim the SDK's delete at something else. `write_skills` re-validates every manifest entry as
untrusted input, but an agent that cannot edit it at all is the stronger position.

Ancestors matter for the same reason. An identity that can rename a directory above the root
can substitute the whole tree, with no race involved, and the agent then loads skills it wrote
itself. Descriptor pinning inside `write_skills` cannot prevent that, because the substituted
tree is what the agent reads.

**The SDK does not report whether the root is writable.** It knows only its own identity, which
just wrote there. It cannot know which identity will run the agent, so any check would answer
the wrong question and look like reassurance where caution is needed.

---

### Utility Helpers

```python
from launchdarkly_ai_server import parse_template, parse_json_with_possible_fences

# Replaces {{variable}} placeholders, supports dot-notation ({{user.name}})
prompt = parse_template("Hello, {{name}}!", {"name": "Alice"})

# Parses JSON that may be wrapped in ```json fences
data = parse_json_with_possible_fences(model_output)
```

## Shared Types

All types are exported from this package. Handler packages import them from here and never redefine them.

| Type | Description |
|---|---|
| `AiConfigRep` | The AI configuration object fetched from a LaunchDarkly flag variation |
| `Tool` | A tool definition (name, description, JSON Schema parameters) |
| `ProviderHandler` | The callable type that all handler packages produce |
| `ProviderResponse` | The value returned to callers: `response`, `usage`, `track_data`, `judge_results?`, `judge_tasks?`. `judge_results` is populated when `skip_judges=False`; `judge_tasks` (a `list[JudgeTask]`) is populated when `skip_judges=True`. |
| `ConfigArgs` | Arguments accepted by `config()` (key, handler, tool_handlers, registry) |
| `NativeTool` | Marker class for provider built-in tools |
| `LDContext` | Standard LaunchDarkly context dict. Import from `launchdarkly_ai_server`. |
| `GraphOptions` | Options accepted by `graph()` (handlers, tool_handlers, graph_judge — no context) |
| `GraphDefinition` | A resolved agent graph: topology accessors, `run_node`, and the traverse primitives (attribute access, e.g. `gd.enabled`, `gd.get_node(key)`) |
| `GraphNode` / `GraphEdge` | A dataclass node (`.key`, `.config`, `.meta`, `.edges`, `.is_terminal`) and a dataclass directed edge (`.key`, `.source_key`, `.target_key`, `.handoff`) |
| `ProviderGraphResponse` | A dataclass returned by `graph(...).invoke()`: `.response`, `.usage`, `.judge_results` |
| `GraphTopology` | The parsed graph flag shape (`root` + `edges`) |
| `Skill` | A frozen skill document: `.key`, `.version`, `.content` (verified verbatim `bytes`), `.content_hash`, `.name?`, `.description?` |
| `SkillReference` | A frozen version-pinned pointer to a skill: `.key`, `.version` |
| `SkillOutcome` | A frozen retrieval outcome: `.skill`, `.reason` (`SkillOutcomeReason`), `.detail` |
| `ReconcileAction` | One `write_skills` outcome: `.key`, `.action`, `.version?`, `.path?`, `.error?` |
| `ReconcileReport` | The `write_skills` result: `.actions`, `.ok`, and `.errors` |
