# Agent Guide — `launchdarkly-ai-openai-agents`

> **Span shape.** This package emits `invoke_agent` → `chat {model}` → `execute_tool {name}`, with
> tool spans as siblings of `chat`. Span construction lives in `spans.py` beside the handler.
> Conversation content is on unless the caller passes `capture_content=False`, or the process turns it off. See [Process-wide defaults](../client/README.md#process-wide-defaults).
> `TELEMETRY-CONTRACT.md` at the repo root is the authority; read it before changing span code.


This document tells an agent exactly how this package is implemented so it can be correctly modified, debugged, or used as a reference when building a new handler.

---

## Role and Routing

This is a **Tier 1 handler package**. It wraps the OpenAI Agents SDK (`agents` Python package) and exposes a `ProviderHandler` that routes to flag variations where:

```
provides_for = ('OpenAI', 'agent')
```

That means the LaunchDarkly flag variation must have `provider.name == "OpenAI"` and `meta.mode == "agent"`.

---

## File Map

| File | Responsibility |
|---|---|
| `src/launchdarkly_ai_openai_agents/handler.py` | All implementation — tool wiring, agent construction, run invocation, telemetry |
| `src/launchdarkly_ai_openai_agents/graph.py` | `openai_graph()` convenience wrapper around `graph()` |
| `src/launchdarkly_ai_openai_agents/native_graph.py` | `to_openai_agents()` native graph adapter, including the `agents` / `linked_variations` options |
| `src/launchdarkly_ai_openai_agents/code_defined.py` | `resolve_openai_agent()`, `_instrument` (the copy's observers) and `_ResolvedAgentHooks`, the copy's agent hooks |
| `src/launchdarkly_ai_openai_agents/models.py` | `TrackedModel`, `TrackedModelProvider`, `wrap_model()` / `wrap_model_provider()`: model wrappers that report failed calls |
| `src/launchdarkly_ai_openai_agents/mapping.py` | `_variation_changes()`, the one mapping of a config onto a code `Agent`, and `_build_config_tools()` |
| `src/launchdarkly_ai_openai_agents/utils.py` | Shared utility helpers (e.g. `await_coroutine_or_run`) |
| `src/launchdarkly_ai_openai_agents/__init__.py` | Package exports |
| `src/launchdarkly_ai_openai_agents/_version.py` | `PACKAGE_NAME` and `__version__`, sent with `$ld:ai:sdk:info` and `$ld:ai:sdk:usage` |

---

## Exports

```python
# Factory — returns a ProviderHandler with provides_for attached
def create_openai_agents_handler(*, capture_content: bool | None = None, agent: Agent | None = None) -> ProviderHandler: ...

# Code-defined agent — returns a tracked copy of the code's Agent, or the agent itself on a fallback row
async def resolve_openai_agent(agent, *, key, context, linked_variation, tool_handlers=None, model_provider=None, **shared_options) -> Agent: ...
def wrap_model_provider(provider=None) -> ModelProvider: ...
def wrap_model(model) -> Model: ...

# Convenience wrapper — equivalent to config(key=config_key, handler=create_openai_agents_handler()).invoke(user_input, context)
def openai_agents(config_key: str, user_input: str, context: dict, **kwargs) -> ProviderResponse: ...

# Graph convenience wrapper
def openai_graph(key: str, options: dict | None = None): ...

# Native graph adapter
def to_openai_agents(def_promise: Awaitable[GraphDefinition], opts: OpenAINativeGraphOptions | None = None) -> NativeGraphRunner: ...
```

---

## Implementation Details

### 1. Prompt / Instructions

`config.instructions` is used as the system prompt when present. If absent, `config.messages` is consulted: `system`-role messages are combined into the system prompt, and `user`/`assistant` messages form conversation history prepended to `user_input`.

```python
if config.get("instructions"):
    instructions = parse_template(config["instructions"], variables)
elif config.get("messages"):
    sys_msgs = [m for m in config["messages"] if m.get("role") == "system"]
    conv_msgs = [m for m in config["messages"] if m.get("role") != "system"]
    if sys_msgs:
        instructions = parse_template("\n".join(m["content"] for m in sys_msgs), variables)
    history = "\n".join(parse_template(m["content"], variables) for m in conv_msgs)
    prompt = f"{history}\n\n{user_input}" if history else user_input
```

### 2. Tool Wiring (`_build_agent_tools`)

Each `Tool` in `config.tools` is converted to an agents SDK `FunctionTool`:

```python
FunctionTool(
    name=name,
    description=tool_cfg.get("description", ""),
    params_json_schema=tool_cfg.get("parameters") or {"type": "object", "properties": {}},
    on_invoke_tool=_execute,   # async (ctx, args_str) → str
)
```

The `on_invoke_tool` callback receives `(ToolContext, json_args_str)`. Arguments arrive as a **JSON string** and must be parsed with `json.loads`. The result is returned as `str(result)`.

If `config.tools` is absent, the tools list is empty.

### 3. Agent Construction and Run

```python
agent = Agent(
    name="assistant",
    model=config["model"]["name"],
    instructions=instructions,   # omitted if None
    tools=tools,                 # omitted if empty
)
result = await Runner.run(agent, prompt)
```

The Agents SDK manages the full agentic loop — tool calls, retries, and re-prompting — internally. The handler does not implement any loop.

### 4. Reading Results

```python
output = result.final_output or ""
usage = result.input_usage  # has input_tokens, output_tokens, total_tokens (snake_case)
```

Token counts are on `result.input_usage` using snake_case (`input_tokens`, `output_tokens`, `total_tokens`). These map directly to `parse_usage`'s expected keys.

### 5. Telemetry

Span name: `'openai.agent.run'`
Span attributes set before the call:
- `gen_ai.operation.name` = `'chat'`
- `gen_ai.system` = `'openai'`
- `gen_ai.request.model` = `config.model.name`

Prompt event: `gen_ai.content.prompt` = `instructions + '\n\nQuery:\n' + user_input`.

Span attributes set after the run:
- `gen_ai.response.model` = `config.model.name`
- `gen_ai.usage.input_tokens`
- `gen_ai.usage.output_tokens`
- `gen_ai.usage.total_tokens`

On error: `span.record_exception(exc)`, status ERROR, span ended, error re-raised.

---

### 6. Code-defined agents (`resolve_openai_agent`)

- **Ownership** is decided in core: a linked variation whose `_ldMeta.managedInCode` is `false` arrives as `source == "variation"` and is mapped. The native graph's `agents` option applies the same rule per node with `_is_code_owned(node.meta)`.
- **Copy, never mutate.** A tracked row returns `agent.clone(**changes, hooks=_ResolvedAgentHooks(...))`. `_variation_changes` (in `mapping.py`) is the only mapping, also used by `create_openai_agents_handler(agent=...)` and the native graph's `agents` option.
- **Hooks are agent-level** (`AgentHooksBase`), and each callback awaits the user's own `agent.hooks` first. Verified against `openai-agents` 0.18.1: the Runner calls `on_start`, `on_llm_start` / `on_llm_end`, `on_tool_start` / `on_tool_end`, `on_end`, and `on_handoff` on the **handing-off** agent's hooks (`source` is that agent).
- **Run key.** Every hook context of one `Runner` run shares the run's `usage` object, so runs are keyed on its identity, and two concurrent runs of one copy never mix. A handoff away from the copy ends its run; coming back starts a new one.
- **No failure hook, so observers.** A run that raises fires no agent hook. `_instrument` gives the copy observers that report each failure at once, all in `code_defined.py` and `models.py`:
  - **Model.** The copy's model is a `TrackedModel` (a delegating `agents.models.interface.Model`). `on_llm_start` registers the turn under the identity of its `input_items` list, which the Runner passes to `model.get_response` / `stream_response` unchanged (`run_internal/run_loop.py`, 0.18.1), so the wrapper finds the run without tracing, and concurrent runs never mix. Each failed attempt ends its `chat` span ERROR (`error.type` = exception class, `http.response.status_code` when present); the next attempt opens a new span. Whether a retry follows is the Runner's rule (`run_internal/model_retry.py`): the conversation-locked compatibility retry (up to 3), then `max_retries` and the policy. The copy's retry policy is wrapped in `_ObservedPolicy`, which reports the policy's decision (with the Runner's replay veto applied). A failure with no retry fails the run. A policy set by `RunConfig.model_settings` is not observed, so that failure stays pending and is reported with its own `error.type` when the run's context is released.
  - **Model resolution.** A `Model` on the agent bypasses `RunConfig.model_provider` (`turn_preparation.get_model`), so a name resolves lazily through `resolve_openai_agent(model_provider=...)`, or, when none was given, through the `RunConfig.model_provider` of the wrapped `Runner` call in flight (`runner_spans.current_model_provider()`, read from the call's `run_config` keyword; a `TrackedModelProvider` is unwrapped so calls are not reported twice), else `MultiProvider()`. The model is re-resolved when the run's provider changes. When the agent's settings equal the implicit defaults for its name, the copy gets `ModelSettings()` and the wrapper applies those defaults under the Runner's settings, so a `RunConfig(model="...")` override still gets its own name's defaults. `wrap_model_provider()` / `wrap_model()` wrap a `RunConfig` override the same way; a call with no registered run passes through.
  - **Tools.** Each `FunctionTool` is copied (`copy.copy`, which rebinds its failure handler to the copy). Its resolved failure function is wrapped to record an answered error (span ERROR, `tool_error`, no result, run continues), and `on_invoke_tool` is wrapped to fail the run on an escaping error.
  - **Guardrails.** Input and output guardrails are copied with an observing `guardrail_function`. A tripwire, or a cancellation (the Runner cancels the others when one trips), fails the run. With output guardrails, `on_end` defers success until the last of the copy's guardrails passes.
  - **The Runner's agent span** (`runner_spans.py`). The Runner starts an agent span per agent, makes it current, and finishes it in a `finally`, also with tracing disabled (a `NoOpSpan`). The hooks find it from the current turn span (`_prev_span_token.old_value`, matched by `AgentSpanData.name`), and `NoOpSpan.finish` / `SpanImpl.finish` are wrapped once, process-wide, to call back for a watched span. In that `finally`, `sys.exc_info()` is the error the Runner raises; an error whose traceback never passed through the `agents` package is the app's own and is ignored. `attach_error_to_span` is wrapped too, for the streamed max-turns stop, which raises only to the consumer. `on_end` defers success to this finish when the span was found. Judges and shadows start when the `Runner.run` / `run_sync` / `run_streamed` call the run is in settles: `runner_spans` wraps all three once per process (each is its own classmethod delegating to the default `AgentRunner`, so none calls another), as the TypeScript SDK wraps `Runner.run`, and each call is a scope (a context variable the hook tasks share) whose return or raise, or for a streamed run its stream completing (the app's `stream_events()` iteration ending once the run loop has finished, or the run loop finishing when nobody reads the stream), releases its runs (`hold_after_success(bounded=False)` / `release_after_success`); that wait has no `run_timeout_seconds` cap, because the call always settles. A `run_sync` return calls `release_after_sync_return` instead: the run's held task wakes the next time the default loop runs, and a start scheduled on the core's own daemon-thread loop (`_spawn_on_sdk_loop`) fires after `run_timeout_seconds` if that loop never ran; whichever comes first claims the start, and `shutdown()` cancels both. This holds after a handoff away, while the Runner goes on with another agent. A run in no wrapped call (an `AgentRunner` the app drives) is released by its `Runner.run` task span (`TaskSpanData`), which the Runner finishes just before returning; with neither, the judges and shadows wait for `run_timeout_seconds` or `shutdown()`, never less. A handoff ends the copy's run as a success with no final output, so its judges are skipped and its shadows still run. A cancelled model call, which the Runner also causes when a guardrail trips, waits for it too.
  - **Release.** Each run's key (the run's `usage`) has a `weakref.finalize`: a run still open when the Runner drops its context ends as `run_unfinished`, or with its pending model error. A streamed run also watches its task (`asyncio.current_task()` at the first streamed attempt) and ends with the task's error, `cancelled`, or `run_unfinished`.
  - The core's fallback (`run_timeout_seconds` counted from the run's last signal, `weakref.finalize` on the copy, `shutdown()`, and an `atexit` hook) is the last resort.

## OTel Setup

This package emits one span per invocation using `opentelemetry-api`. **No OTel configuration is needed in this package** — the tracer provider is registered by `init_client()` in `launchdarkly-ai-server` (or `launchdarkly-ai-python`).

To receive spans, install the OTel SDK in your application:
```sh
pip install "launchdarkly-ai-python[otel]"
# or:
pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
```

Span names and attributes are described in [Implementation Details → Telemetry](#5-telemetry) above.

---

## `init_client()` — When to Call It

**You do not need to call `init_client()` from this package.** Every entry point (`openai_agents()`, `config().invoke()`) lazily initializes the LaunchDarkly client on the first call, as long as `LD_SDK_KEY` is set in the environment.

**Call `init_client()` explicitly in your application startup code when you need to:**

- **Pass custom options** — `serviceName`, `environment`, or OTel configuration:
  ```python
  from launchdarkly_ai_python import init_client  # or launchdarkly_ai_server
  await init_client({"serviceName": "my-service", "environment": "production"})
  ```
- **Use a custom or edge runtime (BYOC path)** — pass a pre-initialized client that satisfies `LDClientInterface`:
  ```python
  from launchdarkly_ai_server import init_client
  ld_client = create_your_custom_client(os.environ["LD_SDK_KEY"])
  await init_client(ld_client)
  ```
- **Pre-warm the connection** — call `init_client()` at startup to avoid cold-start latency on the first user request.

`init_client()` is idempotent — calling it twice is a no-op. Never call `init_client()` inside this handler package; initialization belongs in application startup code. Full details in the [`launchdarkly-ai-server` agents.md](../client/agents.md#lifecycle-invariants).

---

## Dependencies

| Package | Why |
|---|---|
| `agents` (openai-agents) | `Agent`, `Runner.run()`, `FunctionTool` |
| `launchdarkly-ai-server` | `AiConfigRep`, `ProviderHandler`, `parse_template`, `create_handler` |
| `opentelemetry-api` | `StatusCode`, `trace.get_tracer().start_span()` for span creation |

---

## Common Pitfalls

- **`on_invoke_tool` receives a JSON string**: unlike some other frameworks, arguments arrive as `args_str: str` and must be decoded with `json.loads(args_str)`. An empty string should be treated as `{}`.
- **`callable(handler)` guard**: the executor checks `callable(handler)` before calling it. Passing a `NativeTool` sentinel as a `tool_handlers` value will produce a clear `"No handler registered"` error rather than an opaque TypeError.
- **No manual loop**: do not add a tool-call loop. The Agents SDK's `Runner.run()` handles everything internally. Adding a manual loop on top would double-execute tools.
- **`result.final_output` may be `None`**: if the agent completes without producing a final text output (e.g. it only executed tools), `final_output` is `None`. The `or ""` guard is required.
