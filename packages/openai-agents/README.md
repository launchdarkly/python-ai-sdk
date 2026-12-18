# `launchdarkly-ai-openai-agents`

OpenAI handler for `launchdarkly-ai-server` using the **OpenAI Agents SDK** (`openai-agents`). Delegates the full agentic loop — tool calls, retries, and orchestration — to the Agents SDK.

**`provides_for`:** `['OpenAI', 'agent']` — matches flag variations where `provider.name` is `"OpenAI"` and `meta.mode` is `"agent"`.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-openai-agents
```

Needs `openai-agents` 0.18.1 or later, below 0.25. pip installs a matching version.

Set `OPENAI_API_KEY` in your environment (the OpenAI SDK reads it automatically).

## Usage

### With `config()`

```python
import asyncio
from launchdarkly_ai_server import config, shutdown
from launchdarkly_ai_openai_agents import create_openai_agents_handler

async def main():
    result = await config(
        key="my-ai-config-flag",
        handler=create_openai_agents_handler(),
        tool_handlers={"search": lambda q: "..."},
    ).invoke("Summarize today's changelog", {"kind": "user", "key": "user-123"})

    print(result.response)
    await shutdown()

asyncio.run(main())
```

Tool handlers may be sync or async. Sync handlers run on the event-loop thread, so
blocking I/O stalls the agent. Keep graph `__handoff_*` handlers synchronous: routing
records the selected edge on the call itself, and moving them onto `asyncio.to_thread`
would break that.

### Convenience wrapper

```python
import asyncio
from launchdarkly_ai_openai_agents import openai_agents

async def main():
    user_input = "Summarize today's changelog"
    result = await openai_agents(
        user_input,
        {"kind": "user", "key": "user-123"},
        {"key": "my-ai-config-flag"},
        variables={"user_input": user_input},
    )
    print(result.response)

asyncio.run(main())
```

### Agent graphs — `openai_graph()`

Runs a LaunchDarkly agent graph with the OpenAI agent handler pre-bound. Equivalent to calling the base `graph()` with `handlers=[create_openai_agents_handler()]`. See the [core client docs](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md#graphkey-options) for the full `graph()` API.

```python
import asyncio
from launchdarkly_ai_openai_agents import openai_graph

async def main():
    result = await openai_graph("support-graph").invoke(
        "I was double charged",
        {"kind": "user", "key": "user-123"},
    )
    print(result["response"])

asyncio.run(main())
```

### Native graph adapter — `to_openai_agents()`

Converts a `resolve_graph()` result into a framework-native OpenAI Agents swarm (post-order traversal: leaves → root). Children are wired as handoffs; the root is run with `Runner.run`.

If a node fails, is cancelled, or the caller stops reading the run, that node reports the failure and the tokens it had already spent under its own run id. Nodes that already finished keep their success, and the graph run sends `$ld:ai:graph:invocation_failure` once, even for a cancellation.

```python
import asyncio
from launchdarkly_ai_server import resolve_graph
from launchdarkly_ai_openai_agents import to_openai_agents

async def main():
    ctx = {"kind": "user", "key": "user-123"}
    result = await to_openai_agents(
        resolve_graph("support-graph", context=ctx),
        {"tool_handlers": registry.tools, "context": ctx},
    ).call("I was double charged")
    print(result["response"])

asyncio.run(main())
```

### Code-defined agents — `resolve_openai_agent()`

Keep your `Agent` in code and run it with your own `Runner`. LaunchDarkly decides per request which variation runs, and tracks each run.

```python
from agents import Agent, Runner
from launchdarkly_ai_openai_agents import resolve_openai_agent

python_bot = Agent(name="python-bot", instructions=PYTHON_BOT_PROMPT, model="gpt-5-mini", tools=[search])
agent = await resolve_openai_agent(python_bot, key="python-bot", context=user, linked_variation="code")
result = await Runner.run(agent, question)
```

- **The linked variation, code-owned**, returns a copy (`agent.clone(hooks=...)`) with your content unchanged. When LaunchDarkly's copy of the prompt or model differs, your code still runs and the root span carries `launchdarkly.code.drift`.
- **The linked variation, LaunchDarkly-owned** (`_ldMeta.managedInCode` is `false`, as after `ldcli sync prompts detach`), is mapped exactly like another variation, below. A missing or non-boolean `managedInCode` means code-owned.
- **Another variation** returns a copy with its instructions, model and model settings (merged field by field, the variation winning). When the variation has `tools`, it selects your function tools by name and its descriptions replace theirs; a variation tool your agent lacks is built from `tool_handlers=`, or dropped with a warning. Name, handoffs, guardrails, output type, hosted tools and hooks stay yours. `max_turns` is a `Runner.run` argument, so it is not applied.
- **Off, missing, unreachable, invalid, or a provider other than OpenAI** returns your own agent, untracked, logged once.

Each run of the copy is one AI run with the handler's span tree. Your own `agent.hooks` still fire, first. Judges and sampled shadows run in the background after a successful run, once the `Runner.run`, `Runner.run_sync` or `Runner.run_streamed` call has settled (a streamed run settles when its stream completes, or, if you stop reading without closing the stream, once `run_timeout_seconds` pass after its run loop finished with no event read), however long the Runner goes on after a handoff away from the copy. Only a run in no such call, an `AgentRunner` you drive yourself, has its wait capped at `run_timeout_seconds`. After `Runner.run_sync` they start the next time the thread's default event loop runs; if it has not run within `run_timeout_seconds` of the return, they start on the SDK's own background loop instead, and `shutdown()` drops them. This package's handler is used for OpenAI, and `handlers=` adds others.

**Errors are reported as they happen.** The Agents SDK tells an agent's hooks about success and not about failure, so the copy carries observers where failures happen:

- **Model calls.** The copy's model is wrapped. A failed call ends its `chat` span ERROR with `error.type` set to the exception's class and `http.response.status_code` when the provider returned one. When no retry follows, under your model settings' `retry`, the run ends at once with `$ld:ai:generation:error` and the same `error.type` on the root. A retry that then succeeds is a success, with one ERROR `chat` span per failed attempt. A cancelled call ends the run with `error.type = cancelled`.
- **Tools.** A tool error your tool's failure function answers (the default) ends that `execute_tool` span ERROR with `error.type = tool_error` and no result, and the run goes on. A tool error that escapes (`failure_error_function=None`) fails the run with the error's class.
- **Guardrails.** A tripwire of the agent's own input or output guardrails fails the run (`InputGuardrailTripwireTriggered` or `OutputGuardrailTripwireTriggered`). Success waits for the agent's output guardrails, so a tripped run is never counted as a success.
- **The run's end.** The Runner finishes its own agent span for the run in a `finally`, whether or not you trace (with tracing off it is a no-op span). The SDK reads the run's end there: the error the Runner is raising gives the exact `error.type` for max turns (`MaxTurnsExceeded`), an error in your own hooks or `RunConfig` hooks, a `RunConfig` guardrail tripwire, and a cancellation between turns (`cancelled`). A successful run is reported at that point too, after every output guardrail has passed. A run that pauses for a tool approval and is never resumed is ended as `run_unfinished` once `run_timeout_seconds` (600 by default) pass with no signal from the run and no model or tool call in flight, when the copy is released, at `shutdown()`, or at process exit.
- Every span a cancellation ends carries `launchdarkly.run.cancelled = true`.

The copy carries a `Model` object, and the Runner does not pass a model object through `RunConfig(model_provider=...)`. So the copy resolves the agent's model name itself, at the first model call of each run: through `model_provider=` when you pass one to `resolve_openai_agent`, otherwise through the `RunConfig.model_provider` of the `Runner.run`, `run_sync` or `run_streamed` call it runs in, as the Runner would (the Agents SDK's `MultiProvider` when the call has no `RunConfig`). An agent with no model gets the provider's default model, and the implicit GPT-5 model settings still apply. A `RunConfig(model=...)` override replaces the copy's model; wrap it to keep its errors exact:

```python
from launchdarkly_ai_openai_agents import wrap_model, wrap_model_provider

RunConfig(model="gpt-5", model_provider=wrap_model_provider(my_provider))
RunConfig(model=wrap_model(my_model))
```

Graphs: `to_openai_agents(definition, {"agents": {"triage": triage_agent}, "linked_variations": {"triage": "code"}})` builds those nodes from your agents, with the graph's edges as their handoffs. Offline evaluations: `create_openai_agents_handler(agent=python_bot)` runs each row on a copy of your agent with the row's config applied by the same mapping.

## How It Works

- Uses the system prompt and tools defined in your LaunchDarkly flag config.
- Template placeholders (`{{variable}}`) in the prompt are substituted using `variables` before the call.
- The OpenAI Agents SDK manages the full agentic loop — tool dispatch, re-prompting, and termination — automatically.
- Emits an OTel span and LaunchDarkly telemetry for every call.

## Choosing Between `openai-agents` and `openai-messages`

| | `openai-agents` | `openai-messages` |
|---|---|---|
| Underlying SDK | `openai-agents` | `openai` (Responses API) |
| Tool loop | Managed by Agents SDK | Executed and fed back manually |
| Complexity | Lower (SDK manages loop) | More explicit control |

## Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key (read automatically by the OpenAI SDK) |
| `LD_SDK_KEY` | LaunchDarkly server-side SDK key |
| `LD_SERVICE_NAME` | OTel `service.name` resource attribute (default: `python-sdk`) |
| `LD_ENVIRONMENT` | `deployment.environment` attribute attached to telemetry |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP endpoint override (default: LaunchDarkly Observability backend) |
