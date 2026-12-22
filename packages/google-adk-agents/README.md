# `launchdarkly-ai-google-adk-agents`

Google ADK handler for `launchdarkly-ai-server` using [Google ADK](https://google.github.io/adk-docs/) (`google-adk`). It serves any `agent` variation that does not have a more specific provider handler registered. ADK's runner runs your tools and drives the agent loop; the handler adds no second tool loop.

**`provides_for`:** `('*', 'agent')` — a wildcard: it matches agent-mode variations of any provider when no handler for that exact provider is registered.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-google-adk-agents "google-adk>=2.9.2"
```

This package does not declare `google-adk`: release 2.9.2 caps `opentelemetry-sdk<=1.42.1`, so this package does not pull it in; install ADK in your application environment as shown. To run non-Gemini models, install ADK's extras instead: `pip install "google-adk[extensions]>=2.9.2"`.

Requires Python 3.12 or later.

## Authentication

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | Yes (Gemini Developer API) | Gemini API key, read by ADK. Not needed with Vertex or an injected model. |
| `GOOGLE_CLOUD_PROJECT` | Vertex only | Google Cloud project ID. |
| `GOOGLE_CLOUD_LOCATION` | Vertex only | Google Cloud region (for example `us-central1`). |
| `LD_SDK_KEY` | Yes | LaunchDarkly server-side SDK key |
| `LD_SERVICE_NAME` | No | OTel `service.name` resource attribute (default: `python-sdk`) |
| `LD_ENVIRONMENT` | No | `deployment.environment` attribute attached to telemetry |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | No | OTLP endpoint override (default: LaunchDarkly Observability backend) |

The Gemini Developer API is the default. Vertex is an explicit opt-in:
`create_google_adk_agents_handler(use_vertexai=True, project=..., location=...)`. Project and location come from the arguments first, then the environment variables; the factory raises `ValueError` if either is missing. An `api_key` is not used in Vertex mode, and a failed call is not retried on the other transport.

Only `use_vertexai` selects Vertex. On the default path the handler tells ADK not to use Vertex, so `GOOGLE_GENAI_USE_VERTEXAI` in the environment does not move the handler to Vertex.

## Usage

### With `config()`

```python
import asyncio
from launchdarkly_ai_server import config, shutdown
from launchdarkly_ai_google_adk_agents import create_google_adk_agents_handler

async def main():
    result = await config(
        key="my-ai-config-flag",
        handler=create_google_adk_agents_handler(),
        tool_handlers={"get_weather": lambda args: {"city": args["city"], "forecast": "sunny"}},
    ).invoke("What is the weather in Paris?", {"kind": "user", "key": "user-123"})

    print(result.response)
    await shutdown()

asyncio.run(main())
```

### Convenience wrapper

```python
from launchdarkly_ai_google_adk_agents import google_adk_agents

result = await google_adk_agents(key, user_input, context, tool_handlers=tools)
print(result.response)
```

The examples assume the variation defines a tool named `get_weather` (a variation tool is only offered to the model when `tool_handlers` has a handler for it).

### Handler options

`create_google_adk_agents_handler()` takes keyword arguments:

| Option | Default | Description |
|---|---|---|
| `api_key` | environment variable | Gemini API key. Ignored in Vertex mode. |
| `use_vertexai` | `False` | Use Vertex AI instead of the Gemini Developer API. |
| `project` | `GOOGLE_CLOUD_PROJECT` | Vertex project. |
| `location` | `GOOGLE_CLOUD_LOCATION` | Vertex region. |
| `model` | chosen from the variation | An ADK model instance, or a callable that takes the config and returns one. Skips both the Gemini and `LiteLlm` constructors. |
| `capture_content` | `None` | Put prompts, model output, and tool arguments and results on the emitted spans. `None` follows `configure()`, which is on by default. An explicit `False` leaves them off. |

`google_adk_agents()` and `google_adk_graph()` take the same model and credential options.

## Model choice

The handler picks the ADK model from the variation's `provider.name` and `model.name`.

- `google`, `gemini`, `vertex`, `google-genai`, `gcp.gemini` or an empty provider (case-insensitive) run on ADK's `Gemini` model, on Vertex when `use_vertexai` is set.
- Any other provider, or any model name that contains `/`, runs through ADK's own `LiteLlm` adapter (`google.adk.models.lite_llm`, from `google-adk[extensions]`). The model id is `{provider}/{model}` with the provider lower-cased (`OpenAI` becomes `openai/gpt-4o`), unless the configured name already contains a slash. This is ADK's adapter, not the `launchdarkly-ai-litellm-*` packages. Without the extras the run raises `RuntimeError`.
- A `model` option is used for every call and the handler builds neither.

## Tools

ADK's runner executes your tools. Each variation tool that has a handler in `tool_handlers`, under the tool's `name` or its key, becomes an ADK `FunctionTool` with the variation's name, description and JSON Schema parameters. A variation tool with no handler is not offered to the model. Your handler is called with one `dict`, the arguments the model sent. It can be sync or async.

A tool that raises does not stop the run: ADK sends `{"error": "..."}` back to the model, and the tool's span ends ERROR with `error.type` `tool_error`.

Parameter names that are not valid Python identifiers cannot be passed through ADK; ADK drops those arguments.

Provider built-ins: map a tool key to a `NativeTool` whose `tool_name` is the name of an export of `google.adk.tools`. A name that is not an export is skipped; a handler run logs a warning once per tool name per process, and a graph run skips it silently.

Built-ins come in two kinds, and ADK, not this package, runs both. Built-ins that run inside the model (Google Search, for example) only add a setting to the model request, so in a normal run they go through no tool callback and get no `execute_tool` span and no `$ld:ai:tool_call` event. If a model calls one as a function anyway, ADK answers the model with a "tool not found" error, and the callback fires: an `execute_tool` span and a `$ld:ai:tool_call` event are produced (in a graph run, when you pass `context`). Function-style built-ins (`exit_loop`, `load_memory`, `get_user_choice`) go through ADK's function-call path, so they get an `execute_tool` span and send `$ld:ai:tool_call` (in a graph run, when you pass `context`).

## Telemetry

For each call the handler opens an `invoke_agent` span. A graph run instead opens one `launchdarkly.graph` span, with each node's `chat` and `execute_tool` spans under it and no per-node `invoke_agent` span; the graph's `transfer_to_*` tools show up as `execute_tool` spans. An ADK plugin on the runner adds one `chat <model>` child span per model turn and one `execute_tool <name>` child span per tool call, with token usage and finish reason and, unless content capture is off, prompts, completions and tool arguments and results. Tool spans are keyed by ADK's function-call id, so concurrent calls to the same tool keep separate spans.

- ADK's own spans (instrumentation scope `gcp.vertex.agent`: `invocation`, `invoke_agent`, `call_llm`, `generate_content`, `execute_tool`) are turned off while the handler runs, for blocking, streaming and graph runs. A run exports one `chat` span per model turn and one `execute_tool` span per tool call, with no duplicates. There is no option to turn ADK's spans back on for a handler run. Agents you run with ADK yourself, outside the handler, keep their spans.
- The tracer name is `@launchdarkly/ai-google-adk-agents`.
- `gen_ai.system` is `google_adk`. `gen_ai.provider.name` is `gcp.gemini` for an empty provider and for Google, Gemini, Vertex, `google-genai` and `gcp.gemini`, `aws.bedrock` for Bedrock, otherwise the lower-cased provider name.
- The handler adds no spans beyond these kinds. Model turns and tool calls reach LaunchDarkly through the plugin on ADK's runner.

## Token usage

- Input tokens are ADK's prompt tokens plus its tool-use prompt tokens.
- Output tokens are the candidate tokens plus thinking tokens.
- Total is input plus output, not ADK's own total field.

The same numbers are on the run's usage, the `chat` and root spans, a graph's total, and each graph node's `$ld:ai:tokens:*` events.

## Streaming

`config(...).stream(...)` yields text chunks as ADK streams them, then one `done` event whose `response` joins the text of every turn. Stopping the loop early ends the open spans as a cancellation. `outputFormat` is ignored when streaming.

## Model parameters

The variation's `model.parameters` are passed to ADK's `generate_content_config`: `temperature`, `top_p`, `top_k`, `max_output_tokens`, `stop_sequences`, `presence_penalty`, `frequency_penalty` and `seed`. `max_completion_tokens` and `max_tokens` map to `max_output_tokens` (an explicit `max_output_tokens` wins), and `stop` maps to `stop_sequences`. Credentials, endpoints, `http_options`, `safety_settings`, `labels`, tools and structured-output fields are never forwarded.

## outputFormat

On the blocking path, `outputFormat` becomes the agent's `output_schema`, with every property required and `additionalProperties` set to `false` unless the schema says otherwise. Streaming ignores it.

## Errors

When ADK reports a failure as an event with `error_code` or `error_message` (a blocked prompt or an empty reply) instead of raising, the handler raises `AdkErrorEvent` after the run, and the `chat` span ends ERROR. `AdkErrorEvent` is exported from the package. A response whose error code is `CANCELLED` or `canceled`, or whose error message contains "abort" (any case), is a cancellation instead: the `chat` span and the run end as cancelled (`error.type` `cancelled`) and the handler raises `asyncio.CancelledError`.

## Agent graphs

`google_adk_graph()` runs a LaunchDarkly agent graph with this handler pre-bound. It is equivalent to the base `graph()` with `handlers=[create_google_adk_agents_handler()]`. See the [core client docs](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md#graphkey-options) for the full `graph()` API. Pass credentials and model options (`api_key`, `use_vertexai`, `project`, `location`, `model`, `capture_content`) as keyword arguments to `google_adk_graph()`; it forwards them to the handler factory and ignores a `handlers=` argument.

```python
from launchdarkly_ai_google_adk_agents import google_adk_graph

result = await google_adk_graph("support-graph").invoke(
    "I was double charged",
    {"kind": "user", "key": "user-123"},
)
print(result.response)
```

`to_adk_agents()` runs a resolved graph natively: one ADK agent per node, with a `transfer_to_<target>` tool for each outgoing edge (the target name has non-alphanumeric characters replaced by `_`, so a node `billing-agent` gets `transfer_to_billing_agent`). The first transfer call of a node run decides the next node (within one response, the one earliest in the response); later transfers, even in a later model turn of that node, are ignored. `definition` may be the awaitable from `resolve_graph()` or the resolved definition. `opts` takes `tool_handlers`, `context` and the factory's model options (`api_key`, `use_vertexai`, `project`, `location`, `model`, `capture_content`).

```python
from launchdarkly_ai_server import resolve_graph
from launchdarkly_ai_google_adk_agents import to_adk_agents

ctx = {"kind": "user", "key": "user-123"}
tools = {"get_weather": lambda args: {"forecast": "sunny"}}
result = await to_adk_agents(
    resolve_graph("support-graph", context=ctx),
    {"tool_handlers": tools, "context": ctx},
).invoke("I was double charged")
print(result["response"])
```

## How It Works

- Uses the system prompt and conversation history defined in your LaunchDarkly flag config.
- Template placeholders (`{{variable}}`) in the prompt are substituted using `variables` before the call.
- For a handler run: when the variation has no `instructions`, its user and assistant messages are added to the ADK session before the user message; its system text becomes the agent instruction. Runtime `history` is added too, except system turns. A graph run seeds only runtime `history`; each node's instructions come from its own config.
- ADK's runner runs the tool loop; the handler only wires tools in and reports telemetry out.

## Requirements

- Python 3.12 or later.
- `launchdarkly-ai-server` `>=1.3.0,<2`, `opentelemetry-api` `>=1.25`.
- `google-adk` `>=2.9.2`, installed by you (`google-adk[extensions]` for non-Gemini models).
- A Gemini API key, Vertex project and location, or an injected `model`.

## Limitations

- `google-adk` is not installed with this package. Without it the first call raises `RuntimeError` with the install command.
- `outputFormat` is not applied when streaming.
