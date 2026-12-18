# `launchdarkly-ai-langchain-agents`

LangChain handler for `launchdarkly-ai-server` using **LangGraph's `StateGraph`** (`langgraph`). Delegates the full agentic loop to the LangGraph ReAct agent. Works with any `BaseChatModel`, and builds one from the config's provider when you don't pass one.

**`provides_for`:** `['*', 'agent']` — matches any flag variation where `meta.mode` is `"agent"` and no more-specific handler is registered. LangChain is a framework adapter, not a provider: it routes through `langchain-anthropic`, `langchain-openai`, and others at runtime based on `config.provider.name`. Use `'*'` so that flags configured with `provider.name = "Anthropic"` or `"OpenAI"` are automatically handled without requiring a separate native handler.

Pass `providers=["Bedrock"]` to `create_langchain_agents_handler`, `langchain_agents`, or `langchain_graph` to accept only those `config.provider.name` values. Names must match the config exactly. `langchain_graph` forwards `providers` to the handler and not to `graph()`. Several scoped handlers can be registered together; the shortest list that contains the name wins. Omit `providers` to keep matching every provider.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-langchain-agents
```

Without a custom `BaseChatModel`, set the API key for the config's provider, such as `OPENAI_API_KEY` for OpenAI.

For AI configs whose provider is Anthropic, Bedrock, or Gemini, install the matching extra:

```bash
pip install "launchdarkly-ai-langchain-agents[anthropic]"  # langchain-anthropic (1.7.9 or later)
pip install "launchdarkly-ai-langchain-agents[aws]"        # langchain-aws (Bedrock)
pip install "launchdarkly-ai-langchain-agents[google]"     # langchain-google-genai (Gemini)
```

Without a model passed in, the handler builds one from the lowercased `provider.name`: `anthropic` builds `ChatAnthropic`, `bedrock` builds `ChatBedrockConverse`, `gemini` builds `ChatGoogleGenerativeAI`, and anything else builds `ChatOpenAI`.

## Usage

### With the default model

```python
import asyncio
from launchdarkly_ai_server import config, shutdown
from launchdarkly_ai_langchain_agents import create_langchain_agents_handler

async def main():
    result = await config(
        key="my-ai-config-flag",
        handler=create_langchain_agents_handler(),
        tool_handlers={"search": lambda q: "..."},
    ).invoke(
        "Research and summarize feature flagging best practices",
        {"kind": "user", "key": "user-123"},
    )

    print(result.response)
    await shutdown()

asyncio.run(main())
```

Tool handlers may be sync or async. Sync handlers run on the event-loop thread, so
blocking I/O stalls the agent. Keep graph `__handoff_*` handlers synchronous: routing
records the selected edge on the call itself, and moving them onto `asyncio.to_thread`
would break that.

### With a custom `BaseChatModel`

```python
from langchain_anthropic import ChatAnthropic
from launchdarkly_ai_langchain_agents import create_langchain_agents_handler

handler = create_langchain_agents_handler(ChatAnthropic(model="claude-opus-4-5"))
```

A constructed instance cannot see flag parameters. Pass a function instead if the model should
be built after evaluation:

```python
handler = create_langchain_agents_handler(
    lambda config: ChatAnthropic(
        **{
            **(config["model"].get("parameters") or {}),
            "model": config["model"]["name"],
        }
    )
)
```

### Convenience wrapper

```python
import asyncio
from launchdarkly_ai_langchain_agents import langchain_agents

async def main():
    user_input = "Research feature flagging best practices"
    result = await langchain_agents(
        user_input,
        {"kind": "user", "key": "user-123"},
        {"key": "my-ai-config-flag"},
        variables={"user_input": user_input},
    )
    print(result.response)

asyncio.run(main())
```

### Agent graphs — `langchain_graph()`

Runs a LaunchDarkly agent graph with the LangChain agent handler pre-bound. Equivalent to calling the base `graph()` with `handlers=[create_langchain_agents_handler()]`. See the [core client docs](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md#graphkey-options) for the full `graph()` API.

```python
import asyncio
from launchdarkly_ai_langchain_agents import langchain_graph

async def main():
    result = await langchain_graph("support-graph").invoke(
        "I was double charged",
        {"kind": "user", "key": "user-123"},
    )
    print(result["response"])

asyncio.run(main())
```

### Native graph adapter — `to_lang_graph()`

Converts a `resolve_graph()` result into a framework-native LangGraph `StateGraph`. Pre-order traversal (root → leaves) builds a compiled `StateGraph`. Single-child edges become direct edges after a tool loop; multi-child edges use `Command`-returning handoff tools, and only the first hand-off in a model turn routes, so the model picks exactly one target.

Without a `model_factory`, each node gets the same model the handler builds for that node's config, chosen by its `provider.name`, so one graph can mix providers. A node's provider needs its extra installed, as in [Installation](#installation).

If a node fails, is cancelled, or the caller stops reading the run, that node reports the failure and the tokens it had already spent under its own run id. Nodes that already finished keep their success, and the graph run sends `$ld:ai:graph:invocation_failure` once, even for a cancellation.

```python
import asyncio
from launchdarkly_ai_server import resolve_graph
from launchdarkly_ai_langchain_agents import to_lang_graph

async def main():
    ctx = {"kind": "user", "key": "user-123"}
    result = await to_lang_graph(
        resolve_graph("support-graph", context=ctx),
        {
            "tool_handlers": registry.tools,
            "context": ctx,
            # optional: supply your own model per node
            "model_factory": lambda node: ChatOpenAI(model=node.config["model"]["name"]),
        },
    ).invoke("I was double charged")
    print(result["response"])

asyncio.run(main())
```

### Code-defined prompts — `resolve_langchain_prompt()`

A compiled agent's system prompt cannot change after `create_agent`, so this returns the pieces you pass to it, and callbacks for the run.

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from launchdarkly_ai_langchain_agents import resolve_langchain_prompt

resolved = await resolve_langchain_prompt(
    SYSTEM_PROMPT, model=ChatOpenAI(model="gpt-5-mini"), key="helper", context=user, linked_variation="code"
)
agent = create_agent(resolved.model, tools, system_prompt=resolved.prompt)
result = await agent.ainvoke({"messages": [("user", question)]}, config={"callbacks": resolved.callbacks})
```

`LangChainResolvedPrompt` has `prompt`, `model`, `callbacks`, `source` and `variation_key`. On the linked variation you get your prompt and model back, unless LaunchDarkly owns it (`_ldMeta.managedInCode` is `false`, as after `ldcli sync prompts detach`), in which case it is treated as another variation. On another variation you get its prompt and a chat model built from its provider, model and parameters, as the handler builds one; a provider with no installed integration means your values run instead. The variation's tools are not applied, because you bind your own. Each root run that gets the callbacks is one AI run, and a failure is tracked exactly. On `fallback`, `callbacks` is empty.

## How It Works

- Uses the system prompt and conversation history defined in your LaunchDarkly flag config.
- Template placeholders (`{{variable}}`) in the prompt are substituted using `variables` before the call.
- The LangGraph ReAct agent manages the full reasoning and tool-call loop autonomously — reasoning through steps, calling tools, and deciding when to stop.
- When the handler builds the model itself (you pass neither a `BaseChatModel` nor a model factory), only the `model.parameters` keys on that provider's forwarded list in `handler.py` reach the model. Any other key is dropped with no error or warning. That includes `store`, `prompt_cache_retention` and `prompt_cache_options`, and for `ChatAnthropic` also `container`, `reasoning_effort` (set `effort` instead) and `user_profile_id`. A model you build yourself gets whatever you pass it, and a model factory you pass gets the full, unfiltered `model.parameters`. To retain requests, set caching on the OpenAI client or account.
- When the provider is Bedrock, `model.region` (`us`, `global`, ...) is prepended to the model id as its cross-region inference-profile prefix: `anthropic.claude-x` with region `us` becomes `us.anthropic.claude-x`. An id that already has a prefix, an ARN, or a config without a region is sent as configured. The default chat model and a model factory (`llm` as a function) get the rewritten name; a model instance you pass is used as built.
- Emits an OTel span and LaunchDarkly telemetry for every call.

## Choosing Between `langchain-agents` and `langchain-messages`

| | `langchain-agents` | `langchain-messages` |
|---|---|---|
| Orchestration | LangGraph `StateGraph` | Manual tool loop |
| Reasoning style | ReAct (reason + act cycles) | Single invoke per tool round-trip |
| Best for | Complex multi-step reasoning | Straightforward tool calls |

## Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Required when the handler builds the default `ChatOpenAI` model, for OpenAI and unrecognised providers |
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | Required for `provider.name = Gemini` when the handler builds the default `ChatGoogleGenerativeAI` model |
| `LD_SDK_KEY` | LaunchDarkly server-side SDK key |
| `LD_SERVICE_NAME` | OTel `service.name` resource attribute (default: `python-sdk`) |
| `LD_ENVIRONMENT` | `deployment.environment` attribute attached to telemetry |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP endpoint override (default: LaunchDarkly Observability backend) |
