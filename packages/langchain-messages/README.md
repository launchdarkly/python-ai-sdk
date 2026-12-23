# `launchdarkly-ai-langchain-messages`

LangChain handler for `launchdarkly-ai-server` using **LangChain chat models** (`langchain-core`). Works with any `BaseChatModel` — defaults to `ChatOpenAI`. Runs a manual tool-call loop using LangChain's `bind_tools` API.

**`provides_for`:** `['*', 'messages']` — matches any flag variation where `meta.mode` is `"messages"` and no more-specific handler is registered. LangChain is a framework adapter, not a provider: it routes through `langchain-anthropic`, `langchain-openai`, and others at runtime based on `config.provider.name`. Use `'*'` so that flags configured with `provider.name = "Anthropic"` or `"OpenAI"` are automatically handled without requiring a separate native handler.

Pass `providers=["Bedrock"]` to `create_langchain_messages_handler` (and to `langchain_messages`) to accept only those `config.provider.name` values. Names must match the config exactly. Several scoped handlers can be registered together; the shortest list that contains the name wins. Omit `providers` to keep matching every provider.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-langchain-messages
```

The default model is `ChatOpenAI`, so set `OPENAI_API_KEY` unless you pass a custom `BaseChatModel`.

`langchain-openai` is a dependency, so the default model works with the install above. For AI configs whose provider is Anthropic, Bedrock, or Gemini, install the matching extra:

```bash
pip install "launchdarkly-ai-langchain-messages[anthropic]"  # langchain-anthropic (1.7.9 or later)
pip install "launchdarkly-ai-langchain-messages[aws]"        # langchain-aws (Bedrock)
pip install "launchdarkly-ai-langchain-messages[google]"     # langchain-google-genai (Gemini)
```

Without a model passed in, the handler builds one from the lowercased `provider.name`: `anthropic` builds `ChatAnthropic`, `bedrock` builds `ChatBedrockConverse`, `gemini` builds `ChatGoogleGenerativeAI`, and anything else builds `ChatOpenAI`.

## Usage

### With the default model (`ChatOpenAI`)

```python
import asyncio
from launchdarkly_ai_server import config, shutdown
from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

async def main():
    result = await config(
        key="my-ai-config-flag",
        handler=create_langchain_messages_handler(),
    ).invoke("What is feature flagging?", {"kind": "user", "key": "user-123"})

    print(result.response)
    await shutdown()

asyncio.run(main())
```

### With a custom `BaseChatModel`

```python
from langchain_anthropic import ChatAnthropic
from launchdarkly_ai_langchain_messages import create_langchain_messages_handler

handler = create_langchain_messages_handler(ChatAnthropic(model="claude-opus-4-5"))
```

A constructed instance cannot see flag parameters. Pass a function instead if the model should
be built after evaluation:

```python
handler = create_langchain_messages_handler(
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
from launchdarkly_ai_langchain_messages import langchain_messages

async def main():
    user_input = "What is feature flagging?"
    result = await langchain_messages(
        user_input,
        {"kind": "user", "key": "user-123"},
        {"key": "my-ai-config-flag"},
        variables={"user_input": user_input},
    )
    print(result.response)

asyncio.run(main())
```

## How It Works

- Uses the system prompt and conversation history defined in your LaunchDarkly flag config.
- Template placeholders (`{{variable}}`) in the prompt are substituted using `variables` before the call.
- If tools are defined in the flag config, binds them to the model and executes them as requested, feeding results back until the model produces a final response.
- When the handler builds the model itself (you pass neither a `BaseChatModel` nor a model factory), only the `model.parameters` keys on that provider's forwarded list in `handler.py` reach the model. Any other key is dropped with no error or warning. That includes `store`, `prompt_cache_retention` and `prompt_cache_options`, and for `ChatAnthropic` also `container`, `reasoning_effort` (set `effort` instead) and `user_profile_id`. A model you build yourself gets whatever you pass it, and a model factory you pass gets the full, unfiltered `model.parameters`. To retain requests, set caching on the OpenAI client or account.
- When the provider is Bedrock, `model.region` (`us`, `global`, ...) is prepended to the model id as its cross-region inference-profile prefix: `anthropic.claude-x` with region `us` becomes `us.anthropic.claude-x`. An id that already has a prefix, an ARN, or a config without a region is sent as configured. The default chat model and a model factory (`llm` as a function) get the rewritten name; a model instance you pass is used as built.
- Emits an OTel span and LaunchDarkly telemetry for every call.

## Choosing Between `langchain-agents` and `langchain-messages`

| | `langchain-agents` | `langchain-messages` |
|---|---|---|
| Orchestration | LangGraph `StateGraph` | Manual tool loop |
| Reasoning style | ReAct (reason + act cycles) | Single invoke per tool round-trip |
| Best for | Complex multi-step reasoning | Straightforward tool calls |

## Retries

`create_langchain_messages_handler(max_retries=...)` sets how many times the default chat model (`ChatOpenAI`, `ChatAnthropic`, `ChatBedrockConverse` or `ChatGoogleGenerativeAI`) retries a failed request before the error reaches the handler. `None`, the default, keeps that class's own default. It cannot be combined with `llm`, because the handler does not build that model: set `max_retries` on your model instead. A negative or non-integer value raises when the handler is built.

## Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Required when using the default `ChatOpenAI` model |
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | Required for `provider.name = Gemini` when the handler builds the default `ChatGoogleGenerativeAI` model |
| `LD_SDK_KEY` | LaunchDarkly server-side SDK key |
| `LD_SERVICE_NAME` | OTel `service.name` resource attribute (default: `python-sdk`) |
| `LD_ENVIRONMENT` | `deployment.environment` attribute attached to telemetry |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP endpoint override (default: LaunchDarkly Observability backend) |
