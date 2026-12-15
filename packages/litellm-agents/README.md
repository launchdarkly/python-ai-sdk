# `launchdarkly-ai-litellm-agents`

Provider-agnostic LaunchDarkly AI Config and graph handlers built on the OpenAI
Agents SDK's `LitellmModel`.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-litellm-agents
```

Needs `openai-agents` 0.18.1 or later. pip installs a matching version.

Python uses LiteLLM in-process; no proxy endpoint is required. Set the provider
credentials required by the models in your AI Config, such as
`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Standard LiteLLM configuration,
gateways, and model aliases are supported.

## Usage

```python
from launchdarkly_ai_litellm_agents import create_litellm_agents_handler
from launchdarkly_ai_server import config

result = await config(
    key="assistant",
    handler=create_litellm_agents_handler(),
).invoke("Hello", {"kind": "user", "key": "user-123"})
```

Each evaluated config model is authoritative and creates its own `LitellmModel`.
The one rewrite is for Bedrock: a `bedrock/...` name, or a bare name when the
provider is Bedrock, gets `model.region` (`us`, `global`, ...) prepended to the
model id as its cross-region inference-profile prefix, unless the id already has
one.
The package supports callable tools, structured output, streaming, the
`litellm_graph` convenience wrapper, and `to_litellm_agents` for native Agents
SDK handoffs. A graph node that fails, is cancelled, or is abandoned reports the
failure and the tokens it had spent under its own run id, and the graph run sends
`$ld:ai:graph:invocation_failure` once, even for a cancellation.

Because this is a wildcard agent handler, do not register it together with
another `["*", "agent"]` handler such as LangChain in the same registry.
