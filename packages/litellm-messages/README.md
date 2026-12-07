# `launchdarkly-ai-litellm-messages`

**Experimental.** This package stays on 0.x until the Python and JavaScript LiteLLM integrations match.

Provider-agnostic LaunchDarkly AI Config handler backed by LiteLLM's in-process
`acompletion` API.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-litellm-messages
```

Python uses LiteLLM in-process; no proxy endpoint is required. Set the provider
credentials required by the models in your AI Config, such as
`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Standard LiteLLM configuration,
gateways, and model aliases are supported.

To route every call through a specific endpoint or key instead (for example a
LiteLLM proxy), pass `base_url` / `api_key` to `create_litellm_messages_handler`.
These come from your code, never from the AI Config's `model.parameters` — an
AI Config variation cannot redirect the request.

## Usage

```python
from launchdarkly_ai_litellm_messages import create_litellm_messages_handler
from launchdarkly_ai_server import config

result = await config(
    key="assistant",
    handler=create_litellm_messages_handler(),
).invoke("Hello", {"kind": "user", "key": "user-123"})
```

The evaluated AI Config model name is passed directly to LiteLLM, so standard
LiteLLM model prefixes, gateways, and aliases are supported. The one rewrite is
for Bedrock: a `bedrock/...` name, or a bare name when the provider is Bedrock,
gets `model.region` (`us`, `global`, ...) prepended to the model id as its
cross-region inference-profile prefix, unless the id already has one. A name
containing an ARN is sent as configured. Tool calls,
structured output, multimodal history, and streaming are supported without
constructing a provider-native client.

Because this is a wildcard messages handler, do not register it together with
another `["*", "messages"]` handler such as LangChain in the same registry.

## Cost optimization

Installing this package adds the `ld-ai` command. It runs an AI Config
variation on cheaper Bedrock models against a hosted dataset and recommends one
that holds quality:

```bash
ld-ai cost-optimize --config assistant --variation base --dataset support-qa \
  [--models Bedrock.amazon.nova-lite-v1:0,...] [--max-candidates 5] \
  [--tolerance 0.02] [--region us-east-1] [--aws-profile dev] [--no-browser]
```

It prints a table, a `Recommended: ...` line (or `No cheaper model passed.`),
and the URL of this sweep's cost comparison page as the last line. The URL opens in a browser only when
stdout is a terminal, `CI` is unset and `--no-browser` is absent.

Environment: `LD_PROJECT_KEY`, `LD_API_TOKEN` and `LD_SDK_KEY` (plus
`LD_API_BASE_URI`, `LD_UI_BASE_URI` for non-default hosts). `--region` defaults
to `AWS_REGION`.

Bedrock credentials come from `AWS_BEARER_TOKEN_BEDROCK`, or `AWS_PROFILE` /
`--aws-profile` (with `AWS_REGION`), or `AWS_ACCESS_KEY_ID`. If none is set and
stdin is a terminal, the command prompts for a Bedrock API key and keeps it only
in that process's environment. There is deliberately no key flag.

Exit codes: `0` a cheaper acceptable model was recommended; `1` none was
(including no candidates); `2` preflight failure (cost optimization not
enabled, missing LaunchDarkly or Bedrock credentials), with one line on stderr.
