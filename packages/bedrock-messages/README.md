# `launchdarkly-ai-bedrock-messages`

**Experimental.** This package stays on 0.x while the Python and JavaScript Bedrock messages
handlers are brought to parity.

Amazon Bedrock Runtime Converse and ConverseStream integration for the LaunchDarkly AI SDK.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-bedrock-messages
```

## Usage

```python
from launchdarkly_ai_bedrock_messages import create_bedrock_messages_handler
from launchdarkly_ai_server import config

result = await config(
    key="assistant",
    handler=create_bedrock_messages_handler(region="us-east-1"),
).invoke("Hello", {"kind": "user", "key": "user-123"})
```

`model.region` is the Bedrock inference-profile prefix (`us`, `eu`, `global`, ...) prepended to the
model id, while the factory `region` selects the AWS endpoint only. When the model name already
carries a cross-region prefix, or is an ARN, it is sent unchanged.

Authentication uses `api_key` (Bedrock bearer token), `AWS_BEARER_TOKEN_BEDROCK`, or the normal AWS
credential chain. A supplied aioboto3 async client or synchronous boto3 client is used as-is and is
never closed by the handler; blocking calls run off the event loop. Without an injected client the
handler uses an aioboto3 client when that package is installed, and otherwise owns a synchronous
boto3 client and calls it off the event loop.

`converse_options(config)` returns extra Converse request fields such as `guardrailConfig`; the
handler's model id, messages, system prompt and tool results stay authoritative. `model.custom` is
never read.

## Tools and structured output

Tool calls run the Converse tool loop, up to ten model turns. Streaming forwards text deltas and
runs tool calls between turns.

When the AI Config sets `outputFormat`, the handler appends a JSON-schema instruction to the system
prompt (best effort). Streaming ignores `outputFormat`.
