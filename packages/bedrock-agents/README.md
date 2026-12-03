# `launchdarkly-ai-bedrock-agents`

**Experimental.** This package stays on 0.x while the Python and JavaScript Bedrock agents
handlers are brought to parity.

Amazon Bedrock integration for the LaunchDarkly AI SDK using Strands `Agent` and `BedrockModel`.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-bedrock-agents
```

## Usage

```python
from launchdarkly_ai_bedrock_agents import create_bedrock_agents_handler
from launchdarkly_ai_server import config

result = await config(
    key="assistant",
    handler=create_bedrock_agents_handler(region="us-east-1"),
).invoke("Hello", {"kind": "user", "key": "user-123"})
```

The factory also accepts a boto3 `client` or `boto_session`, and `model_options(config)` returns
extra `BedrockModel` options. Handler-critical settings such as `model_id` remain authoritative.
`model.region` is an inference-profile prefix; factory `region` selects the AWS endpoint only.
Injected clients remain owned by the caller.

`bedrock_graph()` pre-wires the handler into LaunchDarkly's generic graph runner.

## Tools and structured output

Each AI Config tool becomes a Strands tool with its description and JSON Schema. Conversation
history is passed through Strands' structured message input rather than flattened into the system
prompt.

When the AI Config sets `outputFormat`, the schema is passed to Strands' structured-output
mechanism if the installed Strands SDK supports it. Otherwise the handler appends the same
best-effort JSON-schema instruction to the system prompt that `launchdarkly-ai-bedrock-messages`
uses. Streaming ignores `outputFormat`.
