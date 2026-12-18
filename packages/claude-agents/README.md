# `launchdarkly-ai-claude-agents`

Anthropic Claude handler for `launchdarkly-ai-server` using the **Claude Agent SDK** (`claude-agent-sdk`). Runs an agentic query loop with native MCP tool support.

**`provides_for`:** `['Anthropic', 'agent']` — matches flag variations where `provider.name` is `"Anthropic"` and `meta.mode` is `"agent"`.

## Installation

```bash
pip install "launchdarkly-ai-server[ld]" launchdarkly-ai-claude-agents
```

Set `ANTHROPIC_API_KEY` in your environment (the Anthropic SDK reads it automatically).

## Usage

### With `config()`

```python
import asyncio
from launchdarkly_ai_server import config, shutdown
from launchdarkly_ai_claude_agents import create_claude_agents_handler

async def main():
    result = await config(
        key="my-ai-config-flag",
        handler=create_claude_agents_handler(),
        tool_handlers={"search": lambda q: "..."},
    ).invoke("What is feature flagging?", {"kind": "user", "key": "user-123"})

    print(result.response)
    await shutdown()

asyncio.run(main())
```

### Handler options

`create_claude_agents_handler()` takes keyword arguments:

| Option | Default | Description |
|---|---|---|
| `capture_content` | `None` | Put prompts, model output, and tool arguments and results on the emitted spans. `None` follows `configure()`, which is on by default. An explicit `False` leaves them off. |
| `cwd` | the process's working directory | Working directory for the Claude Code process the Agent SDK starts. A `str` or path-like. |
| `setting_sources` | `[]` (none) | Which Claude Code settings sources to load: `"user"` (`~/.claude/settings.json`), `"project"` (`.claude/settings.json`, and `CLAUDE.md`), `"local"` (`.claude/settings.local.json`). |

These configure the host process, not the model, so only your application can set them. A flag's model parameters can't set or override either one. `claude_agents()`, `claude_graph()` and `to_claude_agents()` take `cwd` and `setting_sources` too, with the same defaults.

> **A run loads none of the host's Claude Code settings unless you opt in.** The Claude Agent SDK's own default loads the user, project and local settings of the machine it runs on, including their plugins, skills, hooks, permission rules and `CLAUDE.md`. This handler sends `setting_sources=[]` instead, so an agent runs from its LaunchDarkly config alone. To load host settings, name the sources:
>
> ```python
> create_claude_agents_handler(setting_sources=["user", "project", "local"])
> ```
>
> The Agent SDK still reads the managed-settings policy tier (managed settings files and MDM) whatever you pass.

#### Migrating from a version that loaded host settings

Earlier versions left `setting_sources` unset, so the Agent SDK loaded every settings source on the host. A run now loads none of them. Anything a deployment configured through those files stops applying, including:

- plugins, skills, hooks, permission rules and `CLAUDE.md`
- the `env` block, for example `ANTHROPIC_BASE_URL`, `CLAUDE_CODE_USE_BEDROCK` or `CLAUDE_CODE_USE_VERTEX`, and proxy variables
- `apiKeyHelper` and `model`

A deployment that reaches Bedrock, Vertex or a gateway through `~/.claude/settings.json` fails to authenticate after the upgrade. To fix it, either set those variables in the process environment, or load the source that holds them:

```python
create_claude_agents_handler(setting_sources=["user"])
claude_agents("my-ai-config-flag", user_input, context, setting_sources=["user"])
claude_graph("support-graph", setting_sources=["user"])
to_claude_agents(
    resolve_graph("support-graph", context=context),
    {"context": context, "setting_sources": ["user"]},
)
```

### Output limit and thinking

- `max_tokens` in the config's model parameters sets the output-token limit for each model request. The Agent SDK has no option for it, so the handler sets `CLAUDE_CODE_MAX_OUTPUT_TOKENS` in the environment of the Claude Code process. Without `max_tokens`, Claude Code uses its own default. A `CLAUDE_CODE_MAX_OUTPUT_TOKENS` in the `env` of a Claude Code settings file, including `~/.claude.json`, wins over `max_tokens`.
- Thinking is off unless the config sets `thinking` or `max_thinking_tokens`. Models that reject disabled thinking, such as `claude-fable-5`, still use their own default. Claude Code lowers a thinking budget to one less than `max_tokens`, so when a config sets both, keep `max_tokens` above the budget.

#### Migrating from a version that used Claude Code's thinking default

Earlier versions passed no thinking setting when the config had none, so Claude Code chose one: adaptive thinking on models that support it, and a 31,999-token budget on others such as `claude-haiku-4-5`. A run now thinks only when its config asks. To keep thinking, set it in the config's model parameters, for example `{"thinking": {"type": "adaptive"}}`.

### Amazon Bedrock

Claude Code reaches Bedrock when `CLAUDE_CODE_USE_BEDROCK=1` is in the process environment, or in a settings source you load. A config cannot set it.

For a config whose provider is Bedrock and whose model is a bare `anthropic.*` id, the handler sends `model.region` as the inference-profile prefix: `anthropic.claude-sonnet-4-5-20250929-v1:0` with region `us` is sent as `us.anthropic.claude-sonnet-4-5-20250929-v1:0`. `to_claude_agents()` graph nodes apply `model.region` the same way. Claude Code sends a bare `anthropic.*` id to Bedrock unchanged. An id that already has a prefix, an ARN, or a config without a region is sent as configured.

An Anthropic-format id such as `claude-sonnet-4-5-20250929`, or an alias such as `sonnet`, is also sent as configured, whatever `model.region` says. Claude Code picks its inference profile itself, from an inference profile it discovers in your account or, without one, from the AWS region or `ANTHROPIC_BEDROCK_REGION_PREFIX`.

The handler is tagged for the `Anthropic` provider, so `config()` needs it re-tagged to run a Bedrock config:

```python
from launchdarkly_ai_server import create_handler

bedrock_handler = create_handler(("Bedrock", "agent"), create_claude_agents_handler())
```

`claude_graph()` already runs every node on its one handler, Bedrock nodes included.

### Convenience wrapper

```python
import asyncio
from launchdarkly_ai_claude_agents import claude_agents

async def main():
    user_input = "What is feature flagging?"
    result = await claude_agents(
        user_input,
        {"kind": "user", "key": "user-123"},
        {"key": "my-ai-config-flag"},
        variables={"user_input": user_input},
    )
    print(result.response)

asyncio.run(main())
```

### Agent graphs — `claude_graph()`

Runs a LaunchDarkly agent graph with the Claude agent handler pre-bound. Equivalent to calling the base `graph()` with `handlers=[create_claude_agents_handler()]`. See the [core client docs](https://github.com/launchdarkly/python-ai-sdk/blob/main/packages/client/README.md#graphkey-options) for the full `graph()` API.

```python
import asyncio
from launchdarkly_ai_claude_agents import claude_graph

async def main():
    result = await claude_graph("support-graph").invoke(
        "I was double charged",
        {"kind": "user", "key": "user-123"},
    )
    print(result["response"])

asyncio.run(main())
```

### Native graph adapter — `to_claude_agents()`

Converts a `resolve_graph()` result into a framework-native Claude sub-agent tree (post-order traversal: leaves → root). Each child node is wrapped as an in-process MCP tool; the root runs a single `query()` with its children accessible as sub-agent tools. No cloud-registered agents required.

If a node fails, is cancelled, or the caller stops reading the run, that node reports the failure and the tokens it had already spent under its own run id. Nodes that already finished keep their success, and the graph run sends `$ld:ai:graph:invocation_failure` once, even for a cancellation.

```python
import asyncio
from launchdarkly_ai_server import resolve_graph
from launchdarkly_ai_claude_agents import to_claude_agents

async def main():
    ctx = {"kind": "user", "key": "user-123"}
    result = await to_claude_agents(
        resolve_graph("support-graph", context=ctx),
        {"tool_handlers": registry.tools, "context": ctx},
    ).invoke("I was double charged")
    print(result["response"])

asyncio.run(main())
```

## Code-defined agents — `resolve_claude_agent_options()`

Keep your `ClaudeAgentOptions` in code and call `query()` or `ClaudeSDKClient` yourself. LaunchDarkly decides per request which variation runs, and tracks each prompt as one run.

```python
from claude_agent_sdk import ClaudeAgentOptions, query
from launchdarkly_ai_claude_agents import resolve_claude_agent_options

code = ClaudeAgentOptions(system_prompt=PROMPT, model="claude-haiku-4-5", allowed_tools=["mcp__tools__search"])
options = await resolve_claude_agent_options(code, key="support-agent", context=user, linked_variation="code")
async for message in query(prompt=question, options=options):
    ...
```

- **The linked variation, code-owned**, returns a copy with your content unchanged.
- **The linked variation, LaunchDarkly-owned** (`_ldMeta.managedInCode` is `false`, as after `ldcli sync prompts detach`), is mapped exactly like another variation. A missing or non-boolean value means code-owned.
- **Another variation** returns a copy with its system prompt (a `preset` prompt keeps the preset and gets the text as `append`), model, run settings, and tool selection. When the variation has `tools`, a key selects a built-in by name and a custom tool on your MCP servers by its short `<tool>` name or its qualified `mcp__<server>__<tool>` name (a short name two servers define selects neither, and is logged once; use the qualified key). The exact own name wins: a key that is a built-in's name, such as `Read`, selects only the built-in, and an MCP tool with that short name, such as `mcp__files__Read`, is selected only by its qualified key (logged once). `allowed_tools` is filtered to the selection (a permission rule such as `Bash(git status:*)` is matched by the tool before the parenthesis: it stays when that tool is selected, and an unselected tool is disallowed by its name, not the rule), keeping a qualified entry on a server whose tools cannot be listed (a stdio server) when its short name is a selected key, and for such a server the `PreToolUse` hook matches each call: a short key allows the call until a second server is known, listed or seen in an earlier call, to define that short name, after which every call to it is denied and the ambiguity logged once (a call made before the second server is seen is allowed), every code tool the variation does not select is added to `disallowed_tools` (`allowed_tools` only pre-approves a tool, so this is what takes it out of the model's tools; checked against bundled Claude Code 2.1.316), and a code `tools` list is filtered the same way. When the code leaves `tools` unset (or a preset), Claude Code would offer its default built-in tools, so `tools` becomes every selected name, including a default built-in you never pre-approved, such as `Task` (Claude Code ignores a name there that is not a built-in). Your MCP servers are kept. When your run may offer skills, `Skill` is added to `tools` (also when `tools` is unset, a preset, or a list that omits it), is never disallowed or denied, and `allowed_tools` and `skills` keep what you set. Skills count as on with `skills="all"`, a non-empty `skills` list, or `Skill` in your tools, and also, with `skills` unset, whenever Claude Code can find skills itself: through the filesystem settings it loads (all of them when `setting_sources` is unset) or through `plugins`. `Skill` is left out only with `skills=[]`, with `setting_sources=[]` and no plugins, or with a `tools` list that leaves it out. Claude Code's `disallowed_tools` does not remove a tool served by an in-process SDK MCP server (`create_sdk_mcp_server`), so the copy's `PreToolUse` hook also denies a call to any tool the variation did not select, with the reason "This tool is not enabled for this configuration." Your own hooks run first, and a deny they return stands.
- **Off, missing, unreachable, invalid, or a provider other than Anthropic or Bedrock** returns your own options, untracked.

The copy's `hooks` are yours with the SDK's matchers appended to each event. A run starts at `UserPromptSubmit` and succeeds at `Stop`. Model turns and usage are read from the session transcript, one `chat` span per Anthropic response. Claude Code may write a run's last turn to the transcript after `Stop`, so when it is not there yet the SDK ends the run in the background once it is, waiting up to 5 seconds (a final turn has been seen to land almost 5 seconds late), and then ends it as a success with the turns it has. A `shutdown()` or process exit during that wait waits for it, so the run still ends as a success with its final turn. Any other end-of-run cleanup that reads the transcript gets at most 2 seconds, after which the run ends with the turns read so far. A turn that ends in an API error fires Claude Code's `StopFailure` hook, which the copy also carries, and the run fails at once with `$ld:ai:generation:error` and `error.type` set to Claude Code's error code, such as `rate_limit`, `authentication_failed` or `server_error`. When the transcript holds `max_turns` responses and every tool call of the last one has settled, Claude Code stops the run, and it fails with `error.type = error_max_turns`. A new prompt on the session ends a run still open: as `cancelled` (with `launchdarkly.run.cancelled = true` on its spans) when the transcript holds Claude Code's interrupt marker, otherwise as `run_unfinished`. Any other run that reaches neither `Stop` nor `StopFailure` is ended as an error (`error.type = run_unfinished`) once `run_timeout_seconds` pass with no hook from it, when the options copy is released, at `shutdown()`, or at process exit. Each of these first reads the turns the run completed from the transcript, so the error carries the run's duration and tokens, the root carries its usage, and an open tool call ends as `tool_error`; at `shutdown()` and at exit this finishes before the client flushes. Each shadow starts its own Claude Code process, so it costs what a run costs.

## Agent Skills

`create_claude_agents_handler()` doesn't give the model a variation's skills. `create_claude_agents_skills_handler()` does. It takes the same options, plus `skills_temp_dir`.

```python
import os
from launchdarkly_ai_server import LaunchDarklySkillStore, config, set_skill_store
from launchdarkly_ai_claude_agents import create_claude_agents_skills_handler

store = LaunchDarklySkillStore(os.environ["LD_SDK_KEY"]).start()
store.wait_for_skills(timeout=10)
set_skill_store(store)

triage = config(
    key="triage-agent",
    handler=create_claude_agents_skills_handler(setting_sources=[]),
)
```

On every invoke and stream it:

1. Writes the variation's `skills` into a new directory under `skills_temp_dir` (default: `tempfile.gettempdir()`), through the store you configured with `set_skill_store`. Pinned versions are honored.
2. Hands that directory to the Claude Agent SDK as a local plugin named `launchdarkly`, enables only those skills (`launchdarkly:<key>`), and turns on the `Skill` tool.
3. Removes the directory when the run ends, whether it succeeded, failed, or a stream was abandoned.

Each run has its own directory, so concurrent runs and different variations never share files, and nothing needs to watch for changes. Detaching a skill from a variation takes effect on the next run.

`setting_sources` behaves as on the core factory and is always sent, `[]` unless you give sources. Without it, `claude-agent-sdk` would load the `user` and `project` settings sources whenever skills are enabled.

**A run whose skills can't be written doesn't start.** The handler raises before the model is called if no store is configured, the store hasn't received its first payload, a skill fails integrity verification, or a pinned version isn't in the store. The error names each skill. A variation with no skills runs exactly as it would with `create_claude_agents_handler()`, and needs no store.

A `Skill` call shows up in traces as an `execute_tool Skill` span.

**Not covered yet:** `claude_agents()`, `claude_graph()` and `to_claude_agents()` use the core handler, so a variation run through them doesn't get its skills.

## How It Works

- Uses the system prompt and conversation history defined in your LaunchDarkly flag config.
- Template placeholders (`{{variable}}`) in the prompt are substituted using `variables` before the call.
- If tools are defined in the flag config, the Claude Agent SDK handles all tool dispatch and the agentic loop automatically — no extra wiring needed.
- Emits an OTel span and LaunchDarkly telemetry for every call.

## Built-in Claude Tools

A run has no Claude Code built-in tools (`Read`, `Bash`, and the rest) unless its config attaches them. Tools you define in the flag config are always available to the model through the handler's MCP server, whatever built-ins are attached.

This package exports `NativeTool` sentinels for Claude Code built-in capabilities. Place them as values in `tool_handlers` to enable the corresponding native Claude tool without writing a handler function:

| Export | Claude SDK tool name |
|---|---|
| `ClaudeBash` | `Bash` |
| `ClaudeRead` | `Read` |
| `ClaudeEdit` | `Edit` |
| `ClaudeWrite` | `Write` |
| `ClaudeGlob` | `Glob` |
| `ClaudeGrep` | `Grep` |
| `ClaudeWebFetch` | `WebFetch` |
| `ClaudeWebSearch` | `WebSearch` |
| `ClaudeTodoWrite` | `TodoWrite` |
| `ClaudeNotebookEdit` | `NotebookEdit` |

```python
from launchdarkly_ai_claude_agents import ClaudeWebSearch, create_claude_agents_handler
from launchdarkly_ai_server import config

result = await config(
    key="my-ai-config-flag",
    tool_handlers={"web-search": ClaudeWebSearch},
    handler=[create_claude_agents_handler()],
).invoke("What are the latest LD release notes?", {"kind": "user", "key": "user-123"})
```

## Environment Variables

| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic API key (read automatically by the Anthropic SDK) |
| `LD_SDK_KEY` | LaunchDarkly server-side SDK key |
| `LD_SERVICE_NAME` | OTel `service.name` resource attribute (default: `python-sdk`) |
| `LD_ENVIRONMENT` | `deployment.environment` attribute attached to telemetry |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP endpoint override (default: LaunchDarkly Observability backend) |
