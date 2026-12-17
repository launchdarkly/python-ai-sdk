# Agent Guide — Vercel Agents

This Tier 1 package provides the wildcard `("*", "agent")` handler.

- Default models use a mapped Gateway `creator/model` id. Preserve
  slash-qualified ids, map `xAI` to `spacexai`, and split recognized LD dotted
  creator prefixes once. Injected models are the only Gateway opt-out.
- Bedrock `model.region` on a Gateway model (`us`, `eu`, `au`, `jp`) goes out as
  `providerOptions.gateway.inferenceRegion` for `bedrock` only, via `extra_body`;
  none or `global` sends nothing, any other value raises `ValueError`.
  `model_id.py` owns this and the Bedrock id mapping.
- `handler.py` constructs the native `ai.Agent` and maps models, messages,
  `AgentTool`/`Tool`/`ToolSpec`, request parameters, streams, usage, and spans.
- `graph.py` pre-wires exactly one Vercel handler into the core graph API.
- `native_graph.py` creates one native agent per node. Handoff tools only select
  a target; execution follows the selected target after the current run ends.
- Root caller history is never replayed into child nodes.
- Native graph spans end in `finally`, including `CancelledError`.
- Runtime calls are always async context-managed and never enable duplicate
  runtime telemetry.
