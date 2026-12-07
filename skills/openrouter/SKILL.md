---
name: openrouter
description: >-
  Delegate work to OpenRouter models with the exact same native Antigravity
  subagent UX (`invoke_subagent` with `TypeName: "openrouter"` or
  `"openrouter-research"`, `Workspace: "inherit"|"share"|"branch"`, and
  `send_message` follow-ups), plus live model discovery, Decisions/Batch/media
  tools (`openrouter_openrouter`), and real-time cost/token telemetry
  (`openrouter_agents`).
---

# OpenRouter Native Subagent & Model Skill (v1.3)

## 1. Native Subagent Experience (1:1 Parity with Gemini Subagents)

Whenever delegating coding, refactoring, testing, or research tasks to OpenRouter models, **always prefer Antigravity's native `invoke_subagent` + `send_message` tools** with the bundled custom subagents:

- **`TypeName: "openrouter"`** — Full read/write/shell engineering subagent (equivalent to `self`).
- **`TypeName: "openrouter-research"`** — Strictly read-only codebase researcher, reviewer, or council critic (equivalent to `research`).

### Single or Parallel Native Subagent Invocation
Launch 1 or many in parallel in a single turn (using `Workspace: "inherit"` for disjoint file slices, or `Workspace: "share"` / `"branch"` when slices touch overlapping files), then stop calling tools and wait for Antigravity's automatic wakeup:

```json
{
  "TypeName": "openrouter",
  "Role": "Auth Token Refresh (DeepSeek V4.1 Flash)",
  "Workspace": "share",
  "Prompt": "Model: deepseek/deepseek-v4.1-flash-1017\nVerify: npx vitest run src/auth.test.ts\nReasoning: medium\n\nImplement refresh-token rotation in src/auth.ts and unit tests in src/auth.test.ts."
}
```

### Multi-Turn Follow-Ups (`send_message` or Direct User Chat)
- Call `send_message(Recipient="<subagent-conversation-id>", Message="Also add rate-limit retry handling and re-run tests.")`—or let the user type directly into the subagent's Side Panel chat box!
- `or-agent --from-agy-subagent` automatically binds `$ANTIGRAVITY_CONVERSATION_ID` to its saved OpenRouter checkpoint (`conv_sessions/<id>.json`), resuming with **100% retained multi-turn memory and zero cold-start file re-reading**.

### Supported Prompt Header Directives (All Optional)
- `Model: <author/slug or natural name>` — e.g. `deepseek/deepseek-v4.1-flash-1017`, `deepseek flash latest`, `openai/gpt-6-luna`, `anthropic/claude-opus-5.5`, `moonshotai/kimi-k3.1-pro`, `z-ai/glm-5.3` (defaults to `deepseek/deepseek-v4.1-flash-1017`; change default anytime with `or-agent --set-default-model <slug>`).
- `Verify: <shell command>` — Deterministic exit gate enforced automatically before the subagent finishes.
- `Reasoning: <low|medium|high|xhigh|max|minimal|none>`
- `Max-Turns: <int>` — Default `35` (`+25` on each follow-up `send_message`).

---

## 2. Dynamic Workflows (`/run-workflow`)

Inside `run_workflow` Python scripts, pass `openrouter` or `openrouter-research` as the agent type so massive staged pipelines run natively across OpenRouter models with full Antigravity UI integration.

---

## 3. Catalog, Quick Prompts, Council Comparisons & Media

- **Discover live models / prices / rankings**: Read `<appDataDir>/mcp/openrouter_openrouter/list-models.json` and call `list-models` (`{"request": {"q": "...", "sort": "intelligence-high-to-low", "limit": 15}}`), `list-daily-model-rankings`, or `list-benchmarks`.
- **1-turn quick prompt or `:online` web search**: MCP `openrouter_openrouter` → `send-message`.
- **Multi-model side-by-side comparison / strict JSON schema**: `or-task -m modelA -m modelB -f file.py -p "..."`.
- **Typed Decisions / Batch / Multimodal**: `send-decision`, `send-batch` + `get-batch`, `generate-image`, `generate-video` + `get-video` (poll via `schedule`, never `sleep`), `generate-speech`, `transcribe-audio`.
- **Cost & KV-Cache Dashboard**: Open **OpenRouter Agents** in the Left Sidebar or Right Side Pane (`openrouter_monitor`) to view live token counts, sticky provider KV-cache hits, and exact USD spend across all native `openrouter` subagents.
