# antigravity-plugin-openrouter

**Native multi-model OpenRouter subagent runtime and live telemetry cockpit for Antigravity.**
It delegates coding, refactoring, testing, and read-only research to 300+ OpenRouter models (DeepSeek, Claude, GPT, Kimi, GLM, Qwen) through Antigravity's native `invoke_subagent` and `send_message` interfaces, backed by a TypeScript MCP App streaming chain-of-thought reasoning, tool calls, touched files, KV-cache hits, USD spend, and automatic continuation on `finish_reason=length`.

[![CI](https://github.com/MarkLernReBar/antigravity-plugin-openrouter/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/antigravity-plugin-openrouter/actions/workflows/ci.yml)
[![Node 22+](https://img.shields.io/badge/node-22%2B-339933)](package.json)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](skills/openrouter/scripts/or_agent.py)
[![Tests](https://img.shields.io/badge/tests-31%20passing%20(14%20ts%20%2B%2017%20pytest)-2ea44f)](tests/test_openrouter_scripts.py)
[![MCP Apps](https://img.shields.io/badge/protocol-MCP%20Apps-6366f1)](src/mcp-server.ts)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## Why standard approaches break

| Workflow need | Raw API scripts or single-provider IDEs | What antigravity-plugin-openrouter provides |
| --- | --- | --- |
| Multi-model parallel delegation | Wrapper scripts bypass IDE cards, worktrees, and reactive completion wakeups. | Bundled `openrouter` and `openrouter-research` subagents run through native `invoke_subagent` with `inherit`, `share`, or `branch` worktrees and reactive completion. |
| Truncation on hybrid reasoning models | Long responses stop mid-file when `finish_reason=length` fires and exit zero silently. | `or_task.py` detects `finish_reason=length`, anchors on the last 240 characters, auto-continues up to 4 turns, and exits with code 2 if output remains truncated. |
| Multi-turn follow-ups and prompt cache hits | Follow-up runs start cold, lose earlier tool reads, and miss provider KV caches. | `trace_store.py` binds `$ANTIGRAVITY_CONVERSATION_ID` to `<run_id>.messages.json`, pins `stickyProvider`, and compacts old tool payloads after 16 recent messages. |
| Live telemetry during autonomous runs | Background scripts hide reasoning, tool invocations, touched files, and spend until exit. | `openrouter_agents` renders a React MCP App in Antigravity's Left Sidebar (`global`) and Right Side Pane (`aux_pane`) polling run summaries every second with Stop and Resume controls. |
| Workspace isolation and exit checks | Ad-hoc tool loops allow path escapes, leak env tokens, or stop before tests pass. | `or_agent.py` resolves all paths inside the workspace root, strips API keys from child shell env, enforces `--read-only` on research workers, and runs `Verify:` gates before completion. |

## Verify in 30 seconds

Install dependencies, typecheck, build the single-file MCP App UI and Node server, lint and typecheck the Python runtime, run all 31 offline tests (14 TypeScript and 17 Python), and execute the offline demo without API keys:

```sh
npm ci
npm run typecheck
npm run build
npm test
ruff check skills tests examples
mypy skills tests examples --ignore-missing-imports
pytest -v
python3 examples/demo.py
```

Expected output from a clean checkout:

```text
Built dist/app.html (599.7 KiB)
Built dist/mcp-server.mjs
tests 14 | pass 14 | fail 0
All checks passed!
Success: no issues found in 6 source files
17 passed in 0.09s
OpenRouter Plugin Offline Demo
Continuation run: ... | ok=True | continuations=1
Telemetry rollup: prompt=2610 cached=1080 completion=270 reasoning=76 cost=$0.00190
```

## Architecture

```mermaid
flowchart LR
  T["Antigravity Thread"] -->|"invoke_subagent(TypeName='openrouter' | 'openrouter-research')"| B["Subagent Bridge (agents/*.md)"]
  B -->|"--from-agy-subagent"| A["or_agent.py (tool loop + verify gate)"]
  T -->|"CLI / multi-model compare"| K["or_task.py (SSE + auto-continue)"]
  T -->|"Catalog, Decisions, Batch, Media"| RMCP["Remote OpenRouter MCP (openrouter_openrouter)"]
  A -->|"Sticky provider + SSE"| OR["OpenRouter Chat Completions API"]
  K -->|"SSE stream"| OR
  A -->|"Atomic JSON + JSONL + checkpoints"| DATA["~/.gemini/antigravity/plugin_data/openrouter/runs/"]
  K -->|"Atomic JSON + JSONL"| DATA
  DATA -->|"1s poll + Stop/Resume"| LMCP["Local MCP App (openrouter_agents: dist/mcp-server.mjs)"]
  LMCP -->|"dist/app.html"| UI["Antigravity Left Sidebar (global) & Right Side Pane (aux_pane)"]
```

### Components

1. **Remote OpenRouter MCP (`openrouter_openrouter`)**. Connects to `https://mcp.openrouter.ai/mcp` using `OPENROUTER_API_KEY` for live model discovery (`list-models`, `list-daily-model-rankings`, `list-benchmarks`), quick prompts, typed Decisions, Batch API jobs, and media tools.
2. **Local OpenRouter Agents MCP App (`openrouter_agents`)**. Runs `dist/mcp-server.mjs` and serves the bundled React interface in `dist/app.html`. Exposes `openrouter_monitor`, `openrouter_subagent`, `openrouter_fanout`, and `openrouter_runs` along with UI-only polling, stop, resume, and clear actions.
3. **Native Antigravity subagent bridges (`agents/openrouter.md`, `agents/openrouter-research.md`)**. Invokes `$HOME/.gemini/config/plugins/openrouter/bin/or-agent --from-agy-subagent` (adding `--read-only` for research), streams turn progress into the Side Panel tab, and relays the final report via `send_message`.
4. **Python execution runtime (`skills/openrouter/scripts/`)**. Uses only the Python 3.11+ standard library across four modules:
   - `or_agent.py` runs the multi-turn workspace tool loop (`file_outline`, `read_file`, `list_dir`, `search_files`, `write_file`, `edit_file`, `run_command`), sticky provider routing, context compaction, and `Verify:` gates.
   - `or_task.py` runs single-model or concurrent multi-model tasks with SSE streaming, local file/image/PDF attachments, JSON Schema output, and automatic `finish_reason=length` continuation.
   - `model_resolver.py` resolves exact slugs, `:online`/`:nitro`/`:floor`/`:free` suffixes, rolling aliases, and fuzzy natural names against a 15-minute local catalog cache.
   - `trace_store.py` manages atomic run summaries, append-only `.events.jsonl` logs, `.messages.json` checkpoints, and conversation-to-run bindings.

## Install into Antigravity

Clone this repository into your Antigravity plugins directory, build the bundle, and export your OpenRouter key:

```sh
git clone https://github.com/MarkLernReBar/antigravity-plugin-openrouter.git ~/.gemini/config/plugins/openrouter
cd ~/.gemini/config/plugins/openrouter
npm ci && npm run build
export OPENROUTER_API_KEY="your-openrouter-api-key"
```

By default, `or_task.py` reads `OPENROUTER_API_KEY` from the environment. To resolve credentials from AWS Secrets Manager instead, set `OPENROUTER_AWS_SECRET_ID` (and optionally `OPENROUTER_AWS_REGION`, which defaults to `us-east-1`). Set `OPENROUTER_PREFER_ENV=1` to keep the environment variable ahead of AWS Secrets Manager.

## Usage

### Native Antigravity subagents

Delegate work through `invoke_subagent` with `TypeName: "openrouter"` for coding and shell execution or `TypeName: "openrouter-research"` for strictly read-only analysis. Put optional directives at the top of `Prompt`:

```text
Model: deepseek/deepseek-v4.1-flash-1017
Verify: pytest -q tests/test_auth.py
Reasoning: medium
Max-Turns: 35

Implement refresh-token rotation in src/auth.py and cover expiry edge cases in tests/test_auth.py.
```

Send follow-up instructions to the same worker with `send_message(Recipient="<conversation-id>", Message="...")` or by typing in its Side Panel tab. `or-agent` loads the saved checkpoint automatically without re-reading unchanged files.

### Standalone CLI tools

Run a single agentic coding slice or parallel multi-model comparison directly from the shell:

```sh
# Set persistent default model
./bin/or-agent --set-default-model deepseek/deepseek-v4.1-flash-1017

# Run a workspace-scoped coding subagent with a test gate
./bin/or-agent -m deepseek/deepseek-v4.1-flash-1017 --cwd /path/to/repo \
  --allow-shell --verify-cmd "pytest -q" \
  -p "Fix off-by-one pagination in src/api.py"

# Compare two models side by side on the same attached file
./bin/or-task -m deepseek/deepseek-v4.1-flash-1017 -m anthropic/claude-sonnet-4 \
  -f src/api.py -p "Find concurrency bugs and cite exact line numbers."
```

## License

MIT. See [LICENSE](LICENSE).

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 6. Fleet operations, durable kernels, billing, and economics** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| [deepfleet](https://github.com/MarkLernReBar/deepfleet) | Self-hostable mission control for LangChain Deep Agents with Python worker and code eject |
| **antigravity-plugin-openrouter** (this repo) | Native multi-model OpenRouter subagents and live CoT/cost MCP App telemetry |
| [sender-lifecycle-guard](https://github.com/MarkLernReBar/sender-lifecycle-guard) | Pin-first multi-rep sender identity routing and advisory-locked departed-sender freeze and atomic reassignment engine |
| [pg-stripe-credit-guard](https://github.com/MarkLernReBar/pg-stripe-credit-guard) | Monotonic Stripe webhook watermarks, subscription tombstones, and atomic PostgreSQL credit deduction guards in TypeScript and SQL |
| [agent-motion-runtime](https://github.com/MarkLernReBar/agent-motion-runtime) | Motion-routed LangGraph middleware, prose-first gate, and algebraic capability gates |
| [durable-agent-kernel](https://github.com/MarkLernReBar/durable-agent-kernel) | Crash-resumable batch kernel with fencing tokens, canary circuit breakers, and redaction |
| [agent-bandit-policy](https://github.com/MarkLernReBar/agent-bandit-policy) | Stdlib contextual-bandit step selection, early-stop guardrails, and SQLite audit logs |
| [bb-change-gate](https://github.com/MarkLernReBar/bb-change-gate) | Zero-LLM flock SHA-256 cron change gate skipping idle wakes at $0 |
| [survive-cap](https://github.com/MarkLernReBar/survive-cap) | Pure-Python Kaplan-Meier survival curves preventing 2.4x multi-step queue overbooking |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->
