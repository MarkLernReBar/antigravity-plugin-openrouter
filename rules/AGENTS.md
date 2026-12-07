# OpenRouter Plugin Rules

- **Optional OpenRouter Subagents (`openrouter` & `openrouter-research`) — Opt-In Only**:
  - **Do NOT default to OpenRouter subagents.** Default to native Antigravity subagents (`self` / `research`), and ask the user before spawning subagents whether they want native Antigravity or OpenRouter (unless they already specified for the current task/session).
  - **When the user explicitly selects OpenRouter**, delegate via `invoke_subagent` with **`TypeName: "openrouter"`** (write/shell) or **`TypeName: "openrouter-research"`** (read-only) and **`send_message`** for follow-ups.
  - **Default OpenRouter model (when OpenRouter is selected)**: Pin **`Model: deepseek/deepseek-v4.1-flash-1017`** (*DeepSeek Flash Latest* — or the newest DeepSeek Flash model verified via `list-models` if superseded) at the top of the subagent `Prompt`, unless the user asks for another model.
  - This gives the user the **exact same UX as native Gemini subagents**: inline subagent cards in chat, live entries under **Overview → Subagents**, clickable Side Panel subagent tabs with live step-by-step logs, direct user chat inside the subagent tab, native `Workspace: "inherit" | "share" | "branch"` worktrees, and automatic non-blocking wakeup when subagents finish.
  - Format the top of `Prompt` passed to `invoke_subagent` with optional header lines:
    ```text
    Model: deepseek/deepseek-v4.1-flash-1017
    Verify: cd agent && uv run pytest -q tests/test_x.py
    Reasoning: medium

    <your task instructions>
    ```
    (`Model:` accepts either a verified OpenRouter slug from `list-models` or a natural name like `deepseek flash latest`, `kimi k3.1 pro`, `glm 5.3`, or omits it to use the default model.)
  - After calling `invoke_subagent` (single or multiple in parallel) or `send_message`, stop calling tools and let Antigravity wake you reactively when the subagent(s) complete—exactly like `self` and `research` subagents! (If an older conversation started before this plugin was installed does not yet list `openrouter` in `<subagents>`, call `define_subagent(Name="openrouter", EnableWriteTools=True, ...)` once using `~/.gemini/config/plugins/openrouter/agents/openrouter.md`'s body, then `invoke_subagent`.)
- **Two Connected MCP Servers (`openrouter_openrouter` & `openrouter_agents`)**:
  - Inspect schemas in `<appDataDir>/mcp/openrouter_openrouter/` before calling catalog/inference tools (`list-models` and `get-model` wrap inputs inside `{"request": {...}}`).
  - Use `openrouter_openrouter` for live model discovery (`list-models`, `list-daily-model-rankings`, `list-benchmarks`), quick 1-turn prompts (`send-message`), typed judgments (`send-decision`), Batch API (`send-batch`), and media (`generate-image`, `generate-video` + `schedule` timer with `get-video`, `generate-speech`, `transcribe-audio`).
  - Every `openrouter` / `openrouter-research` native subagent also streams token, KV-cache, provider, and USD cost telemetry live to **OpenRouter Agents** in the Left Sidebar / Right Side Pane (`openrouter_monitor`).
