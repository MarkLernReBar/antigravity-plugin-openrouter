#!/usr/bin/env node
import { spawn } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  registerAppResource,
  registerAppTool,
  RESOURCE_MIME_TYPE,
} from "@modelcontextprotocol/ext-apps/server";
import { z } from "zod";

const APP_URI = "ui://openrouter/monitor.html";
const ACTIVE_STATUSES = new Set([
  "starting",
  "thinking",
  "streaming",
  "tool_call",
  "continuing",
]);

function parseDataDir(argv: string[]): string {
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if ((a === "--data-dir" || a === "--data_dir") && argv[i + 1]) {
      return resolve(argv[i + 1]!);
    }
    if (a.startsWith("--data-dir=")) return resolve(a.slice("--data-dir=".length));
    if (a.startsWith("--data_dir=")) return resolve(a.slice("--data_dir=".length));
  }
  return join(homedir(), ".gemini", "antigravity", "plugin_data", "openrouter");
}

function pluginRootDir(): string {
  const here = dirname(fileURLToPath(import.meta.url));
  return resolve(here, "..");
}

function readAppHtml(): string {
  const envHtml = process.env.OPENROUTER_APP_HTML;
  const here = dirname(fileURLToPath(import.meta.url));
  for (const candidate of [
    ...(envHtml ? [envHtml] : []),
    join(here, "app.html"),
    join(here, "..", "dist", "app.html"),
  ]) {
    try {
      if (existsSync(candidate)) return readFileSync(candidate, "utf8");
    } catch {
      // continue
    }
  }
  return "<!doctype html><html><body><p>OpenRouter Agents UI not built.</p></body></html>";
}

function isPidAlive(pid: unknown): boolean {
  if (typeof pid !== "number" || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err: any) {
    return err?.code === "EPERM";
  }
}

interface RunRecord {
  runId: string;
  kind: string;
  role: string;
  model: string;
  resolvedModel?: string;
  provider?: string | null;
  stickyProvider?: string | null;
  status: string;
  phaseDetail?: string;
  conversationId?: string | null;
  waveId?: string | null;
  cwd?: string;
  pid?: number | null;
  startedAt: number;
  updatedAt: number;
  completedAt?: number | null;
  elapsedMs: number;
  turn?: number;
  maxTurns?: number;
  continuations?: number;
  compactedBlocks?: number;
  promptTokens: number;
  completionTokens: number;
  reasoningTokens: number;
  cachedTokens?: number;
  totalTokens: number;
  costUsd: number;
  generationIds?: string[];
  finishReason?: string | null;
  verifyCmd?: string | null;
  verifyPassed?: boolean | null;
  verifyOutput?: string | null;
  canResume?: boolean;
  filesAttached?: string[];
  filesTouched?: Array<{ path: string; action: string; ts?: number }>;
  toolCallCount?: number;
  promptPreview?: string;
  liveReasoning?: string;
  liveContent?: string;
  error?: string | null;
}

function reconcileStaleRun(run: RunRecord, filePath: string): RunRecord {
  if (ACTIVE_STATUSES.has(run.status)) {
    const ageMs = Date.now() - (run.updatedAt || run.startedAt || 0);
    if (ageMs > 15_000 && run.pid && !isPidAlive(run.pid)) {
      run.status = "stopped";
      run.completedAt = run.updatedAt || Date.now();
      run.phaseDetail = "Process exited unexpectedly";
      try {
        writeFileSync(filePath, JSON.stringify(run, null, 2) + "\n", "utf8");
      } catch {
        // ignore
      }
    } else if (run.startedAt) {
      run.elapsedMs = Math.max(run.elapsedMs || 0, Date.now() - run.startedAt);
    }
  }
  return run;
}

function listAllRuns(runsDir: string, limit = 120): RunRecord[] {
  mkdirSync(runsDir, { recursive: true });
  const files = readdirSync(runsDir).filter(
    (f) => f.endsWith(".json") && !f.endsWith(".tmp") && !f.endsWith(".messages.json"),
  );
  const items: RunRecord[] = [];
  for (const f of files) {
    const full = join(runsDir, f);
    try {
      const parsed = JSON.parse(readFileSync(full, "utf8")) as RunRecord;
      if (parsed && parsed.runId) {
        parsed.canResume =
          Boolean(parsed.canResume) || existsSync(join(runsDir, `${parsed.runId}.messages.json`));
        items.push(reconcileStaleRun(parsed, full));
      }
    } catch {
      // skip mid-write or invalid json
    }
  }
  items.sort((a, b) => {
    const aActive = ACTIVE_STATUSES.has(a.status) ? 1 : 0;
    const bActive = ACTIVE_STATUSES.has(b.status) ? 1 : 0;
    if (aActive !== bActive) return bActive - aActive;
    return (b.updatedAt || b.startedAt || 0) - (a.updatedAt || a.startedAt || 0);
  });
  return items.slice(0, limit);
}

function toSummary(r: RunRecord) {
  return {
    runId: r.runId,
    kind: r.kind || "task",
    role: r.role || r.model,
    model: r.model,
    resolvedModel: r.resolvedModel || r.model,
    provider: r.provider || null,
    stickyProvider: r.stickyProvider || null,
    status: r.status,
    phaseDetail: r.phaseDetail || "",
    conversationId: r.conversationId || null,
    waveId: r.waveId || null,
    cwd: r.cwd || "",
    pid: r.pid || null,
    startedAt: r.startedAt,
    updatedAt: r.updatedAt,
    completedAt: r.completedAt || null,
    elapsedMs: r.elapsedMs || 0,
    turn: r.turn || 1,
    maxTurns: r.maxTurns || 1,
    continuations: r.continuations || 0,
    compactedBlocks: r.compactedBlocks || 0,
    promptTokens: r.promptTokens || 0,
    cachedTokens: r.cachedTokens || 0,
    completionTokens: r.completionTokens || 0,
    reasoningTokens: r.reasoningTokens || 0,
    costUsd: r.costUsd || 0,
    toolCallCount: r.toolCallCount || 0,
    filesTouchedCount: (r.filesTouched || []).length,
    verifyPassed: r.verifyPassed ?? null,
    canResume: Boolean(r.canResume),
    finishReason: r.finishReason || null,
    error: r.error ? r.error.slice(0, 240) : null,
  };
}

function readRunDetail(runsDir: string, runId: string) {
  const safeId = runId.replace(/[^a-zA-Z0-9._-]/g, "");
  const jsonPath = join(runsDir, `${safeId}.json`);
  if (!existsSync(jsonPath)) return null;
  const parsed = JSON.parse(readFileSync(jsonPath, "utf8")) as RunRecord;
  parsed.canResume =
    Boolean(parsed.canResume) || existsSync(join(runsDir, `${safeId}.messages.json`));
  const run = reconcileStaleRun(parsed, jsonPath);
  const eventsPath = join(runsDir, `${safeId}.events.jsonl`);
  let events: unknown[] = [];
  if (existsSync(eventsPath)) {
    try {
      const lines = readFileSync(eventsPath, "utf8")
        .split("\n")
        .map((l) => l.trim())
        .filter(Boolean);
      events = lines.slice(-220).map((l) => {
        try {
          return JSON.parse(l);
        } catch {
          return { type: "raw", line: l };
        }
      });
    } catch {
      events = [];
    }
  }
  return { run, events };
}

function buildSnapshotPayload(
  runsDir: string,
  opts: { selectedRunId?: string; conversationId?: string } = {},
) {
  const all = listAllRuns(runsDir, 120);
  const filtered = opts.conversationId
    ? all.filter((r) => r.conversationId === opts.conversationId)
    : all;
  const summaries = filtered.map(toSummary);
  const activeCount = all.filter((r) => ACTIVE_STATUSES.has(r.status)).length;
  const totalCostUsd = all.reduce((acc, r) => acc + (r.costUsd || 0), 0);
  const totalTokens = all.reduce(
    (acc, r) => acc + (r.promptTokens || 0) + (r.completionTokens || 0),
    0,
  );
  const totalCachedTokens = all.reduce((acc, r) => acc + (r.cachedTokens || 0), 0);
  const conversations = Array.from(
    new Set(all.map((r) => r.conversationId).filter((x): x is string => Boolean(x))),
  );
  const targetId =
    opts.selectedRunId ||
    summaries.find((s) => ACTIVE_STATUSES.has(s.status))?.runId ||
    summaries[0]?.runId ||
    null;
  const selected = targetId ? readRunDetail(runsDir, targetId) : null;
  return {
    now: Date.now(),
    stats: {
      activeCount,
      totalRuns: all.length,
      totalCostUsd: Number(totalCostUsd.toFixed(6)),
      totalTokens,
      totalCachedTokens,
    },
    conversations,
    filterConversationId: opts.conversationId || null,
    runs: summaries,
    selected,
  };
}

function runPythonCli(
  cliArgs: string[],
  cwd: string,
  env: NodeJS.ProcessEnv,
): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolvePromise) => {
    const child = spawn("python3", cliArgs, { cwd, env });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("close", (code) =>
      resolvePromise({ code: code ?? 1, stdout, stderr }),
    );
  });
}

async function main() {
  const dataDir = parseDataDir(process.argv.slice(2));
  const runsDir = join(dataDir, "runs");
  mkdirSync(runsDir, { recursive: true });
  const rootDir = pluginRootDir();
  const agentScript = join(rootDir, "skills", "openrouter", "scripts", "or_agent.py");

  const server = new McpServer({
    name: "openrouter-agents",
    version: "1.2.0",
  });

  registerAppResource(
    server,
    "OpenRouter Agents Monitor",
    APP_URI,
    {
      mimeType: RESOURCE_MIME_TYPE,
      description: "Live sidebar and side-pane telemetry for OpenRouter subagents and tasks.",
      _meta: { ui: { prefersBorder: false } },
    },
    async () => ({
      contents: [
        {
          uri: APP_URI,
          mimeType: RESOURCE_MIME_TYPE,
          text: readAppHtml(),
        },
      ],
    }),
  );

  registerAppTool(
    server,
    "openrouter_monitor",
    {
      title: "OpenRouter Agents",
      description:
        "Open the live OpenRouter Subagents & Traces monitor in the sidebar or side pane.",
      inputSchema: {
        runId: z.string().optional().describe("Optional run ID to focus immediately"),
        conversationId: z
          .string()
          .optional()
          .describe("Optional Antigravity conversation UUID to filter runs"),
      },
      _meta: {
        ui: { resourceUri: APP_URI },
        "com.google.antigravity/ui": {
          entrypoints: [
            { type: "aux_pane", title: "OpenRouter Agents" },
            { type: "global", title: "OpenRouter Agents" },
          ],
        },
      },
    },
    async (args) => {
      const payload = buildSnapshotPayload(runsDir, {
        selectedRunId: args.runId,
        conversationId: args.conversationId,
      });
      const text =
        `OpenRouter Agents Monitor: ${payload.stats.activeCount} active, ` +
        `${payload.stats.totalRuns} total runs ($${payload.stats.totalCostUsd.toFixed(4)} total spend).`;
      return {
        content: [{ type: "text" as const, text }],
        structuredContent: payload,
      };
    },
  );

  registerAppTool(
    server,
    "openrouter_subagent",
    {
      title: "Run OpenRouter Subagent",
      description:
        "Delegate a coding, refactoring, verification, or analysis slice to an OpenRouter model (or resume a checkpointed runId) with workspace tools, sticky KV-cache routing, context compaction, optional verifyCmd gate, and live sidebar telemetry.",
      inputSchema: {
        model: z
          .string()
          .optional()
          .describe("Verified OpenRouter model slug (required unless resumeRunId is set)"),
        resumeRunId: z
          .string()
          .optional()
          .describe("Existing runId to resume from its saved checkpoint without re-reading files"),
        role: z
          .string()
          .optional()
          .describe("Short role title shown in the sidebar, e.g. 'Slice 4A Brief Builder'"),
        prompt: z
          .string()
          .optional()
          .describe("Task specification (or optional extra guidance when resuming)"),
        cwd: z
          .string()
          .optional()
          .describe("Absolute path to workspace/worktree root for file & test tools"),
        files: z
          .array(z.string())
          .optional()
          .describe("Optional reference file paths to preload into the initial prompt"),
        readOnly: z
          .boolean()
          .optional()
          .describe("Set true for read-only audit/research subagents"),
        allowShell: z
          .boolean()
          .optional()
          .describe("Set true to let the subagent run shell commands (pytest, vitest, tsc)"),
        verifyCmd: z
          .string()
          .optional()
          .describe("Deterministic shell gate (e.g. 'cd agent && uv run pytest -q tests/test_x.py') automatically enforced before completion"),
        maxTurns: z
          .number()
          .int()
          .min(1)
          .max(60)
          .optional()
          .describe("Maximum tool-calling turns (default 35, or +20 when resuming)"),
        reasoningEffort: z
          .enum(["max", "xhigh", "high", "medium", "low", "minimal", "none"])
          .optional()
          .describe("Reasoning effort level"),
        conversationId: z
          .string()
          .optional()
          .describe("Optional calling Antigravity conversation UUID"),
        background: z
          .boolean()
          .optional()
          .describe("If true, launch detached in background and return immediately while streaming in the sidebar"),
      },
      _meta: {
        ui: { resourceUri: APP_URI },
      },
    },
    async (args) => {
      const cliArgs = [agentScript, "--format", "json"];
      if (args.resumeRunId) cliArgs.push("--resume", args.resumeRunId);
      if (args.model) cliArgs.push("--model", args.model);
      if (args.role) cliArgs.push("--role", args.role);
      if (args.prompt) cliArgs.push("--prompt", args.prompt);
      if (args.cwd) cliArgs.push("--cwd", args.cwd);
      for (const f of args.files || []) cliArgs.push("--file", f);
      if (args.readOnly) cliArgs.push("--read-only");
      if (args.allowShell) cliArgs.push("--allow-shell");
      if (args.verifyCmd) cliArgs.push("--verify-cmd", args.verifyCmd);
      if (args.maxTurns) cliArgs.push("--max-turns", String(args.maxTurns));
      if (args.reasoningEffort) cliArgs.push("--reasoning", args.reasoningEffort);
      if (args.conversationId) cliArgs.push("--conversation-id", args.conversationId);

      const env = { ...process.env, OPENROUTER_PLUGIN_DATA: dataDir };
      const workDir = args.cwd || process.cwd();

      if (args.background) {
        const child = spawn("python3", cliArgs, {
          cwd: workDir,
          env,
          detached: true,
          stdio: "ignore",
        });
        child.unref();
        await new Promise((r) => setTimeout(r, 450));
        const payload = buildSnapshotPayload(runsDir, {
          selectedRunId: args.resumeRunId,
          conversationId: args.conversationId,
        });
        return {
          content: [
            {
              type: "text" as const,
              text: `Launched background OpenRouter subagent '${args.role || args.resumeRunId}' (pid ${child.pid}). Live trace streaming in OpenRouter Agents sidebar; check status with openrouter_runs.`,
            },
          ],
          structuredContent: payload,
        };
      }

      const result = await runPythonCli(cliArgs, workDir, env);
      let parsedReport: any = null;
      try {
        parsedReport = JSON.parse(result.stdout);
      } catch {
        // fallback raw text
      }
      const runId = parsedReport?.run_id as string | undefined;
      const payload = buildSnapshotPayload(runsDir, {
        selectedRunId: runId,
        conversationId: args.conversationId,
      });
      const verifyTag =
        parsedReport?.verify_passed != null
          ? `, verify=${parsedReport.verify_passed ? "PASS" : "FAIL"}`
          : "";
      const resumeHint =
        parsedReport && parsedReport.status !== "completed" && parsedReport.can_resume
          ? `\nResume from checkpoint without cold-start: call openrouter_subagent with resumeRunId="${parsedReport.run_id}"`
          : "";
      const textSummary = parsedReport
        ? `Subagent '${parsedReport.role}' (${parsedReport.resolved_model} via ${parsedReport.provider || "router"}) finished with status=${parsedReport.status}${verifyTag} in ${parsedReport.elapsed_s}s (${parsedReport.turns} turns, ${parsedReport.tool_calls} tool calls, $${Number(parsedReport.cost_usd || 0).toFixed(5)}, run_id=${parsedReport.run_id}).${resumeHint}\nFiles touched: ${(parsedReport.files_touched || []).map((f: any) => `${f.action}:${f.path}`).join(", ") || "none"}\n\n${parsedReport.summary || ""}`
        : `Subagent exited with code ${result.code}:\n${result.stdout}\n${result.stderr}`;

      return {
        isError: result.code !== 0,
        content: [{ type: "text" as const, text: textSummary.slice(0, 24000) }],
        structuredContent: payload,
      };
    },
  );

  registerAppTool(
    server,
    "openrouter_fanout",
    {
      title: "Fan Out Parallel OpenRouter Subagents",
      description:
        "Dispatch 2 to 8 independent OpenRouter subagent slices concurrently in a single call (zero bash scripting needed). Each slice gets workspace tools, sticky KV-cache routing, optional verifyCmd gate, and real-time sidebar trace streaming.",
      inputSchema: {
        model: z
          .string()
          .describe("Verified OpenRouter model slug, e.g. deepseek/deepseek-v4.1-flash-1017"),
        cwd: z
          .string()
          .describe("Absolute path to workspace/worktree root shared by the slices"),
        slices: z
          .array(
            z.object({
              role: z.string().describe("Slice title shown in the sidebar"),
              prompt: z.string().describe("Self-contained specification for this slice"),
              files: z.array(z.string()).optional().describe("Optional reference files to preload"),
              verifyCmd: z
                .string()
                .optional()
                .describe("Optional per-slice verification command (e.g. targeted pytest/vitest)"),
              readOnly: z.boolean().optional(),
            }),
          )
          .min(1)
          .max(8)
          .describe("Independent slices to execute concurrently"),
        allowShell: z
          .boolean()
          .optional()
          .describe("Allow subagents to run verification commands (default true)"),
        reasoningEffort: z
          .enum(["max", "xhigh", "high", "medium", "low", "minimal", "none"])
          .optional()
          .describe("Reasoning effort across slices (default medium)"),
        maxTurns: z
          .number()
          .int()
          .min(5)
          .max(60)
          .optional()
          .describe("Max tool turns per slice (default 35)"),
        conversationId: z
          .string()
          .optional()
          .describe("Optional calling Antigravity conversation UUID"),
      },
      _meta: {
        ui: { resourceUri: APP_URI },
      },
    },
    async (args) => {
      const specObj = {
        model: args.model,
        cwd: args.cwd,
        allow_shell: args.allowShell ?? true,
        reasoning: args.reasoningEffort ?? "medium",
        max_turns: args.maxTurns ?? 35,
        conversation_id: args.conversationId,
        slices: args.slices.map((s) => ({
          role: s.role,
          prompt: s.prompt,
          files: s.files || [],
          verify_cmd: s.verifyCmd,
          read_only: s.readOnly ?? false,
        })),
      };
      const specPath = join(
        tmpdir(),
        `or-fanout-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.json`,
      );
      writeFileSync(specPath, JSON.stringify(specObj, null, 2), "utf8");

      const env = { ...process.env, OPENROUTER_PLUGIN_DATA: dataDir };
      const result = await runPythonCli(
        [agentScript, "--parallel-spec", specPath, "--format", "json"],
        args.cwd,
        env,
      );
      rmSync(specPath, { force: true });

      let parsed: any = null;
      try {
        parsed = JSON.parse(result.stdout);
      } catch {
        // fallback
      }
      const payload = buildSnapshotPayload(runsDir, {
        conversationId: args.conversationId,
      });

      if (parsed && Array.isArray(parsed.results)) {
        const lines = parsed.results.map((r: any) => {
          const v =
            r.verify_passed != null ? ` verify=${r.verify_passed ? "PASS" : "FAIL"}` : "";
          const resHint =
            r.status !== "completed" && r.can_resume ? ` [resumable: ${r.run_id}]` : "";
          return `### ${r.role} (${r.status}${v}, ${r.turns} turns, ${r.tool_calls} tools, $${Number(r.cost_usd || 0).toFixed(5)}, run_id=${r.run_id})${resHint}\nFiles: ${(r.files_touched || []).map((f: any) => `${f.action}:${f.path}`).join(", ") || "none"}\n${(r.summary || "").trim()}`;
        });
        return {
          isError: result.code !== 0,
          content: [{ type: "text" as const, text: lines.join("\n\n---\n\n").slice(0, 24000) }],
          structuredContent: payload,
        };
      }
      return {
        isError: result.code !== 0,
        content: [
          {
            type: "text" as const,
            text: `Fan-out exited ${result.code}:\n${result.stdout}\n${result.stderr}`.slice(0, 24000),
          },
        ],
        structuredContent: payload,
      };
    },
  );

  server.tool(
    "openrouter_runs",
    "List active and recent OpenRouter subagents/tasks or inspect a specific runId.",
    {
      runId: z.string().optional().describe("Specific runId to inspect in detail"),
      conversationId: z.string().optional().describe("Filter by conversation UUID"),
      limit: z.number().int().min(1).max(50).optional(),
    },
    async (args) => {
      if (args.runId) {
        const detail = readRunDetail(runsDir, args.runId);
        if (!detail) {
          return {
            isError: true,
            content: [{ type: "text" as const, text: `Run not found: ${args.runId}` }],
          };
        }
        return {
          content: [
            {
              type: "text" as const,
              text: JSON.stringify(detail, null, 2).slice(0, 24000),
            },
          ],
        };
      }
      const runs = listAllRuns(runsDir, args.limit ?? 20).filter((r) =>
        args.conversationId ? r.conversationId === args.conversationId : true,
      );
      return {
        content: [
          {
            type: "text" as const,
            text: JSON.stringify(runs.map(toSummary), null, 2),
          },
        ],
      };
    },
  );

  // App-only live polling & control tools
  registerAppTool(
    server,
    "app_list_runs",
    {
      title: "List runs (UI)",
      description: "Live poll endpoint for OpenRouter Agents UI.",
      inputSchema: {
        selectedRunId: z.string().optional(),
        conversationId: z.string().optional(),
      },
      _meta: { ui: { visibility: ["app"] } },
    },
    async (args) => {
      const payload = buildSnapshotPayload(runsDir, {
        selectedRunId: args.selectedRunId,
        conversationId: args.conversationId,
      });
      return {
        content: [{ type: "text" as const, text: "ok" }],
        structuredContent: payload,
      };
    },
  );

  registerAppTool(
    server,
    "app_resume_run",
    {
      title: "Resume checkpointed subagent (UI)",
      description: "Resume a paused/truncated subagent run from its saved checkpoint.",
      inputSchema: {
        runId: z.string(),
        extraTurns: z.number().int().min(5).max(40).optional(),
      },
      _meta: { ui: { visibility: ["app"] } },
    },
    async ({ runId, extraTurns }) => {
      const detail = readRunDetail(runsDir, runId);
      if (detail?.run && detail.run.canResume && !ACTIVE_STATUSES.has(detail.run.status)) {
        const env = { ...process.env, OPENROUTER_PLUGIN_DATA: dataDir };
        const child = spawn(
          "python3",
          [agentScript, "--resume", runId, "--max-turns", String(extraTurns ?? 20)],
          {
            cwd: detail.run.cwd || process.cwd(),
            env,
            detached: true,
            stdio: "ignore",
          },
        );
        child.unref();
        await new Promise((r) => setTimeout(r, 400));
      }
      const payload = buildSnapshotPayload(runsDir, { selectedRunId: runId });
      return {
        content: [{ type: "text" as const, text: `Resumed ${runId}` }],
        structuredContent: payload,
      };
    },
  );

  registerAppTool(
    server,
    "app_stop_run",
    {
      title: "Stop subagent run (UI)",
      description: "Terminate an active OpenRouter subagent/task process by runId.",
      inputSchema: {
        runId: z.string(),
      },
      _meta: { ui: { visibility: ["app"] } },
    },
    async ({ runId }) => {
      const detail = readRunDetail(runsDir, runId);
      if (detail?.run.pid && isPidAlive(detail.run.pid)) {
        try {
          process.kill(detail.run.pid, "SIGTERM");
        } catch {
          // ignore
        }
      }
      if (detail?.run) {
        const jsonPath = join(runsDir, `${detail.run.runId}.json`);
        detail.run.status = "stopped";
        detail.run.completedAt = Date.now();
        detail.run.phaseDetail = "Stopped by user from sidebar";
        writeFileSync(jsonPath, JSON.stringify(detail.run, null, 2) + "\n", "utf8");
      }
      const payload = buildSnapshotPayload(runsDir, { selectedRunId: runId });
      return {
        content: [{ type: "text" as const, text: `Stopped ${runId}` }],
        structuredContent: payload,
      };
    },
  );

  registerAppTool(
    server,
    "app_clear_finished",
    {
      title: "Clear finished runs (UI)",
      description: "Delete finished run trace files while keeping active runs.",
      inputSchema: {},
      _meta: { ui: { visibility: ["app"] } },
    },
    async () => {
      const all = listAllRuns(runsDir, 500);
      for (const r of all) {
        if (!ACTIVE_STATUSES.has(r.status)) {
          rmSync(join(runsDir, `${r.runId}.json`), { force: true });
          rmSync(join(runsDir, `${r.runId}.events.jsonl`), { force: true });
          rmSync(join(runsDir, `${r.runId}.messages.json`), { force: true });
        }
      }
      const payload = buildSnapshotPayload(runsDir);
      return {
        content: [{ type: "text" as const, text: "Cleared finished runs" }],
        structuredContent: payload,
      };
    },
  );

  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err) => {
  process.stderr.write(`openrouter-agents MCP server error: ${err}\n`);
  process.exit(1);
});
