import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { z } from "zod";

export const APP_URI = "ui://openrouter/monitor.html";
export const ACTIVE_STATUSES = new Set([
  "starting",
  "thinking",
  "streaming",
  "tool_call",
  "continuing",
]);

export const REASONING_EFFORTS = [
  "max",
  "xhigh",
  "high",
  "medium",
  "low",
  "minimal",
  "none",
] as const;

export const OPENROUTER_MONITOR_INPUT_SCHEMA = {
  runId: z.string().optional().describe("Optional run ID to focus immediately"),
  conversationId: z
    .string()
    .optional()
    .describe("Optional Antigravity conversation UUID to filter runs"),
};

export const OPENROUTER_SUBAGENT_INPUT_SCHEMA = {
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
    .describe(
      "Deterministic shell gate (e.g. 'cd agent && uv run pytest -q tests/test_x.py') automatically enforced before completion",
    ),
  maxTurns: z
    .number()
    .int()
    .min(1)
    .max(60)
    .optional()
    .describe("Maximum tool-calling turns (default 35, or +20 when resuming)"),
  reasoningEffort: z
    .enum(REASONING_EFFORTS)
    .optional()
    .describe("Reasoning effort level"),
  conversationId: z
    .string()
    .optional()
    .describe("Optional calling Antigravity conversation UUID"),
  background: z
    .boolean()
    .optional()
    .describe(
      "If true, launch detached in background and return immediately while streaming in the sidebar",
    ),
};

export const OPENROUTER_FANOUT_INPUT_SCHEMA = {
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
    .enum(REASONING_EFFORTS)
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
};

export const OPENROUTER_RUNS_INPUT_SCHEMA = {
  runId: z.string().optional().describe("Specific runId to inspect in detail"),
  conversationId: z.string().optional().describe("Filter by conversation UUID"),
  limit: z.number().int().min(1).max(50).optional(),
};

export interface RunRecord {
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

export interface SubagentReport {
  run_id?: string;
  role?: string;
  resolved_model?: string;
  provider?: string | null;
  status?: string;
  verify_passed?: boolean | null;
  elapsed_s?: number;
  turns?: number;
  tool_calls?: number;
  cost_usd?: number;
  can_resume?: boolean;
  files_touched?: Array<{ action: string; path: string }>;
  summary?: string;
}

export function parseDataDir(argv: string[]): string {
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

export function isPidAlive(pid: unknown): boolean {
  if (typeof pid !== "number" || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err: unknown) {
    return (err as { code?: string } | null)?.code === "EPERM";
  }
}

export function reconcileStaleRun(
  run: RunRecord,
  filePath: string,
  nowMs: number = Date.now(),
  pidAliveCheck: (pid: unknown) => boolean = isPidAlive,
): RunRecord {
  if (ACTIVE_STATUSES.has(run.status)) {
    const ageMs = nowMs - (run.updatedAt || run.startedAt || 0);
    if (ageMs > 15_000 && run.pid && !pidAliveCheck(run.pid)) {
      run.status = "stopped";
      run.completedAt = run.updatedAt || nowMs;
      run.phaseDetail = "Process exited unexpectedly";
      try {
        writeFileSync(filePath, JSON.stringify(run, null, 2) + "\n", "utf8");
      } catch {
        // ignore write failure on read-only path
      }
    } else if (run.startedAt) {
      run.elapsedMs = Math.max(run.elapsedMs || 0, nowMs - run.startedAt);
    }
  }
  return run;
}

export function listAllRuns(runsDir: string, limit = 120): RunRecord[] {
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

export function toSummary(r: RunRecord) {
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

export function readRunDetail(runsDir: string, runId: string) {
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

export function buildSnapshotPayload(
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

export function buildSubagentCliArgs(
  agentScript: string,
  args: {
    resumeRunId?: string;
    model?: string;
    role?: string;
    prompt?: string;
    cwd?: string;
    files?: string[];
    readOnly?: boolean;
    allowShell?: boolean;
    verifyCmd?: string;
    maxTurns?: number;
    reasoningEffort?: string;
    conversationId?: string;
  },
): string[] {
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
  return cliArgs;
}

export function formatMonitorText(stats: {
  activeCount: number;
  totalRuns: number;
  totalCostUsd: number;
}): string {
  return (
    `OpenRouter Agents Monitor: ${stats.activeCount} active, ` +
    `${stats.totalRuns} total runs ($${stats.totalCostUsd.toFixed(4)} total spend).`
  );
}

export function formatSubagentSummary(
  parsedReport: SubagentReport | null,
  fallbackResult: { code: number; stdout: string; stderr: string },
): string {
  if (!parsedReport) {
    return `Subagent exited with code ${fallbackResult.code}:\n${fallbackResult.stdout}\n${fallbackResult.stderr}`;
  }
  const verifyTag =
    parsedReport.verify_passed != null
      ? `, verify=${parsedReport.verify_passed ? "PASS" : "FAIL"}`
      : "";
  const resumeHint =
    parsedReport.status !== "completed" && parsedReport.can_resume
      ? `\nResume from checkpoint without cold-start: call openrouter_subagent with resumeRunId="${parsedReport.run_id}"`
      : "";
  const touched =
    (parsedReport.files_touched || []).map((f) => `${f.action}:${f.path}`).join(", ") || "none";
  return (
    `Subagent '${parsedReport.role}' (${parsedReport.resolved_model} via ${parsedReport.provider || "router"}) ` +
    `finished with status=${parsedReport.status}${verifyTag} in ${parsedReport.elapsed_s}s ` +
    `(${parsedReport.turns} turns, ${parsedReport.tool_calls} tool calls, $${Number(parsedReport.cost_usd || 0).toFixed(5)}, ` +
    `run_id=${parsedReport.run_id}).${resumeHint}\nFiles touched: ${touched}\n\n${parsedReport.summary || ""}`
  );
}

export function formatFanoutResults(
  parsed: { results?: SubagentReport[] } | null,
  fallbackResult: { code: number; stdout: string; stderr: string },
): string {
  if (!parsed || !Array.isArray(parsed.results)) {
    return `Fan-out exited ${fallbackResult.code}:\n${fallbackResult.stdout}\n${fallbackResult.stderr}`;
  }
  const lines = parsed.results.map((r) => {
    const v = r.verify_passed != null ? ` verify=${r.verify_passed ? "PASS" : "FAIL"}` : "";
    const resHint = r.status !== "completed" && r.can_resume ? ` [resumable: ${r.run_id}]` : "";
    const touched = (r.files_touched || []).map((f) => `${f.action}:${f.path}`).join(", ") || "none";
    return (
      `### ${r.role} (${r.status}${v}, ${r.turns} turns, ${r.tool_calls} tools, $${Number(r.cost_usd || 0).toFixed(5)}, run_id=${r.run_id})${resHint}\n` +
      `Files: ${touched}\n${(r.summary || "").trim()}`
    );
  });
  return lines.join("\n\n---\n\n");
}
