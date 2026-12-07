#!/usr/bin/env node
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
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
import {
  ACTIVE_STATUSES,
  APP_URI,
  buildSnapshotPayload,
  buildSubagentCliArgs,
  formatFanoutResults,
  formatMonitorText,
  formatSubagentSummary,
  isPidAlive,
  listAllRuns,
  OPENROUTER_FANOUT_INPUT_SCHEMA,
  OPENROUTER_MONITOR_INPUT_SCHEMA,
  OPENROUTER_RUNS_INPUT_SCHEMA,
  OPENROUTER_SUBAGENT_INPUT_SCHEMA,
  parseDataDir,
  readRunDetail,
  toSummary,
  type SubagentReport,
} from "./telemetry";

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
    child.on("close", (code) => resolvePromise({ code: code ?? 1, stdout, stderr }));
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
      inputSchema: OPENROUTER_MONITOR_INPUT_SCHEMA,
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
      return {
        content: [{ type: "text" as const, text: formatMonitorText(payload.stats) }],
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
      inputSchema: OPENROUTER_SUBAGENT_INPUT_SCHEMA,
      _meta: {
        ui: { resourceUri: APP_URI },
      },
    },
    async (args) => {
      const cliArgs = buildSubagentCliArgs(agentScript, args);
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
      let parsedReport: SubagentReport | null = null;
      try {
        parsedReport = JSON.parse(result.stdout) as SubagentReport;
      } catch {
        // fallback raw text
      }
      const payload = buildSnapshotPayload(runsDir, {
        selectedRunId: parsedReport?.run_id,
        conversationId: args.conversationId,
      });
      const textSummary = formatSubagentSummary(parsedReport, result);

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
      inputSchema: OPENROUTER_FANOUT_INPUT_SCHEMA,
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

      let parsed: { results?: SubagentReport[] } | null = null;
      try {
        parsed = JSON.parse(result.stdout) as { results?: SubagentReport[] };
      } catch {
        // fallback
      }
      const payload = buildSnapshotPayload(runsDir, {
        conversationId: args.conversationId,
      });
      const text = formatFanoutResults(parsed, result);
      return {
        isError: result.code !== 0,
        content: [{ type: "text" as const, text: text.slice(0, 24000) }],
        structuredContent: payload,
      };
    },
  );

  server.tool(
    "openrouter_runs",
    "List active and recent OpenRouter subagents/tasks or inspect a specific runId.",
    OPENROUTER_RUNS_INPUT_SCHEMA,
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
