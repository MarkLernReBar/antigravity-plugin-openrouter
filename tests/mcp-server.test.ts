import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { describe, it } from "node:test";
import { z } from "zod";
import {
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
  reconcileStaleRun,
  toSummary,
  type RunRecord,
} from "../src/telemetry";

function makeRun(overrides: Partial<RunRecord> = {}): RunRecord {
  const now = Date.now();
  return {
    runId: "or-1700000000-abcd1234",
    kind: "subagent",
    role: "Auth Auditor",
    model: "deepseek/deepseek-v4.1-flash-1017",
    resolvedModel: "deepseek/deepseek-v4.1-flash-1017",
    provider: "DeepSeek",
    stickyProvider: "DeepSeek",
    status: "completed",
    phaseDetail: "Completed in 4.2s",
    conversationId: "conv-1111",
    cwd: "/tmp/repo",
    pid: process.pid,
    startedAt: now - 4200,
    updatedAt: now,
    completedAt: now,
    elapsedMs: 4200,
    turn: 3,
    maxTurns: 35,
    continuations: 0,
    compactedBlocks: 1,
    promptTokens: 1200,
    completionTokens: 400,
    reasoningTokens: 150,
    cachedTokens: 600,
    totalTokens: 1600,
    costUsd: 0.00245,
    filesTouched: [{ path: "/tmp/repo/src/auth.ts", action: "edit" }],
    toolCallCount: 4,
    verifyPassed: true,
    canResume: true,
    finishReason: "stop",
    error: null,
    ...overrides,
  };
}

describe("parseDataDir and isPidAlive", () => {
  it("parses --data-dir and --data_dir flags in both space and equals forms", () => {
    assert.equal(parseDataDir(["--data-dir", "/tmp/or-a"]), resolve("/tmp/or-a"));
    assert.equal(parseDataDir(["--data_dir", "/tmp/or-b"]), resolve("/tmp/or-b"));
    assert.equal(parseDataDir(["--data-dir=/tmp/or-c"]), resolve("/tmp/or-c"));
    assert.equal(parseDataDir(["--data_dir=/tmp/or-d"]), resolve("/tmp/or-d"));
    assert.ok(parseDataDir([]).endsWith(join(".gemini", "antigravity", "plugin_data", "openrouter")));
  });

  it("checks PID liveness for current process and rejects invalid PIDs", () => {
    assert.equal(isPidAlive(process.pid), true);
    assert.equal(isPidAlive(0), false);
    assert.equal(isPidAlive(-5), false);
    assert.equal(isPidAlive("not-a-pid"), false);
  });
});

describe("MCP tool Zod input schemas", () => {
  it("validates openrouter_subagent inputs and rejects out-of-range fields", () => {
    const schema = z.object(OPENROUTER_SUBAGENT_INPUT_SCHEMA);
    const ok = schema.safeParse({
      model: "deepseek/deepseek-v4.1-flash-1017",
      role: "Fix Auth",
      prompt: "Patch token expiry",
      maxTurns: 25,
      reasoningEffort: "medium",
      allowShell: true,
    });
    assert.equal(ok.success, true);

    assert.equal(schema.safeParse({ maxTurns: 0 }).success, false);
    assert.equal(schema.safeParse({ maxTurns: 99 }).success, false);
    assert.equal(schema.safeParse({ reasoningEffort: "ultra" }).success, false);
  });

  it("enforces slice bounds (1..8) and turn bounds on openrouter_fanout", () => {
    const schema = z.object(OPENROUTER_FANOUT_INPUT_SCHEMA);
    const valid = schema.safeParse({
      model: "deepseek/deepseek-v4.1-flash-1017",
      cwd: "/tmp/repo",
      slices: [
        { role: "Slice A", prompt: "Audit A", readOnly: true },
        { role: "Slice B", prompt: "Audit B", verifyCmd: "pytest -q" },
      ],
    });
    assert.equal(valid.success, true);

    assert.equal(
      schema.safeParse({ model: "deepseek/deepseek-v4.1-flash-1017", cwd: "/tmp", slices: [] })
        .success,
      false,
    );
    const nineSlices = Array.from({ length: 9 }, (_, i) => ({
      role: `S${i}`,
      prompt: `Work ${i}`,
    }));
    assert.equal(
      schema.safeParse({
        model: "deepseek/deepseek-v4.1-flash-1017",
        cwd: "/tmp",
        slices: nineSlices,
      }).success,
      false,
    );
  });

  it("validates openrouter_runs and openrouter_monitor schemas", () => {
    const runsSchema = z.object(OPENROUTER_RUNS_INPUT_SCHEMA);
    const monSchema = z.object(OPENROUTER_MONITOR_INPUT_SCHEMA);
    assert.equal(runsSchema.safeParse({ limit: 20, conversationId: "c1" }).success, true);
    assert.equal(runsSchema.safeParse({ limit: 0 }).success, false);
    assert.equal(runsSchema.safeParse({ limit: 100 }).success, false);
    assert.equal(monSchema.safeParse({ runId: "or-1" }).success, true);
  });
});

describe("run store telemetry aggregation and reconciliation", () => {
  it("reconciles stale dead-PID active runs to stopped and persists the change", () => {
    const dir = mkdtempSync(join(tmpdir(), "or-stale-"));
    try {
      const now = 2_000_000;
      const runPath = join(dir, "or-stale.json");
      const stale = makeRun({
        runId: "or-stale",
        status: "streaming",
        pid: 999999,
        startedAt: now - 30_000,
        updatedAt: now - 25_000,
      });
      writeFileSync(runPath, JSON.stringify(stale), "utf8");

      const updated = reconcileStaleRun(stale, runPath, now, () => false);
      assert.equal(updated.status, "stopped");
      assert.equal(updated.phaseDetail, "Process exited unexpectedly");

      const persisted = JSON.parse(readFileSync(runPath, "utf8")) as RunRecord;
      assert.equal(persisted.status, "stopped");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("sorts active runs before finished runs, skips tmp/messages files, and infers canResume", () => {
    const dir = mkdtempSync(join(tmpdir(), "or-list-"));
    try {
      const now = Date.now();
      const finishedNewer = makeRun({
        runId: "or-done",
        status: "completed",
        updatedAt: now,
        canResume: false,
      });
      const activeOlder = makeRun({
        runId: "or-active",
        status: "thinking",
        pid: process.pid,
        startedAt: now - 5_000,
        updatedAt: now - 1_000,
      });
      writeFileSync(join(dir, "or-done.json"), JSON.stringify(finishedNewer), "utf8");
      writeFileSync(join(dir, "or-done.messages.json"), JSON.stringify([{ role: "user" }]), "utf8");
      writeFileSync(join(dir, "or-active.json"), JSON.stringify(activeOlder), "utf8");
      writeFileSync(join(dir, "ignored.json.tmp"), "{bad json", "utf8");
      writeFileSync(join(dir, "corrupt.json"), "{not-valid-json", "utf8");

      const runs = listAllRuns(dir);
      assert.deepEqual(
        runs.map((r) => r.runId),
        ["or-active", "or-done"],
      );
      assert.equal(runs[1]?.canResume, true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("reads run details, sanitizes runId traversal, and parses JSONL including malformed lines", () => {
    const dir = mkdtempSync(join(tmpdir(), "or-detail-"));
    try {
      const run = makeRun({ runId: "or-100" });
      writeFileSync(join(dir, "or-100.json"), JSON.stringify(run), "utf8");
      writeFileSync(
        join(dir, "or-100.events.jsonl"),
        '{"seq":1,"type":"run_started"}\nnot-json-line\n{"seq":2,"type":"run_finished"}\n',
        "utf8",
      );

      assert.equal(readRunDetail(dir, "../../etc/passwd"), null);
      const detail = readRunDetail(dir, "or-100");
      assert.ok(detail);
      assert.equal(detail.run.runId, "or-100");
      assert.equal(detail.events.length, 3);
      assert.deepEqual(detail.events[1], { type: "raw", line: "not-json-line" });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("aggregates total cost, total tokens, cached tokens, and conversation filter in snapshots", () => {
    const dir = mkdtempSync(join(tmpdir(), "or-snap-"));
    try {
      const now = Date.now();
      const r1 = makeRun({
        runId: "or-1",
        conversationId: "conv-A",
        status: "completed",
        promptTokens: 1000,
        completionTokens: 250,
        cachedTokens: 400,
        costUsd: 0.0012,
        updatedAt: now - 2000,
      });
      const r2 = makeRun({
        runId: "or-2",
        conversationId: "conv-B",
        status: "streaming",
        pid: process.pid,
        promptTokens: 2000,
        completionTokens: 500,
        cachedTokens: 1200,
        costUsd: 0.0038,
        updatedAt: now - 500,
      });
      writeFileSync(join(dir, "or-1.json"), JSON.stringify(r1), "utf8");
      writeFileSync(join(dir, "or-2.json"), JSON.stringify(r2), "utf8");

      const full = buildSnapshotPayload(dir);
      assert.equal(full.stats.activeCount, 1);
      assert.equal(full.stats.totalRuns, 2);
      assert.equal(full.stats.totalTokens, 3750);
      assert.equal(full.stats.totalCachedTokens, 1600);
      assert.equal(full.stats.totalCostUsd, 0.005);
      assert.equal(full.selected?.run.runId, "or-2");

      const filtered = buildSnapshotPayload(dir, { conversationId: "conv-A" });
      assert.equal(filtered.runs.length, 1);
      assert.equal(filtered.runs[0]?.runId, "or-1");
      assert.equal(filtered.selected?.run.runId, "or-1");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("truncates long errors to 240 chars in toSummary", () => {
    const summary = toSummary(makeRun({ error: "E".repeat(400) }));
    assert.equal(summary.error?.length, 240);
    assert.equal(summary.filesTouchedCount, 1);
  });
});

describe("CLI builder and output formatters", () => {
  it("builds full or_agent.py CLI argument list from MCP tool arguments", () => {
    const args = buildSubagentCliArgs("/opt/or_agent.py", {
      resumeRunId: "or-prev",
      model: "deepseek/deepseek-v4.1-flash-1017",
      role: "Fixer",
      prompt: "Fix bug",
      cwd: "/tmp/work",
      files: ["a.py", "b.py"],
      readOnly: true,
      allowShell: true,
      verifyCmd: "pytest -q",
      maxTurns: 18,
      reasoningEffort: "high",
      conversationId: "conv-9",
    });
    assert.deepEqual(args, [
      "/opt/or_agent.py",
      "--format",
      "json",
      "--resume",
      "or-prev",
      "--model",
      "deepseek/deepseek-v4.1-flash-1017",
      "--role",
      "Fixer",
      "--prompt",
      "Fix bug",
      "--cwd",
      "/tmp/work",
      "--file",
      "a.py",
      "--file",
      "b.py",
      "--read-only",
      "--allow-shell",
      "--verify-cmd",
      "pytest -q",
      "--max-turns",
      "18",
      "--reasoning",
      "high",
      "--conversation-id",
      "conv-9",
    ]);
  });

  it("formats subagent summary with verify tag, touched files, and checkpoint resume hint", () => {
    const text = formatSubagentSummary(
      {
        run_id: "or-trunc-1",
        role: "Refactorer",
        resolved_model: "deepseek/deepseek-v4.1-flash-1017",
        provider: "DeepSeek",
        status: "truncated",
        verify_passed: false,
        elapsed_s: 12.4,
        turns: 35,
        tool_calls: 22,
        cost_usd: 0.01234,
        can_resume: true,
        files_touched: [{ action: "edit", path: "src/app.ts" }],
        summary: "Updated half the callers.",
      },
      { code: 0, stdout: "", stderr: "" },
    );
    assert.match(text, /verify=FAIL/);
    assert.match(text, /resumeRunId="or-trunc-1"/);
    assert.match(text, /edit:src\/app\.ts/);
    assert.match(text, /\$0\.01234/);
  });

  it("formats fallback error output when subagent returns non-JSON", () => {
    const text = formatSubagentSummary(null, {
      code: 2,
      stdout: "partial",
      stderr: "missing API key",
    });
    assert.match(text, /exited with code 2/);
    assert.match(text, /missing API key/);
  });

  it("formats fanout results and monitor stats header", () => {
    const fanout = formatFanoutResults(
      {
        results: [
          {
            run_id: "or-a",
            role: "Slice A",
            status: "completed",
            verify_passed: true,
            turns: 4,
            tool_calls: 6,
            cost_usd: 0.001,
            files_touched: [],
            summary: "Done A",
          },
          {
            run_id: "or-b",
            role: "Slice B",
            status: "truncated",
            can_resume: true,
            turns: 20,
            tool_calls: 15,
            cost_usd: 0.004,
            files_touched: [{ action: "write", path: "b.py" }],
            summary: "Paused B",
          },
        ],
      },
      { code: 0, stdout: "", stderr: "" },
    );
    assert.match(fanout, /### Slice A \(completed verify=PASS/);
    assert.match(fanout, /\[resumable: or-b\]/);
    assert.match(
      formatMonitorText({ activeCount: 2, totalRuns: 9, totalCostUsd: 0.1234 }),
      /2 active, 9 total runs \(\$0\.1234 total spend\)/,
    );
  });
});
