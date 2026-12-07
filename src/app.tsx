import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";
import { z } from "zod";

interface RunSummary {
  runId: string;
  kind: string;
  role: string;
  model: string;
  resolvedModel: string;
  provider: string | null;
  stickyProvider: string | null;
  status: string;
  phaseDetail: string;
  conversationId: string | null;
  waveId: string | null;
  cwd: string;
  pid: number | null;
  startedAt: number;
  updatedAt: number;
  completedAt: number | null;
  elapsedMs: number;
  turn: number;
  maxTurns: number;
  continuations: number;
  compactedBlocks: number;
  promptTokens: number;
  cachedTokens: number;
  completionTokens: number;
  reasoningTokens: number;
  costUsd: number;
  toolCallCount: number;
  filesTouchedCount: number;
  verifyPassed: boolean | null;
  canResume: boolean;
  finishReason: string | null;
  error: string | null;
}

interface TouchedFile {
  path: string;
  action: string;
  ts?: number;
}

interface RunDetail extends RunSummary {
  generationIds?: string[];
  verifyCmd?: string | null;
  verifyOutput?: string | null;
  filesAttached?: string[];
  filesTouched?: TouchedFile[];
  promptPreview?: string;
  liveReasoning?: string;
  liveContent?: string;
}

interface TraceEvent {
  seq?: number;
  ts?: number;
  type: string;
  turn?: number;
  tool?: string;
  ok?: boolean;
  command?: string;
  args?: Record<string, unknown>;
  resultPreview?: string;
  generationId?: string;
  provider?: string;
  finishReason?: string;
  reasoningPreview?: string;
  contentPreview?: string;
  toolCallNames?: string[];
  continuation?: number;
  status?: string;
  error?: string;
}

interface MonitorPayload {
  now: number;
  stats: {
    activeCount: number;
    totalRuns: number;
    totalCostUsd: number;
    totalTokens: number;
    totalCachedTokens?: number;
  };
  conversations: string[];
  filterConversationId: string | null;
  runs: RunSummary[];
  selected: { run: RunDetail; events: TraceEvent[] } | null;
}

const ACTIVE_SET = new Set([
  "starting",
  "thinking",
  "streaming",
  "tool_call",
  "continuing",
]);

const TOGGLE_AUX_SCHEMA = z.object({ isError: z.boolean().optional() }).passthrough();

const STYLES = `
:root {
  --bg-0: var(--color-background-primary, #0f1117);
  --bg-1: var(--color-background-secondary, #161922);
  --bg-2: var(--color-background-tertiary, #1e2230);
  --fg-0: var(--color-text-primary, #f1f5f9);
  --fg-1: var(--color-text-secondary, #94a3b8);
  --fg-2: var(--color-text-tertiary, #64748b);
  --bd-0: var(--color-border-primary, rgba(148, 163, 184, 0.18));
  --accent: #6366f1;
  --accent-soft: rgba(99, 102, 241, 0.15);
  --ok: #10b981;
  --warn: #f59e0b;
  --err: #ef4444;
  --cyan: #06b6d4;
}
* { box-sizing: border-box; }
html, body, #root {
  margin: 0; padding: 0; width: 100%; height: 100%;
  background: var(--bg-0); color: var(--fg-0);
  font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Inter", system-ui, sans-serif);
  font-size: 12.5px; line-height: 1.45;
}
.shell { display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
.topbar {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 10px 12px; border-bottom: 1px solid var(--bd-0); background: var(--bg-1); flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 8px; font-weight: 650; font-size: 13.5px; }
.live-pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
}
.live-pill.active { background: rgba(16, 185, 129, 0.16); color: var(--ok); }
.live-pill.idle { background: var(--bg-2); color: var(--fg-1); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.dot.pulse { animation: pulse 1.1s infinite ease-in-out; }
@keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.82); } }
.kpis { display: flex; align-items: center; gap: 10px; font-size: 11.5px; color: var(--fg-1); flex-wrap: wrap; }
.kpi strong { color: var(--fg-0); font-variant-numeric: tabular-nums; }
.filters {
  display: flex; align-items: center; gap: 6px; padding: 8px 12px;
  border-bottom: 1px solid var(--bd-0); background: var(--bg-0); flex-wrap: wrap;
}
.input, .select {
  background: var(--bg-1); color: var(--fg-0); border: 1px solid var(--bd-0);
  border-radius: 6px; padding: 4px 8px; font-size: 12px; outline: none;
}
.input { flex: 1; min-width: 120px; }
.chip {
  background: var(--bg-1); color: var(--fg-1); border: 1px solid var(--bd-0);
  border-radius: 6px; padding: 3px 8px; font-size: 11.5px; cursor: pointer;
}
.chip.selected { background: var(--accent-soft); color: #818cf8; border-color: rgba(99, 102, 241, 0.45); font-weight: 600; }
.btn {
  background: var(--bg-2); color: var(--fg-0); border: 1px solid var(--bd-0);
  border-radius: 6px; padding: 4px 9px; font-size: 11.5px; cursor: pointer; font-weight: 500;
}
.btn:hover { filter: brightness(1.1); }
.btn.primary { color: #818cf8; border-color: rgba(99, 102, 241, 0.45); background: var(--accent-soft); font-weight: 600; }
.btn.danger { color: var(--err); border-color: rgba(239, 68, 68, 0.35); background: rgba(239, 68, 68, 0.1); }
.main {
  display: grid; grid-template-columns: minmax(255px, 345px) 1fr;
  flex: 1; min-height: 0; overflow: hidden;
}
@media (max-width: 680px) {
  .main { grid-template-columns: 1fr; grid-template-rows: minmax(175px, 38%) 1fr; }
}
.roster {
  border-right: 1px solid var(--bd-0); overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 6px;
}
@media (max-width: 680px) { .roster { border-right: none; border-bottom: 1px solid var(--bd-0); } }
.card {
  padding: 9px 10px; border-radius: 8px; border: 1px solid var(--bd-0);
  background: var(--bg-1); cursor: pointer; transition: border-color 0.12s;
}
.card:hover { border-color: rgba(99, 102, 241, 0.45); }
.card.active-sel { border-color: var(--accent); box-shadow: inset 2px 0 0 var(--accent); background: var(--bg-2); }
.card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 6px; }
.card-role { font-weight: 600; font-size: 12.5px; word-break: break-word; }
.badge {
  display: inline-flex; align-items: center; gap: 4px; padding: 1.5px 6px;
  border-radius: 5px; font-size: 10.5px; font-weight: 650; text-transform: uppercase; white-space: nowrap;
}
.st-thinking, .st-starting { background: rgba(99, 102, 241, 0.18); color: #818cf8; }
.st-streaming { background: rgba(6, 182, 212, 0.18); color: var(--cyan); }
.st-tool_call, .st-continuing { background: rgba(245, 158, 11, 0.18); color: var(--warn); }
.st-completed { background: rgba(16, 185, 129, 0.16); color: var(--ok); }
.st-truncated { background: rgba(245, 158, 11, 0.2); color: var(--warn); }
.st-error, .st-stopped { background: rgba(239, 68, 68, 0.16); color: var(--err); }
.card-sub {
  display: flex; flex-wrap: wrap; gap: 6px; margin-top: 5px; font-size: 11px; color: var(--fg-1);
  font-variant-numeric: tabular-nums;
}
.progress-track {
  margin-top: 6px; height: 3px; border-radius: 2px; background: var(--bg-0); overflow: hidden;
}
.progress-fill { height: 100%; background: var(--accent); transition: width 0.25s ease; }
.phase-line {
  margin-top: 4px; font-size: 11px; color: var(--fg-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.inspector { display: flex; flex-direction: column; min-height: 0; overflow: hidden; background: var(--bg-0); }
.insp-head {
  padding: 10px 14px; border-bottom: 1px solid var(--bd-0); background: var(--bg-1);
  display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap;
}
.tabs { display: flex; gap: 4px; padding: 6px 14px; border-bottom: 1px solid var(--bd-0); background: var(--bg-1); flex-wrap: wrap; }
.tab {
  padding: 4px 10px; border-radius: 6px; font-size: 11.5px; cursor: pointer;
  color: var(--fg-1); border: none; background: transparent; font-weight: 550;
}
.tab.active { background: var(--accent-soft); color: #818cf8; }
.insp-body { flex: 1; overflow-y: auto; padding: 12px 14px; display: flex; flex-direction: column; gap: 12px; }
.panel { border: 1px solid var(--bd-0); border-radius: 8px; background: var(--bg-1); overflow: hidden; }
.panel-hdr {
  padding: 6px 10px; border-bottom: 1px solid var(--bd-0); background: var(--bg-2);
  font-size: 11px; font-weight: 600; color: var(--fg-1); display: flex; justify-content: space-between; gap: 8px;
}
.pre {
  margin: 0; padding: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px; line-height: 1.45; white-space: pre-wrap; word-break: break-word;
  max-height: 340px; overflow-y: auto; color: var(--fg-0);
}
.pre.reasoning { color: var(--fg-1); background: rgba(99, 102, 241, 0.04); }
.ev-item { border: 1px solid var(--bd-0); border-radius: 7px; padding: 8px 10px; background: var(--bg-1); }
.ev-top { display: flex; justify-content: space-between; gap: 8px; font-size: 11.5px; font-weight: 600; }
.file-row {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  padding: 6px 10px; border-bottom: 1px solid var(--bd-0); font-family: ui-monospace, monospace; font-size: 11.5px;
}
.file-row:last-child { border-bottom: none; }
.link-btn {
  background: none; border: none; color: #818cf8; cursor: pointer; padding: 0;
  font-family: inherit; font-size: inherit; text-align: left; text-decoration: underline;
}
.empty { padding: 32px 16px; text-align: center; color: var(--fg-2); font-size: 12.5px; }
`;

function fmtDuration(ms: number): string {
  if (!ms || ms < 0) return "0.0s";
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`;
  const m = Math.floor(ms / 60_000);
  const s = Math.round((ms % 60_000) / 1000);
  return `${m}m ${s}s`;
}

function fmtTokens(n: number): string {
  if (!n) return "0";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function MonitorView({ app }: { app: App }) {
  const [data, setData] = useState<MonitorPayload | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<"all" | "active" | "done" | "issues">("all");
  const [convFilter, setConvFilter] = useState<string>("");
  const [search, setSearch] = useState<string>("");
  const [tab, setTab] = useState<"stream" | "timeline" | "files" | "meta">("stream");
  const [canAttach, setCanAttach] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const inFlight = useRef(false);
  const selectedRef = useRef<string | null>(null);
  selectedRef.current = selectedId;

  useEffect(() => {
    app.ontoolresult = (res) => {
      const sc = res?.structuredContent as MonitorPayload | undefined;
      if (sc && Array.isArray(sc.runs)) {
        setData(sc);
        if (sc.selected?.run.runId && !selectedRef.current) {
          setSelectedId(sc.selected.run.runId);
        }
        if (sc.filterConversationId) {
          setConvFilter(sc.filterConversationId);
        }
      }
    };
    app.onhostcontextchanged = (ctx) => {
      if (ctx.theme) applyDocumentTheme(ctx.theme);
      if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
    };
    app.connect().then(() => {
      const ctx = app.getHostContext();
      if (ctx?.theme) applyDocumentTheme(ctx.theme);
      if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
      const caps = app.getHostCapabilities();
      setCanAttach(Boolean(caps?.updateModelContext));
    });
  }, [app]);

  const poll = useCallback(
    async (overrideSelected?: string | null) => {
      if (inFlight.current) return;
      inFlight.current = true;
      try {
        const res = await app.callServerTool({
          name: "app_list_runs",
          arguments: {
            selectedRunId: overrideSelected ?? selectedRef.current ?? undefined,
            conversationId: convFilter || undefined,
          },
        });
        const sc = res?.structuredContent as MonitorPayload | undefined;
        if (sc && Array.isArray(sc.runs)) {
          setData(sc);
          if (!selectedRef.current && sc.selected?.run.runId) {
            setSelectedId(sc.selected.run.runId);
          }
        }
      } catch {
        // ignore transient close/reload aborts
      } finally {
        inFlight.current = false;
      }
    },
    [app, convFilter],
  );

  const hasActive = (data?.stats.activeCount ?? 0) > 0;

  useEffect(() => {
    void poll();
    const ms = hasActive ? 1000 : 2500;
    const id = window.setInterval(() => {
      void poll();
    }, ms);
    return () => window.clearInterval(id);
  }, [poll, hasActive]);

  const handleSelect = (runId: string) => {
    setSelectedId(runId);
    void poll(runId);
  };

  const handleStop = async (runId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    const res = await app.callServerTool({
      name: "app_stop_run",
      arguments: { runId },
    });
    const sc = res?.structuredContent as MonitorPayload | undefined;
    if (sc) setData(sc);
  };

  const handleResume = async (runId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    const res = await app.callServerTool({
      name: "app_resume_run",
      arguments: { runId, extraTurns: 20 },
    });
    const sc = res?.structuredContent as MonitorPayload | undefined;
    if (sc) setData(sc);
  };

  const handleClear = async () => {
    const res = await app.callServerTool({
      name: "app_clear_finished",
      arguments: {},
    });
    const sc = res?.structuredContent as MonitorPayload | undefined;
    if (sc) {
      setData(sc);
      setSelectedId(sc.selected?.run.runId ?? null);
    }
  };

  const copyText = (txt: string) => {
    navigator.clipboard?.writeText(txt).catch(() => {});
    setCopiedId(txt);
    window.setTimeout(() => setCopiedId(null), 1500);
  };

  const openWorkspaceFile = async (absPath: string) => {
    const uri = absPath.startsWith("file://") ? absPath : `file://${absPath}`;
    try {
      await app.request(
        {
          method: "com.google.antigravity/toggle-aux-pane",
          params: { tabType: "fileView", uri },
        } as unknown as Parameters<App["request"]>[0],
        TOGGLE_AUX_SCHEMA,
      );
    } catch {
      // global view has no side pane
    }
  };

  const attachToChat = async (run: RunDetail) => {
    if (!canAttach) return;
    const snippet = (run.liveContent || "").slice(-4000);
    await app.updateModelContext({
      content: [
        {
          type: "text",
          text: `OpenRouter Subagent '${run.role}' (${run.resolvedModel}, runId=${run.runId}, status=${run.status}):\n${snippet}`,
        },
      ],
    });
  };

  const visibleRuns = useMemo(() => {
    const list = data?.runs ?? [];
    const q = search.trim().toLowerCase();
    return list.filter((r) => {
      if (statusFilter === "active" && !ACTIVE_SET.has(r.status)) return false;
      if (statusFilter === "done" && r.status !== "completed") return false;
      if (
        statusFilter === "issues" &&
        !["truncated", "error", "stopped"].includes(r.status)
      ) {
        return false;
      }
      if (q) {
        const hay = `${r.role} ${r.model} ${r.provider || ""} ${r.runId} ${r.conversationId || ""} ${r.waveId || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [data?.runs, statusFilter, search]);

  const sel = data?.selected?.run ?? null;
  const events = data?.selected?.events ?? [];

  return (
    <div className="shell">
      <style>{STYLES}</style>

      <div className="topbar">
        <div className="brand">
          <span>OpenRouter Agents</span>
          <span className={`live-pill ${hasActive ? "active" : "idle"}`}>
            <span className={`dot ${hasActive ? "pulse" : ""}`} />
            {hasActive ? `LIVE · ${data?.stats.activeCount} running` : "READY"}
          </span>
        </div>
        <div className="kpis">
          <span className="kpi">
            Runs: <strong>{data?.stats.totalRuns ?? 0}</strong>
          </span>
          <span className="kpi">
            Tokens: <strong>{fmtTokens(data?.stats.totalTokens ?? 0)}</strong>
            {(data?.stats.totalCachedTokens ?? 0) > 0 && (
              <span> ({fmtTokens(data!.stats.totalCachedTokens!)} cached)</span>
            )}
          </span>
          <span className="kpi">
            Spend: <strong>${(data?.stats.totalCostUsd ?? 0).toFixed(4)}</strong>
          </span>
          <button className="btn" onClick={() => void poll()}>
            Refresh
          </button>
          <button className="btn" onClick={() => void handleClear()}>
            Clear Done
          </button>
        </div>
      </div>

      <div className="filters">
        <input
          className="input"
          placeholder="Filter by role, model, provider, run ID..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <select
          className="select"
          value={convFilter}
          onChange={(e) => setConvFilter(e.target.value)}
        >
          <option value="">All Threads</option>
          {(data?.conversations ?? []).map((cid) => (
            <option key={cid} value={cid}>
              Thread {cid.slice(0, 8)}…
            </option>
          ))}
        </select>
        {(["all", "active", "done", "issues"] as const).map((st) => (
          <button
            key={st}
            className={`chip ${statusFilter === st ? "selected" : ""}`}
            onClick={() => setStatusFilter(st)}
          >
            {st === "all"
              ? "All"
              : st === "active"
                ? "Active"
                : st === "done"
                  ? "Done"
                  : "Paused / Issues"}
          </button>
        ))}
      </div>

      <div className="main">
        <div className="roster">
          {visibleRuns.length === 0 ? (
            <div className="empty">
              No OpenRouter subagent or task runs match the current filter.
            </div>
          ) : (
            visibleRuns.map((r) => {
              const isActive = ACTIVE_SET.has(r.status);
              const isSelected = sel?.runId === r.runId;
              const pct =
                r.maxTurns > 1
                  ? Math.min(100, Math.round((r.turn / r.maxTurns) * 100))
                  : 100;
              return (
                <div
                  key={r.runId}
                  className={`card ${isSelected ? "active-sel" : ""}`}
                  onClick={() => handleSelect(r.runId)}
                >
                  <div className="card-top">
                    <div className="card-role">{r.role}</div>
                    <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                      {r.verifyPassed != null && (
                        <span
                          className={`badge ${r.verifyPassed ? "st-completed" : "st-error"}`}
                        >
                          {r.verifyPassed ? "✓ verify" : "✗ verify"}
                        </span>
                      )}
                      <span className={`badge st-${r.status}`}>
                        {isActive && <span className="dot pulse" />}
                        {r.status}
                      </span>
                    </div>
                  </div>
                  <div className="card-sub">
                    <span>{r.resolvedModel.split("/").pop()}</span>
                    {r.provider && <span>· {r.provider}</span>}
                    {r.kind === "subagent" && (
                      <span>
                        · T{r.turn}/{r.maxTurns} ({r.toolCallCount} tools)
                      </span>
                    )}
                    <span>· {fmtDuration(r.elapsedMs)}</span>
                    <span>· ${r.costUsd.toFixed(4)}</span>
                  </div>
                  {r.kind === "subagent" && isActive && (
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${pct}%` }} />
                    </div>
                  )}
                  <div className="phase-line">
                    {r.conversationId ? `[${r.conversationId.slice(0, 8)}] ` : ""}
                    {r.phaseDetail || r.kind}
                  </div>
                  {(isActive || (r.canResume && r.status !== "completed")) && (
                    <div style={{ marginTop: 6, display: "flex", gap: 6 }}>
                      {isActive && (
                        <button
                          className="btn danger"
                          onClick={(e) => void handleStop(r.runId, e)}
                        >
                          Stop
                        </button>
                      )}
                      {!isActive && r.canResume && r.status !== "completed" && (
                        <button
                          className="btn primary"
                          onClick={(e) => void handleResume(r.runId, e)}
                        >
                          ▶ Resume (+20 turns)
                        </button>
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        <div className="inspector">
          {!sel ? (
            <div className="empty">
              Select an OpenRouter subagent or task run on the left to inspect its live reasoning, tool calls, files, and output stream.
            </div>
          ) : (
            <>
              <div className="insp-head">
                <div>
                  <div
                    style={{
                      fontWeight: 700,
                      fontSize: 14,
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <span>{sel.role}</span>
                    <span className={`badge st-${sel.status}`}>{sel.status}</span>
                    {sel.verifyPassed != null && (
                      <span
                        className={`badge ${sel.verifyPassed ? "st-completed" : "st-error"}`}
                      >
                        {sel.verifyPassed ? "✓ Verify Gate Passed" : "✗ Verify Gate Failed"}
                      </span>
                    )}
                    <span style={{ fontSize: 11.5, fontWeight: 500, color: "var(--fg-1)" }}>
                      {sel.resolvedModel}{" "}
                      {sel.stickyProvider
                        ? `(sticky: ${sel.stickyProvider})`
                        : sel.provider
                          ? `via ${sel.provider}`
                          : ""}
                    </span>
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--fg-1)", marginTop: 4 }}>
                    Turn {sel.turn}/{sel.maxTurns} · {sel.toolCallCount} tool calls ·{" "}
                    {fmtTokens(sel.promptTokens)} in
                    {sel.cachedTokens > 0 ? ` (${fmtTokens(sel.cachedTokens)} cached)` : ""} /{" "}
                    {fmtTokens(sel.completionTokens)} out ({fmtTokens(sel.reasoningTokens)}{" "}
                    reasoning)
                    {sel.compactedBlocks > 0 ? ` · ${sel.compactedBlocks} compacted` : ""}
                    {sel.continuations > 0 ? ` · ${sel.continuations} continuations` : ""} · $
                    {sel.costUsd.toFixed(5)} · {fmtDuration(sel.elapsedMs)}
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button className="btn" onClick={() => copyText(sel.runId)}>
                    {copiedId === sel.runId ? "Copied!" : `ID: ${sel.runId.slice(0, 14)}…`}
                  </button>
                  {!ACTIVE_SET.has(sel.status) &&
                    sel.canResume &&
                    sel.status !== "completed" && (
                      <button
                        className="btn primary"
                        onClick={(e) => void handleResume(sel.runId, e)}
                      >
                        ▶ Resume (+20 turns)
                      </button>
                    )}
                  {canAttach && (
                    <button className="btn" onClick={() => void attachToChat(sel)}>
                      Attach to Prompt
                    </button>
                  )}
                  {ACTIVE_SET.has(sel.status) && (
                    <button
                      className="btn danger"
                      onClick={(e) => void handleStop(sel.runId, e)}
                    >
                      Stop
                    </button>
                  )}
                </div>
              </div>

              <div className="tabs">
                <button
                  className={`tab ${tab === "stream" ? "active" : ""}`}
                  onClick={() => setTab("stream")}
                >
                  Live Stream
                </button>
                <button
                  className={`tab ${tab === "timeline" ? "active" : ""}`}
                  onClick={() => setTab("timeline")}
                >
                  Trace Events ({events.length})
                </button>
                <button
                  className={`tab ${tab === "files" ? "active" : ""}`}
                  onClick={() => setTab("files")}
                >
                  Files ({(sel.filesTouched?.length ?? 0) + (sel.filesAttached?.length ?? 0)})
                </button>
                <button
                  className={`tab ${tab === "meta" ? "active" : ""}`}
                  onClick={() => setTab("meta")}
                >
                  Prompt & Receipts
                </button>
              </div>

              <div className="insp-body">
                {sel.error && (
                  <div className="panel" style={{ borderColor: "rgba(245,158,11,0.45)" }}>
                    <div className="panel-hdr" style={{ color: "var(--warn)" }}>
                      <span>Diagnostic / Status Note</span>
                      <span>finish_reason: {sel.finishReason || "n/a"}</span>
                    </div>
                    <pre className="pre">{sel.error}</pre>
                  </div>
                )}

                {sel.verifyOutput && (
                  <div
                    className="panel"
                    style={{
                      borderColor: sel.verifyPassed
                        ? "rgba(16,185,129,0.4)"
                        : "rgba(239,68,68,0.45)",
                    }}
                  >
                    <div className="panel-hdr">
                      <span>Verification Gate: {sel.verifyCmd}</span>
                      <span>{sel.verifyPassed ? "PASS" : "FAIL"}</span>
                    </div>
                    <pre className="pre">{sel.verifyOutput}</pre>
                  </div>
                )}

                {tab === "stream" && (
                  <>
                    {sel.liveReasoning && (
                      <div className="panel">
                        <div className="panel-hdr">
                          <span>Live Reasoning / Thinking Stream</span>
                          <span>{sel.liveReasoning.length.toLocaleString()} chars</span>
                        </div>
                        <pre className="pre reasoning">{sel.liveReasoning}</pre>
                      </div>
                    )}
                    <div className="panel">
                      <div className="panel-hdr">
                        <span>Live Model Output</span>
                        <span>{(sel.liveContent || "").length.toLocaleString()} chars</span>
                      </div>
                      <pre className="pre">
                        {sel.liveContent ||
                          (ACTIVE_SET.has(sel.status)
                            ? "Waiting for first output tokens..."
                            : "(no text output)")}
                      </pre>
                    </div>
                  </>
                )}

                {tab === "timeline" && (
                  <>
                    {events.length === 0 ? (
                      <div className="empty">No trace events recorded for this run.</div>
                    ) : (
                      events.map((ev, idx) => (
                        <div key={ev.seq ?? idx} className="ev-item">
                          <div className="ev-top">
                            <span>
                              #{ev.seq ?? idx + 1} · {ev.type}
                              {ev.tool ? ` → ${ev.tool}()` : ""}
                              {ev.command ? ` → ${ev.command}` : ""}
                              {ev.turn ? ` (Turn ${ev.turn})` : ""}
                            </span>
                            <span style={{ color: "var(--fg-2)", fontWeight: 400 }}>
                              {ev.ts ? new Date(ev.ts).toLocaleTimeString() : ""}
                            </span>
                          </div>
                          {ev.args && (
                            <pre className="pre" style={{ padding: "6px 0 0", maxHeight: 120 }}>
                              args: {JSON.stringify(ev.args)}
                            </pre>
                          )}
                          {ev.resultPreview && (
                            <pre className="pre reasoning" style={{ marginTop: 6, maxHeight: 160 }}>
                              {ev.resultPreview}
                            </pre>
                          )}
                          {ev.toolCallNames && ev.toolCallNames.length > 0 && (
                            <div style={{ marginTop: 4, fontSize: 11, color: "var(--warn)" }}>
                              Tool calls requested: {ev.toolCallNames.join(", ")}
                            </div>
                          )}
                          {ev.reasoningPreview && (
                            <pre className="pre reasoning" style={{ marginTop: 6, maxHeight: 140 }}>
                              {ev.reasoningPreview}
                            </pre>
                          )}
                        </div>
                      ))
                    )}
                  </>
                )}

                {tab === "files" && (
                  <>
                    <div className="panel">
                      <div className="panel-hdr">
                        <span>Workspace Files Touched</span>
                        <span>{sel.filesTouched?.length ?? 0}</span>
                      </div>
                      {(sel.filesTouched ?? []).length === 0 ? (
                        <div className="empty" style={{ padding: 14 }}>
                          No files read/edited via subagent tools.
                        </div>
                      ) : (
                        (sel.filesTouched ?? []).map((f, i) => (
                          <div key={i} className="file-row">
                            <button
                              className="link-btn"
                              onClick={() => void openWorkspaceFile(f.path)}
                            >
                              {f.path}
                            </button>
                            <span className="badge st-streaming">{f.action}</span>
                          </div>
                        ))
                      )}
                    </div>
                    <div className="panel">
                      <div className="panel-hdr">
                        <span>Attached Context Files</span>
                        <span>{sel.filesAttached?.length ?? 0}</span>
                      </div>
                      {(sel.filesAttached ?? []).length === 0 ? (
                        <div className="empty" style={{ padding: 14 }}>
                          None attached.
                        </div>
                      ) : (
                        (sel.filesAttached ?? []).map((p, i) => (
                          <div key={i} className="file-row">
                            <button
                              className="link-btn"
                              onClick={() => void openWorkspaceFile(p)}
                            >
                              {p}
                            </button>
                            <span style={{ color: "var(--fg-2)" }}>reference</span>
                          </div>
                        ))
                      )}
                    </div>
                  </>
                )}

                {tab === "meta" && (
                  <>
                    <div className="panel">
                      <div className="panel-hdr">
                        <span>Prompt Preview</span>
                        <span>cwd: {sel.cwd}</span>
                      </div>
                      <pre className="pre">{sel.promptPreview || "(none)"}</pre>
                    </div>
                    <div className="panel">
                      <div className="panel-hdr">
                        <span>OpenRouter Generation Receipts</span>
                        <span>runId: {sel.runId}</span>
                      </div>
                      <pre className="pre">
                        {JSON.stringify(
                          {
                            runId: sel.runId,
                            kind: sel.kind,
                            conversationId: sel.conversationId,
                            waveId: sel.waveId,
                            pid: sel.pid,
                            model: sel.model,
                            resolvedModel: sel.resolvedModel,
                            provider: sel.provider,
                            stickyProvider: sel.stickyProvider,
                            finishReason: sel.finishReason,
                            verifyCmd: sel.verifyCmd,
                            verifyPassed: sel.verifyPassed,
                            canResume: sel.canResume,
                            compactedBlocks: sel.compactedBlocks,
                            continuations: sel.continuations,
                            generationIds: sel.generationIds,
                            promptTokens: sel.promptTokens,
                            cachedTokens: sel.cachedTokens,
                            completionTokens: sel.completionTokens,
                            reasoningTokens: sel.reasoningTokens,
                            costUsd: sel.costUsd,
                          },
                          null,
                          2,
                        )}
                      </pre>
                    </div>
                  </>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

const appInstance = new App({ name: "OpenRouter Agents", version: "1.2.0" }, {});
const container = document.getElementById("root");
if (container) {
  createRoot(container).render(<MonitorView app={appInstance} />);
}
