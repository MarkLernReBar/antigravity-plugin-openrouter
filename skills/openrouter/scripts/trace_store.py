#!/usr/bin/env python3
"""Shared real-time trace & checkpoint store for OpenRouter tasks and subagents.

Writes atomic run summaries (`<run_id>.json`), append-only trace events
(`<run_id>.events.jsonl`), resumable conversation checkpoints
(`<run_id>.messages.json`), and native Antigravity subagent session bindings
(`conv_sessions/<subagent_conv_id>.json`) under `~/.gemini/antigravity/plugin_data/openrouter/`.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

logger = logging.getLogger(__name__)

CONV_UUID_RE = re.compile(
    r"/brain/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})(?:/|$)",
    re.IGNORECASE,
)
UUID_RE = re.compile(r"[0-9a-fA-F-]{36}")
MSG_HEADER_RE = re.compile(
    r"\[Message\]\s+timestamp=\S+\s+sender=([^\s]+)\s+priority=\S+\s+content=(.*)",
    re.DOTALL,
)
USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)


def default_data_dir() -> pathlib.Path:
    env_dir = os.environ.get("OPENROUTER_PLUGIN_DATA", "").strip()
    if env_dir:
        return pathlib.Path(env_dir).expanduser().resolve()
    return pathlib.Path.home() / ".gemini/antigravity/plugin_data/openrouter"


def query_agy_conversation_meta(conv_id: str) -> dict[str, Any]:
    """Query Antigravity ConversationService for parentConversationId and title if reachable."""
    addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not addr or not csrf or not conv_id:
        return {}
    try:
        req = urllib.request.Request(
            f"http://{addr}/product.v1.ConversationService/GetConversation",
            data=json.dumps({"conversationId": conv_id}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            return json.loads(resp.read().decode("utf-8")).get("conversation") or {}
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError):
        return {}


def extract_latest_subagent_turn(subagent_conv_id: str) -> dict[str, Any] | None:
    """Read the latest incoming parent/user prompt from a native Antigravity subagent's transcript."""
    brain_dir = pathlib.Path.home() / ".gemini/antigravity/brain" / subagent_conv_id / ".system_generated/logs"
    for fname in ("transcript_full.jsonl", "transcript.jsonl"):
        fpath = brain_dir / fname
        if not fpath.exists():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx in range(len(lines) - 1, -1, -1):
            raw = lines[idx].strip()
            if not raw:
                continue
            try:
                step = json.loads(raw)
            except json.JSONDecodeError:
                logger.debug("Skipping malformed JSONL line in %s", fpath)
                continue
            tp = step.get("type")
            content = step.get("content") or ""
            if tp == "USER_INPUT":
                m_req = USER_REQ_RE.search(content)
                text = m_req.group(1).strip() if m_req else content.strip()
                if text:
                    return {
                        "step_index": step.get("step_index", idx),
                        "sender": "user",
                        "parent_conversation_id": None,
                        "prompt": text,
                    }
            if tp == "SYSTEM_MESSAGE" and "[Message]" in content:
                m_msg = MSG_HEADER_RE.search(content)
                if m_msg:
                    sender = m_msg.group(1).strip()
                    body = m_msg.group(2).strip()
                    # Strip trailing </SYSTEM_MESSAGE> if present
                    if body.endswith("</SYSTEM_MESSAGE>"):
                        body = body[: -len("</SYSTEM_MESSAGE>")].rstrip()
                    # Ignore background task completion messages (`<conv>/task-123`)
                    if "/task-" in sender:
                        continue
                    parent_uuid = sender if UUID_RE.fullmatch(sender) else None
                    return {
                        "step_index": step.get("step_index", idx),
                        "sender": sender,
                        "parent_conversation_id": parent_uuid,
                        "prompt": body,
                    }
    return None


def load_conv_session(subagent_conv_id: str, data_dir: pathlib.Path | None = None) -> dict[str, Any] | None:
    p = (data_dir or default_data_dir()) / "conv_sessions" / f"{subagent_conv_id}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return None
    return None


def save_conv_session(subagent_conv_id: str, payload: dict[str, Any], data_dir: pathlib.Path | None = None) -> None:
    d = (data_dir or default_data_dir()) / "conv_sessions"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{subagent_conv_id}.json"
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def detect_conversation_id(explicit: str | None = None, hints: list[str | None] | None = None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    for env_name in ("ANTIGRAVITY_CONVERSATION_ID", "AGY_CONVERSATION_ID"):
        val = os.environ.get(env_name, "").strip()
        if val:
            meta = query_agy_conversation_meta(val)
            parent_id = (meta.get("metadata") or {}).get("parentConversationId")
            return parent_id or val
    candidates: list[str] = [os.getcwd()]
    if hints:
        candidates.extend(h for h in hints if h)
    for item in candidates:
        m = CONV_UUID_RE.search(str(item))
        if m:
            return m.group(1)
    return None


def now_ms() -> int:
    return int(time.time() * 1000)


class RunTraceRecorder:
    """Process-local recorder and checkpoint manager for an OpenRouter subagent or task."""

    def __init__(
        self,
        *,
        kind: str,
        role: str,
        model: str,
        prompt_preview: str,
        cwd: str | None = None,
        conversation_id: str | None = None,
        subagent_conversation_id: str | None = None,
        run_id: str | None = None,
        data_dir: pathlib.Path | None = None,
        files_attached: list[str] | None = None,
        verify_cmd: str | None = None,
        wave_id: str | None = None,
        existing_state: dict[str, Any] | None = None,
    ) -> None:
        self.base_dir = (data_dir or default_data_dir()) / "runs"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        self.run_id = run_id or f"or-{ts}-{uuid.uuid4().hex[:8]}"
        self.summary_path = self.base_dir / f"{self.run_id}.json"
        self.events_path = self.base_dir / f"{self.run_id}.events.jsonl"
        self.messages_path = self.base_dir / f"{self.run_id}.messages.json"
        self._t0 = time.monotonic()
        self._prior_elapsed_ms = int((existing_state or {}).get("elapsedMs") or 0)
        self._last_flush = 0.0
        self._seq = 0

        self.state: dict[str, Any]
        if existing_state is not None:
            if self.events_path.exists():
                self._seq = sum(
                    1
                    for ln in self.events_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                )
            self.state = dict(existing_state)
            self.state["pid"] = os.getpid()
            self.state["status"] = "starting"
            self.state["completedAt"] = None
            self.state["error"] = None
            self.state["phaseDetail"] = "Resuming from checkpoint"
            if subagent_conversation_id:
                self.state["subagentConversationId"] = subagent_conversation_id
            if verify_cmd:
                self.state["verifyCmd"] = verify_cmd
            self.flush(force=True)
            self.append_event(
                "run_resumed",
                {"turn": self.state.get("turn", 1), "maxTurns": self.state.get("maxTurns", 35)},
            )
            return

        started = now_ms()
        self.state = {
            "runId": self.run_id,
            "kind": kind,
            "role": role or model,
            "model": model,
            "resolvedModel": model,
            "provider": None,
            "stickyProvider": None,
            "status": "starting",
            "phaseDetail": "Initializing OpenRouter request",
            "conversationId": conversation_id,
            "subagentConversationId": subagent_conversation_id,
            "waveId": wave_id,
            "cwd": cwd or os.getcwd(),
            "pid": os.getpid(),
            "startedAt": started,
            "updatedAt": started,
            "completedAt": None,
            "elapsedMs": 0,
            "turn": 1,
            "maxTurns": 1,
            "continuations": 0,
            "compactedBlocks": 0,
            "promptTokens": 0,
            "completionTokens": 0,
            "reasoningTokens": 0,
            "cachedTokens": 0,
            "totalTokens": 0,
            "costUsd": 0.0,
            "generationIds": [],
            "finishReason": None,
            "verifyCmd": verify_cmd,
            "verifyPassed": None,
            "verifyOutput": None,
            "canResume": False,
            "filesAttached": list(files_attached or []),
            "filesTouched": [],
            "toolCallCount": 0,
            "promptPreview": (prompt_preview or "")[:1500],
            "liveReasoning": "",
            "liveContent": "",
            "error": None,
        }
        self.flush(force=True)
        self.append_event(
            "run_started",
            {
                "role": self.state["role"],
                "model": model,
                "kind": kind,
                "cwd": self.state["cwd"],
                "subagentConversationId": subagent_conversation_id,
                "verifyCmd": verify_cmd,
                "filesAttached": self.state["filesAttached"],
                "promptPreview": self.state["promptPreview"],
            },
        )

    @classmethod
    def load_for_resume(
        cls,
        run_id: str,
        data_dir: pathlib.Path | None = None,
        subagent_conversation_id: str | None = None,
    ) -> tuple[RunTraceRecorder, list[dict[str, Any]]]:
        base = (data_dir or default_data_dir()) / "runs"
        summary_file = base / f"{run_id}.json"
        messages_file = base / f"{run_id}.messages.json"
        if not summary_file.exists() or not messages_file.exists():
            raise FileNotFoundError(
                f"Cannot resume '{run_id}': checkpoint files not found in {base}"
            )
        state = json.loads(summary_file.read_text(encoding="utf-8"))
        messages = json.loads(messages_file.read_text(encoding="utf-8"))
        rec = cls(
            kind=state.get("kind", "subagent"),
            role=state.get("role", run_id),
            model=state.get("model", ""),
            prompt_preview=state.get("promptPreview", ""),
            cwd=state.get("cwd"),
            conversation_id=state.get("conversationId"),
            subagent_conversation_id=subagent_conversation_id or state.get("subagentConversationId"),
            run_id=run_id,
            data_dir=data_dir,
            existing_state=state,
        )
        return rec, messages

    def save_checkpoint(self, messages: list[dict[str, Any]], args_meta: dict[str, Any] | None = None) -> None:
        tmp = self.messages_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(messages, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.messages_path)
        self.state["canResume"] = True
        if args_meta:
            self.state["resumeMeta"] = args_meta

    def append_event(self, event_type: str, data: dict[str, Any]) -> None:
        self._seq += 1
        record = {
            "seq": self._seq,
            "ts": now_ms(),
            "type": event_type,
            **data,
        }
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def touch_file(self, path: str, action: str = "write") -> None:
        norm = str(pathlib.Path(path).expanduser().resolve())
        existing = self.state["filesTouched"]
        if not any(item.get("path") == norm and item.get("action") == action for item in existing):
            existing.append({"path": norm, "action": action, "ts": now_ms()})

    def update_stream(
        self,
        *,
        status: str | None = None,
        phase_detail: str | None = None,
        reasoning_text: str | None = None,
        content_text: str | None = None,
        resolved_model: str | None = None,
        provider: str | None = None,
        force: bool = False,
    ) -> None:
        if status:
            self.state["status"] = status
        if phase_detail is not None:
            self.state["phaseDetail"] = phase_detail
        if resolved_model:
            self.state["resolvedModel"] = resolved_model
        if provider:
            self.state["provider"] = provider
        if reasoning_text is not None:
            self.state["liveReasoning"] = reasoning_text[-16000:]
        if content_text is not None:
            self.state["liveContent"] = content_text[-24000:]
        self.flush(force=force)

    def add_generation_usage(
        self,
        *,
        generation_id: str | None = None,
        resolved_model: str | None = None,
        provider: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        reasoning_chars_fallback: int = 0,
        cached_tokens: int | None = None,
        cost_usd: float | None = None,
        finish_reason: str | None = None,
    ) -> None:
        if generation_id and generation_id not in self.state["generationIds"]:
            self.state["generationIds"].append(generation_id)
        if resolved_model:
            self.state["resolvedModel"] = resolved_model
        if provider:
            self.state["provider"] = provider
        if isinstance(prompt_tokens, int):
            self.state["promptTokens"] += prompt_tokens
        if isinstance(completion_tokens, int):
            self.state["completionTokens"] += completion_tokens
        if isinstance(reasoning_tokens, int) and reasoning_tokens > 0:
            self.state["reasoningTokens"] += reasoning_tokens
        elif reasoning_chars_fallback > 0:
            self.state["reasoningTokens"] += max(1, reasoning_chars_fallback // 4)
        if isinstance(cached_tokens, int) and cached_tokens > 0:
            self.state["cachedTokens"] = int(self.state.get("cachedTokens") or 0) + cached_tokens
        self.state["totalTokens"] = self.state["promptTokens"] + self.state["completionTokens"]
        if isinstance(cost_usd, (int, float)):
            self.state["costUsd"] = round(float(self.state["costUsd"]) + float(cost_usd), 8)
        if finish_reason:
            self.state["finishReason"] = finish_reason
        self.flush(force=True)

    def finish(self, status: str, *, error: str | None = None, phase_detail: str | None = None) -> None:
        ts = now_ms()
        self.state["status"] = status
        self.state["completedAt"] = ts
        self.state["updatedAt"] = ts
        self.state["elapsedMs"] = self._prior_elapsed_ms + int((time.monotonic() - self._t0) * 1000)
        if error:
            self.state["error"] = error[:4000]
        elif status == "completed":
            self.state["error"] = None
        if phase_detail is not None:
            self.state["phaseDetail"] = phase_detail
        self.flush(force=True)
        self.append_event(
            "run_finished",
            {
                "status": status,
                "elapsedMs": self.state["elapsedMs"],
                "promptTokens": self.state["promptTokens"],
                "completionTokens": self.state["completionTokens"],
                "reasoningTokens": self.state["reasoningTokens"],
                "cachedTokens": self.state.get("cachedTokens", 0),
                "costUsd": self.state["costUsd"],
                "verifyPassed": self.state.get("verifyPassed"),
                "finishReason": self.state["finishReason"],
                "error": self.state["error"],
            },
        )

    def flush(self, *, force: bool = False) -> None:
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_flush) < 0.25:
            return
        self._last_flush = now_mono
        self.state["updatedAt"] = now_ms()
        self.state["elapsedMs"] = self._prior_elapsed_ms + int((now_mono - self._t0) * 1000)
        tmp_path = self.summary_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.summary_path)
