#!/usr/bin/env python3
"""Agentic OpenRouter subagent runner v1.3.

Supports TWO seamless execution modes:
1. Native Antigravity Subagent Mode (`or-agent --from-agy-subagent`):
   - Invoked inside Antigravity's native `openrouter` / `openrouter-research` custom subagents
     (spawned via `invoke_subagent` and messaged via `send_message` or the Side Panel chat box).
   - Reads the exact incoming prompt from `$ANTIGRAVITY_CONVERSATION_ID`'s transcript (zero
     shell-escaping issues, zero prompt re-typing overhead).
   - Automatically resumes the OpenRouter checkpoint on Turn 2+ (`send_message` or user follow-up).
   - Streams crisp, real-time step-by-step progress (`Thinking`, `Tool`, `Verify`) directly into
     the native Antigravity Subagent Side Panel tab AND into the OpenRouter Agents telemetry store.
2. Standalone / Parallel CLI & MCP Mode (`or-agent -m <model> -p ...` / `--parallel-spec`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import logging
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_resolver import resolve_model_slug, set_default_model
from or_task import OPENROUTER_CHAT_URL, resolve_api_key
from trace_store import (
    RunTraceRecorder,
    detect_conversation_id,
    extract_latest_subagent_turn,
    load_conv_session,
    query_agy_conversation_meta,
    save_conv_session,
)

SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".pytest_cache", "dist", ".next", "coverage"}
OUTLINE_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+def|def|class|function|async\s+function|interface|type|enum|const\s+[A-Za-z0-9_]+\s*=)\b"
)
DIRECTIVE_LINE_RE = re.compile(
    r"^(model|verify|verify[-_]cmd|reasoning|cwd|read[-_]only|max[-_]turns)\s*:\s*(.+)$",
    re.IGNORECASE,
)
INLINE_SLUG_RE = re.compile(
    r"\b((?:~?[a-z0-9-]+)/(?:[a-z0-9][a-z0-9._-]+(?::(?:online|nitro|floor|free))?))\b",
    re.IGNORECASE,
)
KNOWN_MODEL_ORGS = {
    "deepseek", "~deepseek", "openai", "~openai", "anthropic", "~anthropic",
    "google", "~google", "moonshotai", "z-ai", "qwen", "meta-llama", "mistralai",
    "x-ai", "minimax", "bytedance-seed", "typesafe", "cohere", "nvidia",
}


def parse_prompt_directives(raw_prompt: str) -> tuple[dict[str, str], str]:
    """Extract optional leading `Key: value` directives from an invoke_subagent Prompt."""
    directives: dict[str, str] = {}
    lines = raw_prompt.splitlines()
    body_start = 0
    for idx, line in enumerate(lines[:8]):
        stripped = line.strip()
        if not stripped:
            if directives:
                body_start = idx + 1
                break
            continue
        m = DIRECTIVE_LINE_RE.match(stripped)
        if m:
            key = m.group(1).lower().replace("_", "-")
            directives[key] = m.group(2).strip().strip("`\"'")
            body_start = idx + 1
        else:
            break

    body = "\n".join(lines[body_start:]).strip() if directives else raw_prompt.strip()
    if "model" not in directives:
        # Check first 500 chars for an explicit OpenRouter author/slug mention (e.g. deepseek/deepseek-v4.1-flash-1017)
        for m_slug in INLINE_SLUG_RE.finditer(raw_prompt[:500]):
            cand = m_slug.group(1)
            org = cand.split("/", 1)[0].lower()
            if org in KNOWN_MODEL_ORGS:
                directives["model"] = cand
                break
    return directives, (body or raw_prompt.strip())


def resolve_scoped_path(workspace: pathlib.Path, raw_path: str) -> pathlib.Path:
    p = pathlib.Path(raw_path).expanduser()
    target = (workspace / p).resolve() if not p.is_absolute() else p.resolve()
    try:
        target.relative_to(workspace)
    except ValueError as exc:
        raise ValueError(f"Path '{raw_path}' resolves outside workspace root '{workspace}'") from exc
    return target


def build_tool_schemas(*, read_only: bool, allow_shell: bool) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": (
                    "Read lines from one or more workspace files in a single call. "
                    "Pass `path` (plus optional `start_line`/`end_line`, default 600 lines, max 1500) "
                    "OR `files` array to batch-read multiple files in one turn."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to workspace"},
                        "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                        "end_line": {"type": "integer", "description": "1-based inclusive end line (default start+599)"},
                        "files": {
                            "type": "array",
                            "description": "Optional batch of files to read in one call",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "start_line": {"type": "integer"},
                                    "end_line": {"type": "integer"},
                                },
                                "required": ["path"],
                            },
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "file_outline",
                "description": "Fast structural outline (classes, functions, types, exports with exact line numbers) for one or more files. Use this before reading large files!",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Single file path"},
                        "paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Multiple file paths to outline in one call",
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and subdirectories at a workspace path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path relative to workspace (default '.')"}
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Regex search across workspace files with optional glob filter and context lines.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Python regex pattern"},
                        "path": {"type": "string", "description": "Subdirectory or file path (default '.')"},
                        "glob": {"type": "string", "description": "Optional filename glob, e.g. '*.py' or '*.ts'"},
                        "context_lines": {"type": "integer", "description": "Context lines around each match (0-5, default 0)"},
                        "max_hits": {"type": "integer", "description": "Maximum matches to return (default 60, max 200)"},
                    },
                    "required": ["pattern"],
                },
            },
        },
    ]
    if not read_only:
        tools.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "description": "Create or overwrite a complete file inside the workspace (one file per call; never truncate).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Relative path inside workspace"},
                                "content": {"type": "string", "description": "Complete file contents"},
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "description": (
                            "Replace an exact contiguous text block in an existing workspace file. "
                            "Fails safely if `target` matches multiple locations unless `replace_all=true`."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Relative path inside workspace"},
                                "target": {"type": "string", "description": "Exact existing text to replace (alias: old_string)"},
                                "replacement": {"type": "string", "description": "New text (alias: new_string)"},
                                "replace_all": {"type": "boolean", "description": "Set true only when intentionally replacing every occurrence"},
                            },
                            "required": ["path"],
                        },
                    },
                },
            ]
        )
    if allow_shell:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run a shell command (pytest, vitest, tsc, ruff, git diff) inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to execute"},
                            "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 90, max 240)"},
                        },
                        "required": ["command"],
                    },
                },
            }
        )
    return tools


def _read_one_slice(workspace: pathlib.Path, raw_path: str, start_raw: Any, end_raw: Any, recorder: RunTraceRecorder) -> str:
    target = resolve_scoped_path(workspace, raw_path)
    if not target.is_file():
        return f"Error: File does not exist: {raw_path}"
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, int(start_raw or 1))
    default_end = start + 599
    end = min(len(lines), int(end_raw or default_end), start + 1499)
    recorder.touch_file(str(target), action="read")
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
    rel = target.relative_to(workspace)
    return f"=== {rel} (lines {start}-{end} of {len(lines)}) ===\n" + "\n".join(numbered)


def execute_tool(
    name: str,
    args: dict[str, Any],
    *,
    workspace: pathlib.Path,
    read_only: bool,
    allow_shell: bool,
    recorder: RunTraceRecorder,
) -> tuple[str, bool]:
    try:
        if name == "read_file":
            batch = args.get("files")
            if isinstance(batch, list) and batch:
                blocks = [
                    _read_one_slice(
                        workspace,
                        str(item["path"]),
                        item.get("start_line") or item.get("offset"),
                        item.get("end_line"),
                        recorder,
                    )
                    for item in batch[:8]
                    if isinstance(item, dict) and item.get("path")
                ]
                return "\n\n".join(blocks), True
            raw_path = args.get("path") or args.get("file_path")
            if not raw_path:
                return "Error: Provide `path` or `files`.", False
            start_l = args.get("start_line") or args.get("offset") or 1
            end_l = args.get("end_line")
            if end_l is None and args.get("limit"):
                end_l = int(start_l) + int(args["limit"]) - 1
            out = _read_one_slice(workspace, str(raw_path), start_l, end_l, recorder)
            return out, not out.startswith("Error:")

        if name == "file_outline":
            paths: list[str] = []
            if args.get("path"):
                paths.append(str(args["path"]))
            if isinstance(args.get("paths"), list):
                paths.extend(str(x) for x in args["paths"])
            if not paths:
                return "Error: Provide `path` or `paths`.", False
            out_blocks: list[str] = []
            for rp in paths[:12]:
                target = resolve_scoped_path(workspace, rp)
                if not target.is_file():
                    out_blocks.append(f"=== {rp}: NOT FOUND ===")
                    continue
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                syms = [
                    f"  L{idx}: {ln.strip()[:140]}"
                    for idx, ln in enumerate(lines, 1)
                    if OUTLINE_RE.match(ln)
                ]
                rel = target.relative_to(workspace)
                out_blocks.append(
                    f"=== {rel} ({len(lines)} lines, {len(syms)} symbols) ===\n"
                    + ("\n".join(syms[:250]) if syms else "  (no top-level symbols matched)")
                )
            return "\n\n".join(out_blocks), True

        if name == "list_dir":
            target = resolve_scoped_path(workspace, str(args.get("path") or "."))
            if not target.is_dir():
                return f"Error: Directory does not exist: {args.get('path')}", False
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            lines = [
                f"{p.name}/" if p.is_dir() else f"{p.name} ({p.stat().st_size}B)"
                for p in entries[:250]
                if p.name not in {".DS_Store"}
            ]
            return "\n".join(lines) or "(empty directory)", True

        if name == "search_files":
            root = resolve_scoped_path(workspace, str(args.get("path") or "."))
            regex = re.compile(str(args.get("pattern") or args.get("query") or ""))
            glob_pat = str(args["glob"]) if args.get("glob") else None
            ctx = min(5, max(0, int(args.get("context_lines") or 0)))
            max_hits = min(200, max(1, int(args.get("max_hits") or 60)))
            hits: list[str] = []
            files_iter = [root] if root.is_file() else root.rglob("*")
            for fp in files_iter:
                if any(part in SKIP_DIRS for part in fp.parts) or not fp.is_file():
                    continue
                if glob_pat and not fnmatch.fnmatch(fp.name, glob_pat):
                    continue
                if fp.stat().st_size > 2_500_000:
                    continue
                try:
                    src_lines = fp.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    logger.debug("Skipping unreadable file during search: %s", fp)
                    continue
                rel = fp.relative_to(workspace)
                for idx, line in enumerate(src_lines):
                    if regex.search(line):
                        if ctx == 0:
                            hits.append(f"{rel}:{idx + 1}: {line[:220]}")
                        else:
                            lo = max(0, idx - ctx)
                            hi = min(len(src_lines), idx + ctx + 1)
                            snippet = "\n".join(
                                f"{rel}:{j + 1}{'>' if j == idx else ':'} {src_lines[j][:200]}"
                                for j in range(lo, hi)
                            )
                            hits.append(snippet)
                        if len(hits) >= max_hits:
                            return "\n".join(hits), True
            return "\n".join(hits) or "No matches found.", True

        if name == "write_file":
            if read_only:
                return "Error: write_file disabled in read-only mode.", False
            raw_path = args.get("path") or args.get("file_path")
            content = args.get("content")
            if content is None:
                content = args.get("text") if args.get("text") is not None else args.get("contents")
            if not raw_path or content is None:
                return "Error: write_file requires `path` and `content`.", False
            target = resolve_scoped_path(workspace, str(raw_path))
            text_str = str(content)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text_str, encoding="utf-8")
            recorder.touch_file(str(target), action="write")
            rel = target.relative_to(workspace)
            return f"Wrote {len(text_str):,} chars ({len(text_str.splitlines())} lines) to {rel}", True

        if name == "edit_file":
            if read_only:
                return "Error: edit_file disabled in read-only mode.", False
            raw_path = args.get("path") or args.get("file_path")
            needle = (
                args.get("target")
                if args.get("target") is not None
                else args.get("old_string")
                if args.get("old_string") is not None
                else args.get("old_str")
                if args.get("old_str") is not None
                else args.get("search")
            )
            replacement = (
                args.get("replacement")
                if args.get("replacement") is not None
                else args.get("new_string")
                if args.get("new_string") is not None
                else args.get("new_str")
                if args.get("new_str") is not None
                else args.get("replace")
            )
            if not raw_path or needle is None or replacement is None:
                return "Error: edit_file requires `path`, `target` (or `old_string`), and `replacement` (or `new_string`).", False
            target = resolve_scoped_path(workspace, str(raw_path))
            if not target.is_file():
                return f"Error: File does not exist: {raw_path}", False
            existing = target.read_text(encoding="utf-8")
            needle_s = str(needle)
            repl_s = str(replacement)
            if needle_s not in existing:
                return (
                    f"Error: Target text not found in {target.relative_to(workspace)}. "
                    "Use `read_file` around the target lines to get exact whitespace."
                ), False
            count = existing.count(needle_s)
            replace_all = bool(args.get("replace_all", False))
            if count > 1 and not replace_all:
                match_lines: list[int] = []
                pos = 0
                while True:
                    idx = existing.find(needle_s, pos)
                    if idx == -1:
                        break
                    match_lines.append(existing.count("\n", 0, idx) + 1)
                    pos = idx + max(1, len(needle_s))
                return (
                    f"Error: Target matched {count} locations in {target.relative_to(workspace)} "
                    f"(at lines {match_lines[:10]}). Include 2-3 surrounding context lines to make `target` unique, "
                    "or pass `replace_all: true` if every occurrence should change."
                ), False
            updated = existing.replace(needle_s, repl_s) if replace_all else existing.replace(needle_s, repl_s, 1)
            target.write_text(updated, encoding="utf-8")
            recorder.touch_file(str(target), action="edit")
            replaced_n = count if replace_all else 1
            return f"Replaced {replaced_n} occurrence(s) in {target.relative_to(workspace)}", True

        if name == "run_command":
            if not allow_shell:
                return "Error: run_command is disabled unless --allow-shell is passed.", False
            cmd = str(args.get("command") or args.get("cmd") or "")
            if not cmd.strip():
                return "Error: Empty command.", False
            timeout_s = min(240, max(5, int(args.get("timeout_sec") or args.get("timeout") or 90)))
            # Strip sensitive API keys from child shell env unless explicitly needed, and redact any leaked env values from output
            SENSITIVE_SUFFIXES = ("_API_KEY", "_SECRET", "_TOKEN", "_PASSWORD", "_DSN")
            secret_values = [
                v for k, v in os.environ.items()
                if len(v) >= 12 and (k.endswith(SENSITIVE_SUFFIXES) or k.startswith("sk-"))
            ]
            child_env = {
                k: v for k, v in os.environ.items()
                if k not in {"OPENROUTER_API_KEY", "ANTIGRAVITY_CSRF_TOKEN"}
            }
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(workspace),
                env=child_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            combined = (proc.stdout or "") + (("\n--- stderr ---\n" + proc.stderr) if proc.stderr else "")
            for sv in secret_values:
                if sv and sv in combined:
                    combined = combined.replace(sv, "<REDACTED_SECRET>")
            if len(combined) > 14000:
                combined = combined[:7000] + "\n...[middle truncated]...\n" + combined[-7000:]
            return f"Exit code: {proc.returncode}\n{combined.strip()}", proc.returncode == 0

        return f"Error: Unknown tool '{name}'", False
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, re.error) as exc:
        return f"Error executing {name}: {exc}", False


def build_compacted_wire_messages(
    messages: list[dict[str, Any]],
    *,
    keep_recent_messages: int = 16,
    max_old_tool_chars: int = 1600,
) -> tuple[list[dict[str, Any]], int]:
    cutoff = len(messages) - keep_recent_messages
    if cutoff <= 2:
        return messages, 0
    wire: list[dict[str, Any]] = []
    compacted_count = 0
    for idx, msg in enumerate(messages):
        if (
            idx < cutoff
            and msg.get("role") == "tool"
            and isinstance(msg.get("content"), str)
            and len(msg["content"]) > max_old_tool_chars
        ):
            raw = msg["content"]
            head = raw[:800]
            tail = raw[-450:]
            omitted = len(raw) - len(head) - len(tail)
            compacted = dict(msg)
            compacted["content"] = (
                f"{head}\n...[compacted {omitted:,} chars from earlier turn; re-read if exact middle lines needed]...\n{tail}"
            )
            wire.append(compacted)
            compacted_count += 1
        else:
            wire.append(msg)
    return wire, compacted_count


def stream_agent_step(
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
    recorder: RunTraceRecorder,
    turn_idx: int,
) -> dict[str, Any]:
    req_body = dict(payload)
    req_body["stream"] = True
    req_body["usage"] = {"include": True}

    req = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=json.dumps(req_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "User-Agent": "Antigravity-OpenRouter-Agent/1.3",
            "HTTP-Referer": "https://antigravity.google",
            "X-Title": "Google Antigravity OpenRouter Subagent",
        },
        method="POST",
    )

    gen_id: str | None = None
    resolved_model: str = payload["model"]
    provider: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            data = json.loads(resp.read().decode("utf-8"))
            if "error" in data:
                raise RuntimeError(json.dumps(data["error"]))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            prompt_details = usage.get("prompt_tokens_details") or {}
            r_txt = msg.get("reasoning") or msg.get("reasoning_content") or ""
            recorder.add_generation_usage(
                generation_id=data.get("id"),
                resolved_model=data.get("model", resolved_model),
                provider=data.get("provider"),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=details.get("reasoning_tokens"),
                reasoning_chars_fallback=len(r_txt),
                cached_tokens=prompt_details.get("cached_tokens"),
                cost_usd=usage.get("cost"),
                finish_reason=choice.get("finish_reason"),
            )
            return {
                "generation_id": data.get("id"),
                "resolved_model": data.get("model", resolved_model),
                "provider": data.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "reasoning": r_txt,
                "content": msg.get("content") or "",
                "tool_calls": msg.get("tool_calls") or [],
            }

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                raise RuntimeError(json.dumps(chunk["error"]))
            if chunk.get("id"):
                gen_id = chunk["id"]
            if chunk.get("model"):
                resolved_model = chunk["model"]
            if chunk.get("provider"):
                provider = chunk["provider"]
            if chunk.get("usage"):
                usage = chunk["usage"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            r_piece = delta.get("reasoning") or delta.get("reasoning_content") or ""
            c_piece = delta.get("content") or ""
            if r_piece:
                reasoning_parts.append(r_piece)
                recorder.update_stream(
                    status="thinking",
                    phase_detail=f"Turn {turn_idx}: thinking ({sum(len(x) for x in reasoning_parts):,} chars)",
                    reasoning_text="".join(reasoning_parts),
                    resolved_model=resolved_model,
                    provider=provider,
                )
            if c_piece:
                content_parts.append(c_piece)
                recorder.update_stream(
                    status="streaming",
                    phase_detail=f"Turn {turn_idx}: responding ({sum(len(x) for x in content_parts):,} chars)",
                    content_text="".join(content_parts),
                    resolved_model=resolved_model,
                    provider=provider,
                )
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": tc.get("id") or f"call_{turn_idx}_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]
                recorder.update_stream(
                    status="tool_call",
                    phase_detail=f"Turn {turn_idx}: preparing {entry['function']['name'] or 'tool'}()",
                    resolved_model=resolved_model,
                    provider=provider,
                )

    details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    r_full = "".join(reasoning_parts)
    recorder.add_generation_usage(
        generation_id=gen_id,
        resolved_model=resolved_model,
        provider=provider,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        reasoning_tokens=details.get("reasoning_tokens"),
        reasoning_chars_fallback=len(r_full),
        cached_tokens=prompt_details.get("cached_tokens"),
        cost_usd=usage.get("cost"),
        finish_reason=finish_reason,
    )
    tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    return {
        "generation_id": gen_id,
        "resolved_model": resolved_model,
        "provider": provider,
        "finish_reason": finish_reason,
        "reasoning": r_full,
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
    }


def _emit_live(enabled: bool, line: str) -> None:
    if enabled:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def run_single_subagent(args: argparse.Namespace) -> dict[str, Any]:
    api_key = resolve_api_key()
    live_log = bool(getattr(args, "live_log", False) or getattr(args, "from_agy_subagent", False))
    subagent_conv_id = os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip() or None
    incoming_step_index: int | None = None
    parent_recipient_id: str | None = None

    if getattr(args, "from_agy_subagent", False):
        if not subagent_conv_id:
            raise SystemExit("Error: --from-agy-subagent requires ANTIGRAVITY_CONVERSATION_ID in environment.")
        turn_info = extract_latest_subagent_turn(subagent_conv_id)
        if not turn_info or not turn_info.get("prompt"):
            raise SystemExit(f"Error: Could not find incoming prompt in transcript for subagent {subagent_conv_id}.")
        incoming_step_index = int(turn_info.get("step_index") or 0)
        parent_recipient_id = turn_info.get("parent_conversation_id")
        raw_prompt = str(turn_info["prompt"])
        directives, clean_prompt = parse_prompt_directives(raw_prompt)

        # Check if this native Antigravity subagent already has an active OpenRouter session (Turn 2+ via send_message / user chat!)
        prior_sess = load_conv_session(subagent_conv_id)
        if prior_sess and prior_sess.get("runId") and int(prior_sess.get("lastStepIndex", -1)) < incoming_step_index:
            args.resume = prior_sess["runId"]
            args.prompt = clean_prompt
            if directives.get("model"):
                args.model = resolve_model_slug(directives["model"], api_key)
            if directives.get("verify") or directives.get("verify-cmd"):
                args.verify_cmd = directives.get("verify") or directives.get("verify-cmd")
        else:
            meta = query_agy_conversation_meta(subagent_conv_id)
            parent_id = turn_info.get("parent_conversation_id") or (meta.get("metadata") or {}).get("parentConversationId")
            agy_title = (meta.get("annotations") or {}).get("title") or (meta.get("state") or {}).get("summary")
            if agy_title and args.role == "OpenRouter Subagent":
                args.role = agy_title
            args.conversation_id = args.conversation_id or parent_id or subagent_conv_id
            args.model = resolve_model_slug(args.model or directives.get("model"), api_key)
            args.prompt = clean_prompt
            if directives.get("cwd") and args.cwd == ".":
                args.cwd = directives["cwd"]
            if directives.get("verify") or directives.get("verify-cmd"):
                args.verify_cmd = args.verify_cmd or directives.get("verify") or directives.get("verify-cmd")
            if directives.get("reasoning") and not args.reasoning:
                args.reasoning = directives["reasoning"].lower()
            if directives.get("max-turns") and not args.max_turns:
                args.max_turns = int(directives["max-turns"])
            if directives.get("read-only", "").lower() in {"true", "1", "yes"}:
                args.read_only = True
            if not args.read_only:
                args.allow_shell = True

    if args.resume:
        recorder, messages = RunTraceRecorder.load_for_resume(
            args.resume,
            subagent_conversation_id=subagent_conv_id,
        )
        meta = recorder.state.get("resumeMeta") or {}
        workspace = pathlib.Path(
            args.cwd if args.cwd != "." else (recorder.state.get("cwd") or ".")
        ).expanduser().resolve()
        model = resolve_model_slug(args.model or recorder.state.get("model"), api_key)
        read_only = bool(args.read_only or meta.get("read_only", False))
        allow_shell = bool(args.allow_shell or meta.get("allow_shell", False) or not read_only)
        verify_cmd = args.verify_cmd or recorder.state.get("verifyCmd")
        start_turn = int(recorder.state.get("turn") or 1) + 1
        extra_turns = args.max_turns or 25
        total_max_turns = start_turn + extra_turns - 1
        recorder.state["maxTurns"] = total_max_turns
        if verify_cmd:
            recorder.state["verifyCmd"] = verify_cmd
        if args.prompt:
            messages.append({"role": "user", "content": args.prompt})
        else:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Continue from your checkpoint (you now have {extra_turns} additional turns). "
                        "Do not re-read files already in your history unless edited externally; finish remaining edits/tests and summarize."
                    ),
                }
            )
        _emit_live(live_log, f"▶ Resuming OpenRouter Subagent `{recorder.run_id}` · model `{model}` · cwd `{workspace}`")
    else:
        model = resolve_model_slug(args.model, api_key)
        workspace = pathlib.Path(args.cwd).expanduser().resolve()
        if not workspace.is_dir():
            raise SystemExit(f"Error: Workspace directory does not exist: {workspace}")

        prompt_parts: list[str] = []
        if args.prompt == "-":
            prompt_parts.append(sys.stdin.read())
        elif args.prompt:
            prompt_parts.append(args.prompt)
        if args.prompt_file:
            prompt_parts.append(pathlib.Path(args.prompt_file).expanduser().read_text(encoding="utf-8"))
        task_brief = "\n\n".join(p for p in prompt_parts if p).strip()
        if not task_brief:
            raise SystemExit("Error: Provide --prompt, --prompt-file, or --from-agy-subagent.")

        preload_blocks: list[str] = []
        attached_paths: list[str] = []
        for raw_f in args.file:
            fp = pathlib.Path(raw_f).expanduser()
            fp = (workspace / fp).resolve() if not fp.is_absolute() else fp.resolve()
            if not fp.is_file():
                raise SystemExit(f"Error: Preloaded file not found: {raw_f}")
            attached_paths.append(str(fp))
            preload_blocks.append(
                f'<reference_file path="{fp}">\n{fp.read_text(encoding="utf-8", errors="replace")}\n</reference_file>'
            )

        conv_id = detect_conversation_id(
            args.conversation_id,
            hints=[str(workspace), args.prompt_file, args.out, *attached_paths],
        )
        read_only = args.read_only
        allow_shell = args.allow_shell or bool(args.verify_cmd)
        verify_cmd = args.verify_cmd
        start_turn = 1
        total_max_turns = args.max_turns or 35

        recorder = RunTraceRecorder(
            kind="subagent",
            role=args.role,
            model=model,
            prompt_preview=task_brief,
            cwd=str(workspace),
            conversation_id=conv_id,
            subagent_conversation_id=subagent_conv_id,
            files_attached=attached_paths,
            verify_cmd=verify_cmd,
            wave_id=args.wave_id,
        )
        recorder.state["maxTurns"] = total_max_turns
        recorder.flush(force=True)
        _emit_live(
            live_log,
            f"▶ OpenRouter Subagent `{args.role}` · model `{model}` · workspace `{workspace}`"
            + (f" · verify `{verify_cmd}`" if verify_cmd else ""),
        )

        default_sys = (
            f"You are '{args.role}', an autonomous subagent working inside `{workspace}`.\n"
            "Work efficiently:\n"
            "- Batch multiple independent tool calls (`file_outline`, `read_file` with `files=[...]`, `search_files`) in a SINGLE turn rather than reading one snippet per turn.\n"
            "- Use `file_outline` on large files (>500 lines) first so you jump straight to exact line ranges with `read_file` instead of running `sed`/`grep` shell commands.\n"
            "- Never use placeholders, ellipses, or partial stubs when calling `write_file` or `edit_file`. Write one file per `write_file` call.\n"
            + (f"- Required exit check: `{verify_cmd}` must pass before completion.\n" if verify_cmd else "")
            + "When complete, provide a concise, high-signal Markdown report referencing modified files as `[basename](file:///absolute/path)`."
        )
        if args.system:
            default_sys += "\n\n" + args.system.strip()

        user_msg = task_brief
        if preload_blocks:
            user_msg += "\n\n" + "\n\n".join(preload_blocks)

        messages = [
            {"role": "system", "content": default_sys},
            {"role": "user", "content": user_msg},
        ]

    # Bind native Antigravity subagent conversation ID -> run_id for seamless multi-turn send_message!
    if subagent_conv_id:
        save_conv_session(
            subagent_conv_id,
            {
                "runId": recorder.run_id,
                "model": model,
                "cwd": str(workspace),
                "lastStepIndex": incoming_step_index if incoming_step_index is not None else 0,
            },
        )

    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        recorder.finish("stopped", error=f"Terminated by signal {signum}", phase_detail="Stopped by Antigravity")
        sys.exit(130)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _handle_stop_signal)
        except (OSError, ValueError, RuntimeError):
            logger.debug("Unable to register signal handler for %s", sig)

    tools = build_tool_schemas(read_only=read_only, allow_shell=allow_shell)
    sticky_provider: str | None = recorder.state.get("stickyProvider")
    final_summary = ""
    budget_warned = False

    try:
        for turn in range(start_turn, total_max_turns + 1):
            recorder.state["turn"] = turn
            remaining = total_max_turns - turn
            if remaining == 2 and not budget_warned and total_max_turns >= 8:
                budget_warned = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[System Turn-Budget Notice: 3 tool turns remaining. "
                            "Finish any pending edits, run final verification now, and prepare your summary.]"
                        ),
                    }
                )

            wire_msgs, compacted_n = build_compacted_wire_messages(messages)
            recorder.state["compactedBlocks"] = compacted_n
            recorder.update_stream(
                status="thinking",
                phase_detail=f"Turn {turn}/{total_max_turns}: querying {model}"
                + (f" ({sticky_provider})" if sticky_provider else ""),
                force=True,
            )

            payload: dict[str, Any] = {
                "model": model,
                "messages": wire_msgs,
                "tools": tools,
                "parallel_tool_calls": True,
            }
            if args.max_tokens is not None:
                payload["max_tokens"] = args.max_tokens
            if args.reasoning:
                payload["reasoning"] = {"effort": args.reasoning}

            if args.provider_only:
                payload["provider"] = {
                    "only": [p.strip() for p in args.provider_only.split(",") if p.strip()],
                    "allow_fallbacks": False,
                }
            elif sticky_provider and not args.no_sticky_provider:
                payload["provider"] = {"order": [sticky_provider], "allow_fallbacks": True}

            step = stream_agent_step(api_key, payload, args.timeout, recorder, turn)

            if step.get("provider") and not sticky_provider and not args.no_sticky_provider:
                sticky_provider = step["provider"]
                recorder.state["stickyProvider"] = sticky_provider

            if step.get("reasoning"):
                one_line_thought = " ".join(step["reasoning"].strip().split())[:160]
                _emit_live(
                    live_log,
                    f"🧠 [Turn {turn}/{total_max_turns} · {step.get('provider') or 'OpenRouter'}] {one_line_thought}...",
                )

            recorder.append_event(
                "llm_turn",
                {
                    "turn": turn,
                    "generationId": step["generation_id"],
                    "provider": step["provider"],
                    "finishReason": step["finish_reason"],
                    "reasoningPreview": (step["reasoning"] or "")[-2500:],
                    "contentPreview": (step["content"] or "")[-2500:],
                    "toolCallNames": [tc["function"]["name"] for tc in step["tool_calls"]],
                },
            )

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": step["content"] or ""}
            if step["tool_calls"]:
                assistant_msg["tool_calls"] = step["tool_calls"]
            messages.append(assistant_msg)
            recorder.save_checkpoint(
                messages,
                {"read_only": read_only, "allow_shell": allow_shell, "reasoning": args.reasoning},
            )

            if step["finish_reason"] == "length" and not step["tool_calls"]:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous turn hit max_tokens. Continue with smaller, atomic tool calls "
                            "(one file per `write_file` / `edit_file`)."
                        ),
                    }
                )
                continue

            if not step["tool_calls"]:
                if verify_cmd and turn < total_max_turns:
                    _emit_live(live_log, f"🧪 [Verify Gate] Running `{verify_cmd}` ...")
                    recorder.update_stream(
                        status="tool_call",
                        phase_detail=f"Running verification gate: {verify_cmd[:60]}",
                        force=True,
                    )
                    v_obs, v_ok = execute_tool(
                        "run_command",
                        {"command": verify_cmd, "timeout_sec": 180},
                        workspace=workspace,
                        read_only=read_only,
                        allow_shell=True,
                        recorder=recorder,
                    )
                    recorder.state["verifyPassed"] = v_ok
                    recorder.state["verifyOutput"] = v_obs[-3000:]
                    recorder.append_event(
                        "verify_gate",
                        {"turn": turn, "ok": v_ok, "command": verify_cmd, "resultPreview": v_obs[:1800]},
                    )
                    _emit_live(live_log, f"   ↳ Verify Gate: {'PASS ✓' if v_ok else 'FAIL ✗'}")
                    if not v_ok:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[Verification Gate Failed (`{verify_cmd}`) — fix the failure below and re-verify before finishing]\n"
                                    f"{v_obs}"
                                ),
                            }
                        )
                        recorder.save_checkpoint(
                            messages,
                            {"read_only": read_only, "allow_shell": allow_shell, "reasoning": args.reasoning},
                        )
                        continue

                final_summary = step["content"] or ""
                recorder.update_stream(content_text=final_summary, force=True)
                recorder.finish("completed", phase_detail=f"Completed in {turn} turn(s)")
                break

            for tc in step["tool_calls"]:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"]["arguments"] or "{}"
                recorder.state["toolCallCount"] += 1
                recorder.update_stream(
                    status="tool_call",
                    phase_detail=f"Turn {turn}: running {fn_name}()",
                    force=True,
                )
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError as err:
                    obs = f"Error: Malformed JSON tool arguments ({err}). Emit valid JSON arguments."
                    ok = False
                    parsed_args = {"_raw": raw_args[:400]}
                else:
                    obs, ok = execute_tool(
                        fn_name,
                        parsed_args,
                        workspace=workspace,
                        read_only=read_only,
                        allow_shell=allow_shell,
                        recorder=recorder,
                    )

                arg_hint = ""
                if isinstance(parsed_args, dict):
                    arg_hint = str(
                        parsed_args.get("path")
                        or parsed_args.get("paths")
                        or parsed_args.get("pattern")
                        or parsed_args.get("command")
                        or ""
                    )[:90]
                first_obs_line = next((ln.strip() for ln in obs.splitlines() if ln.strip()), "")[:90]
                _emit_live(
                    live_log,
                    f"🔧 [Turn {turn}/{total_max_turns}] {fn_name}({arg_hint}) → {'ok' if ok else 'ERR'}: {first_obs_line}",
                )

                safe_args_preview = {
                    k: (f"<{len(v)} chars>" if isinstance(v, str) and len(v) > 220 else v)
                    for k, v in (parsed_args.items() if isinstance(parsed_args, dict) else [])
                }
                recorder.append_event(
                    "tool_call",
                    {
                        "turn": turn,
                        "tool": fn_name,
                        "ok": ok,
                        "args": safe_args_preview,
                        "resultPreview": obs[:1500],
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": obs,
                    }
                )
            recorder.save_checkpoint(
                messages,
                {"read_only": read_only, "allow_shell": allow_shell, "reasoning": args.reasoning},
            )
        else:
            verify_note = ""
            if verify_cmd:
                v_obs, v_ok = execute_tool(
                    "run_command",
                    {"command": verify_cmd, "timeout_sec": 180},
                    workspace=workspace,
                    read_only=read_only,
                    allow_shell=True,
                    recorder=recorder,
                )
                recorder.state["verifyPassed"] = v_ok
                recorder.state["verifyOutput"] = v_obs[-3000:]
                recorder.append_event(
                    "verify_gate",
                    {"turn": total_max_turns, "ok": v_ok, "command": verify_cmd, "resultPreview": v_obs[:1800]},
                )
                verify_note = f"\n\nVerification command `{verify_cmd}` result (passed={v_ok}):\n{v_obs}"

            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"You reached max_turns={total_max_turns}.{verify_note}\n"
                        "Without calling any more tools, summarize exactly what files you created/edited, "
                        "what passed, and what (if anything) remains."
                    ),
                }
            )
            wire_msgs, _ = build_compacted_wire_messages(messages)
            wrap_payload: dict[str, Any] = {
                "model": model,
                "messages": wire_msgs,
                "reasoning": {"effort": "low"},
            }
            if sticky_provider and not args.no_sticky_provider:
                wrap_payload["provider"] = {"order": [sticky_provider], "allow_fallbacks": True}
            wrap_step = stream_agent_step(api_key, wrap_payload, args.timeout, recorder, total_max_turns + 1)
            final_summary = wrap_step.get("content") or ""
            recorder.update_stream(content_text=final_summary, force=True)
            if recorder.state.get("verifyPassed") is True:
                recorder.finish("completed", phase_detail="Completed at turn cap (verify passed)")
            else:
                recorder.finish(
                    "truncated",
                    error=f"Reached max_turns={total_max_turns}; send a follow-up message or resume `{recorder.run_id}`",
                    phase_detail=f"Paused at {total_max_turns} turns (resumable)",
                )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        recorder.finish("error", error=f"HTTP {exc.code}: {body}", phase_detail=f"HTTP {exc.code} error")
        return {"run_id": recorder.run_id, "role": recorder.state["role"], "status": "error", "error": body}
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError, RuntimeError, TimeoutError) as exc:
        recorder.finish("error", error=str(exc), phase_detail="Subagent failed")
        return {"run_id": recorder.run_id, "role": recorder.state["role"], "status": "error", "error": str(exc)}

    elapsed_s = round(recorder.state["elapsedMs"] / 1000.0, 2)
    _emit_live(
        live_log,
        f"✅ Finished ({recorder.state['status']}) in {recorder.state['turn']} turns · {elapsed_s}s · "
        f"{recorder.state['promptTokens']:,} in ({recorder.state.get('cachedTokens', 0):,} cached) / "
        f"{recorder.state['completionTokens']:,} out · ${recorder.state['costUsd']:.5f}",
    )

    report_obj = {
        "run_id": recorder.run_id,
        "parent_recipient": parent_recipient_id,
        "role": recorder.state["role"],
        "model": model,
        "resolved_model": recorder.state["resolvedModel"],
        "provider": recorder.state["provider"],
        "sticky_provider": recorder.state.get("stickyProvider"),
        "status": recorder.state["status"],
        "verify_passed": recorder.state.get("verifyPassed"),
        "can_resume": recorder.state.get("canResume", False),
        "turns": recorder.state["turn"],
        "tool_calls": recorder.state["toolCallCount"],
        "compacted_blocks": recorder.state.get("compactedBlocks", 0),
        "files_touched": recorder.state["filesTouched"],
        "prompt_tokens": recorder.state["promptTokens"],
        "cached_tokens": recorder.state.get("cachedTokens", 0),
        "completion_tokens": recorder.state["completionTokens"],
        "reasoning_tokens": recorder.state["reasoningTokens"],
        "cost_usd": recorder.state["costUsd"],
        "elapsed_s": elapsed_s,
        "summary": final_summary,
    }
    rendered_md = format_subagent_markdown(report_obj)
    if subagent_conv_id:
        reply_file = pathlib.Path(f"/tmp/or_subagent_{subagent_conv_id}_reply.md")
        reply_file.write_text(rendered_md, encoding="utf-8")
    if args.out:
        out_p = pathlib.Path(args.out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered_md, encoding="utf-8")
    return report_obj


def format_subagent_markdown(r: dict[str, Any]) -> str:
    if r.get("status") == "error" and "turns" not in r:
        return f"## {r.get('role')} (ERROR · `{r.get('run_id')}`)\n\n```\n{r.get('error')}\n```\n"
    touched_writes = [
        f"  - [{pathlib.Path(f['path']).name}](file://{f['path']}) (`{f['action']}`)"
        for f in (r.get("files_touched") or [])
        if f.get("action") in {"write", "edit"}
    ]
    touched_block = ("\n- **Modified Files**:\n" + "\n".join(touched_writes)) if touched_writes else ""
    v_str = (
        f" | **Verify**: `{'PASS' if r['verify_passed'] else 'FAIL'}`"
        if r.get("verify_passed") is not None
        else ""
    )
    return (
        f"**OpenRouter Model**: `{r.get('resolved_model')}` (provider: `{r.get('provider')}`) | "
        f"**Status**: `{r.get('status')}`{v_str} | **Turns**: {r['turns']} ({r['tool_calls']} tools, {r['elapsed_s']}s, ${r['cost_usd']:.5f})"
        f"{touched_block}\n\n"
        f"{(r.get('summary') or '').strip()}\n"
    )


def run_parallel_spec(spec_raw: str, cli_args: argparse.Namespace) -> None:
    p = pathlib.Path(spec_raw).expanduser()
    spec = json.loads(p.read_text(encoding="utf-8") if p.is_file() else spec_raw)
    slices = spec["slices"] if isinstance(spec, dict) else spec
    defaults = spec if isinstance(spec, dict) else {}
    wave_id = f"wave-{int(time.time())}"

    sub_ns_list: list[argparse.Namespace] = []
    for idx, item in enumerate(slices, 1):
        ns = argparse.Namespace(**vars(cli_args))
        ns.parallel_spec = None
        ns.from_agy_subagent = False
        ns.resume = item.get("resume")
        ns.model = item.get("model") or defaults.get("model") or cli_args.model
        ns.role = item.get("role") or f"Slice {idx}"
        ns.prompt = item.get("prompt") or ""
        ns.prompt_file = item.get("prompt_file")
        ns.system = item.get("system") or defaults.get("system") or cli_args.system
        ns.cwd = item.get("cwd") or defaults.get("cwd") or cli_args.cwd
        ns.file = list(item.get("files") or defaults.get("files") or [])
        ns.read_only = bool(item.get("read_only", defaults.get("read_only", cli_args.read_only)))
        ns.allow_shell = bool(item.get("allow_shell", defaults.get("allow_shell", cli_args.allow_shell)))
        ns.verify_cmd = item.get("verify_cmd") or defaults.get("verify_cmd") or cli_args.verify_cmd
        ns.max_turns = int(item.get("max_turns") or defaults.get("max_turns") or cli_args.max_turns or 35)
        ns.reasoning = item.get("reasoning") or defaults.get("reasoning") or cli_args.reasoning
        ns.conversation_id = item.get("conversation_id") or defaults.get("conversation_id") or cli_args.conversation_id
        ns.out = item.get("out")
        ns.wave_id = wave_id
        sub_ns_list.append(ns)

    max_workers = min(len(sub_ns_list), int(defaults.get("max_concurrency") or 6))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_single_subagent, ns) for ns in sub_ns_list]
        results = [f.result() for f in futures]

    if cli_args.format == "json":
        rendered = json.dumps({"wave_id": wave_id, "results": results}, indent=2) + "\n"
    else:
        rendered = "\n---\n\n".join(format_subagent_markdown(r) for r in results)
    if cli_args.out:
        out_p = pathlib.Path(cli_args.out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    if any(r.get("status") != "completed" for r in results):
        sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-m", "--model", help="OpenRouter model slug or fuzzy name (e.g. 'deepseek flash latest')")
    ap.add_argument("--set-default-model", help="Set persistent default OpenRouter subagent model and exit")
    ap.add_argument("--from-agy-subagent", action="store_true", help="Run as native Antigravity custom subagent bridge")
    ap.add_argument("--live-log", action="store_true", help="Stream human-readable turn/tool progress lines to stdout")
    ap.add_argument("--resume", help="Resume an existing checkpointed run_id from where it stopped")
    ap.add_argument("--parallel-spec", help="JSON file or inline JSON dispatching multiple subagent slices in parallel")
    ap.add_argument("--role", default="OpenRouter Subagent", help="Role title displayed in the OpenRouter Agents sidebar")
    ap.add_argument("-p", "--prompt", default="", help="Task brief (or '-' for stdin)")
    ap.add_argument("--prompt-file", help="Read task brief from file")
    ap.add_argument("-s", "--system", default="", help="Additional system instructions")
    ap.add_argument("--cwd", default=".", help="Workspace root directory for file/shell tools")
    ap.add_argument("-f", "--file", action="append", default=[], help="Preload initial reference file(s) into the prompt")
    ap.add_argument("--read-only", action="store_true", help="Disable write_file and edit_file")
    ap.add_argument("--allow-shell", action="store_true", help="Enable run_command inside workspace")
    ap.add_argument("--verify-cmd", help="Shell command (e.g. pytest / tsc) automatically run to verify completion")
    ap.add_argument("--max-turns", type=int, help="Maximum agent tool-calling turns (default: 35, or +25 on --resume)")
    ap.add_argument("--max-tokens", type=int, help="Optional per-turn token cap (omit to allow full model limit)")
    ap.add_argument("--reasoning", choices=["max", "xhigh", "high", "medium", "low", "minimal", "none"], help="Reasoning effort")
    ap.add_argument("--provider-only", help="Comma-separated provider slugs to hard-pin")
    ap.add_argument("--no-sticky-provider", action="store_true", help="Disable sticky provider KV-cache session affinity")
    ap.add_argument("--conversation-id", help="Calling Antigravity conversation UUID (auto-detected if omitted)")
    ap.add_argument("--wave-id", help="Optional parallel wave identifier")
    ap.add_argument("--timeout", type=int, default=600, help="Per-turn HTTP timeout in seconds")
    ap.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Final summary output format")
    ap.add_argument("-o", "--out", help="Optional path to save final subagent report")
    args = ap.parse_args()

    if args.set_default_model:
        api_key = resolve_api_key()
        resolved = resolve_model_slug(args.set_default_model, api_key)
        saved = set_default_model(resolved)
        print(f"Default OpenRouter subagent model set to: {saved}")
        return

    if args.parallel_spec:
        run_parallel_spec(args.parallel_spec, args)
        return

    report_obj = run_single_subagent(args)
    rendered = (
        json.dumps(report_obj, indent=2) + "\n"
        if args.format == "json"
        else format_subagent_markdown(report_obj)
    )
    if args.from_agy_subagent or args.live_log:
        if report_obj.get("parent_recipient"):
            sys.stdout.write(f"\nParent-Recipient: {report_obj['parent_recipient']}")
        sys.stdout.write("\n=== FINAL_SUBAGENT_REPORT ===\n")
    sys.stdout.write(rendered)
    sys.stdout.flush()
    if report_obj.get("status") != "completed":
        sys.exit(2 if report_obj.get("status") == "truncated" else 1)


if __name__ == "__main__":
    main()
