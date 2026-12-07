#!/usr/bin/env python3
"""Execute single-model or parallel multi-model OpenRouter tasks from Antigravity.

Features:
- Real-time SSE token & reasoning streaming into `~/.gemini/antigravity/plugin_data/openrouter/runs/`
  for live visibility in the OpenRouter Agents sidebar / side-pane MCP App.
- Automatic continuation when hybrid reasoning models hit `finish_reason == "length"`,
  preventing silent mid-file code truncation (exits non-zero if still truncated).
- Local file attachments (code/text, images, PDFs), strict JSON schemas, reasoning effort,
  provider pinning, and concurrent multi-model comparisons.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import logging
import mimetypes
import os
import pathlib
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

from trace_store import RunTraceRecorder, detect_conversation_id

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MCP_CONFIG_PATH = pathlib.Path.home() / ".gemini/config/plugins/openrouter/mcp_config.json"
DEFAULT_AWS_SECRET_ID = ""
DEFAULT_AWS_REGION = "us-east-1"

_CACHED_SM_KEY: str | None = None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def _fetch_aws_sm_key() -> str:
    """Resolve OpenRouter API key dynamically from AWS Secrets Manager (in-memory only, never written to disk)."""
    global _CACHED_SM_KEY
    if _CACHED_SM_KEY:
        return _CACHED_SM_KEY
    secret_id = (os.environ.get("OPENROUTER_AWS_SECRET_ID") or DEFAULT_AWS_SECRET_ID).strip()
    region = (os.environ.get("OPENROUTER_AWS_REGION") or DEFAULT_AWS_REGION).strip()
    if not secret_id:
        return ""
    raw = ""
    try:
        import boto3  # type: ignore[import-not-found]
        from botocore.exceptions import (  # type: ignore[import-not-found]
            BotoCoreError,
            ClientError,
        )
    except ImportError:
        boto3 = None
        BotoCoreError = ClientError = OSError

    if boto3 is not None:
        try:
            sm = boto3.client("secretsmanager", region_name=region)
            raw = str(sm.get_secret_value(SecretId=secret_id).get("SecretString") or "").strip()
        except (BotoCoreError, ClientError, OSError, ValueError):
            logger.debug("boto3 secret fetch failed for %s; falling back to aws CLI", secret_id)
            raw = ""

    if not raw:
        try:
            res = subprocess.run(
                [
                    "aws",
                    "secretsmanager",
                    "get-secret-value",
                    "--region",
                    region,
                    "--secret-id",
                    secret_id,
                    "--query",
                    "SecretString",
                    "--output",
                    "text",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if res.returncode == 0:
                raw = res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            raw = ""
    if not raw:
        return ""
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                raw = str(
                    parsed.get("OPENROUTER_API_KEY")
                    or parsed.get("api_key")
                    or parsed.get("key")
                    or next((v for v in parsed.values() if isinstance(v, str) and v.strip()), "")
                ).strip()
        except json.JSONDecodeError:
            logger.debug("Secret payload is plain text, not JSON")
    if raw:
        _CACHED_SM_KEY = raw
    return raw


def resolve_api_key() -> str:
    prefer_env = os.environ.get("OPENROUTER_PREFER_ENV", "").strip().lower() in ("1", "true", "yes")
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if prefer_env and env_key:
        return env_key
    sm_key = _fetch_aws_sm_key()
    if sm_key:
        return sm_key
    if env_key:
        return env_key
    if MCP_CONFIG_PATH.exists():
        try:
            cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
            servers = cfg.get("mcpServers", {})
            for srv in servers.values():
                auth = (srv.get("headers") or {}).get("Authorization", "")
                if auth.lower().startswith("bearer "):
                    token = auth[7:].strip()
                    if token and not token.startswith("${"):
                        return token
        except (OSError, json.JSONDecodeError, ValueError):
            logger.debug("Could not read MCP config at %s", MCP_CONFIG_PATH, exc_info=True)
    raise SystemExit(
        "Error: OPENROUTER_API_KEY not found in environment, optional AWS Secrets Manager "
        f"(set OPENROUTER_AWS_SECRET_ID), or {MCP_CONFIG_PATH}."
    )


def build_user_content(prompt_text: str, file_paths: list[str]) -> str | list[dict[str, Any]]:
    if not file_paths:
        return prompt_text

    text_blocks: list[str] = [prompt_text] if prompt_text else []
    rich_parts: list[dict[str, Any]] = []

    for raw_path in file_paths:
        p = pathlib.Path(raw_path).expanduser().resolve()
        if not p.exists() or not p.is_file():
            raise SystemExit(f"Error: Attached file not found: {raw_path}")
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            mime = mimetypes.guess_type(p.name)[0] or f"image/{ext.lstrip('.')}"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            rich_parts.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )
        elif ext == ".pdf":
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            rich_parts.append(
                {
                    "type": "file",
                    "file": {
                        "filename": p.name,
                        "file_data": f"data:application/pdf;base64,{b64}",
                    },
                }
            )
        else:
            content = p.read_text(encoding="utf-8", errors="replace")
            text_blocks.append(f'<file path="{p}">\n{content}\n</file>')

    combined_text = "\n\n".join(text_blocks)
    if not rich_parts:
        return combined_text

    parts: list[dict[str, Any]] = []
    if combined_text:
        parts.append({"type": "text", "text": combined_text})
    parts.extend(rich_parts)
    return parts


def parse_json_arg(raw: str) -> Any:
    candidate = pathlib.Path(raw).expanduser()
    if candidate.exists() and candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return json.loads(raw)


def infer_role_label(args: argparse.Namespace, model: str, prompt_text: str) -> str:
    if args.role:
        return args.role
    if args.prompt_file:
        stem = pathlib.Path(args.prompt_file).stem
        return f"{stem} ({model.split('/')[-1]})"
    if args.out:
        stem = pathlib.Path(args.out).stem
        return f"{stem} ({model.split('/')[-1]})"
    first_line = next((ln.strip() for ln in prompt_text.splitlines() if ln.strip()), "")
    if first_line:
        return first_line[:64]
    return f"Task ({model})"


def stream_chat_turn(
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
    recorder: RunTraceRecorder,
    accumulated_reasoning: list[str],
    accumulated_content: list[str],
    turn_idx: int,
) -> dict[str, Any]:
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    stream_payload["usage"] = {"include": True}

    req = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=json.dumps(stream_payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "User-Agent": "Antigravity-OpenRouter/1.1",
            "HTTP-Referer": "https://antigravity.google",
            "X-Title": "Google Antigravity OpenRouter Task Runner",
        },
        method="POST",
    )

    gen_id: str | None = None
    resolved_model: str = payload["model"]
    provider: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    turn_content: list[str] = []
    turn_reasoning: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            data = json.loads(resp.read().decode("utf-8"))
            if "error" in data:
                raise RuntimeError(json.dumps(data["error"]))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text_piece = msg.get("content") or ""
            reason_piece = msg.get("reasoning") or msg.get("reasoning_content") or ""
            if reason_piece:
                turn_reasoning.append(reason_piece)
                accumulated_reasoning.append(reason_piece)
            if text_piece:
                turn_content.append(text_piece)
                accumulated_content.append(text_piece)
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            recorder.add_generation_usage(
                generation_id=data.get("id"),
                resolved_model=data.get("model", resolved_model),
                provider=data.get("provider"),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=details.get("reasoning_tokens"),
                cost_usd=usage.get("cost"),
                finish_reason=choice.get("finish_reason"),
            )
            recorder.update_stream(
                reasoning_text="".join(accumulated_reasoning),
                content_text="".join(accumulated_content),
                force=True,
            )
            return {
                "generation_id": data.get("id"),
                "resolved_model": data.get("model", resolved_model),
                "provider": data.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "turn_content": "".join(turn_content),
                "turn_reasoning": "".join(turn_reasoning),
                "usage": usage,
            }

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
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
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                r_piece = delta.get("reasoning") or delta.get("reasoning_content") or ""
                c_piece = delta.get("content") or ""
                if r_piece:
                    turn_reasoning.append(r_piece)
                    accumulated_reasoning.append(r_piece)
                    recorder.update_stream(
                        status="thinking",
                        phase_detail=f"Turn {turn_idx}: reasoning ({sum(len(x) for x in accumulated_reasoning):,} chars)",
                        reasoning_text="".join(accumulated_reasoning),
                        resolved_model=resolved_model,
                        provider=provider,
                    )
                if c_piece:
                    turn_content.append(c_piece)
                    accumulated_content.append(c_piece)
                    recorder.update_stream(
                        status="streaming",
                        phase_detail=f"Turn {turn_idx}: generating output ({sum(len(x) for x in accumulated_content):,} chars)",
                        content_text="".join(accumulated_content),
                        resolved_model=resolved_model,
                        provider=provider,
                    )

    details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    r_str = "".join(turn_reasoning)
    recorder.add_generation_usage(
        generation_id=gen_id,
        resolved_model=resolved_model,
        provider=provider,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        reasoning_tokens=details.get("reasoning_tokens"),
        reasoning_chars_fallback=len(r_str),
        cached_tokens=prompt_details.get("cached_tokens"),
        cost_usd=usage.get("cost"),
        finish_reason=finish_reason,
    )
    recorder.update_stream(
        reasoning_text="".join(accumulated_reasoning),
        content_text="".join(accumulated_content),
        force=True,
    )
    return {
        "generation_id": gen_id,
        "resolved_model": resolved_model,
        "provider": provider,
        "finish_reason": finish_reason,
        "turn_content": "".join(turn_content),
        "turn_reasoning": "".join(turn_reasoning),
        "usage": usage,
    }


def call_one_model(
    api_key: str,
    model: str,
    base_messages: list[dict[str, Any]],
    prompt_preview: str,
    args: argparse.Namespace,
    conv_id: str | None,
) -> dict[str, Any]:
    recorder = RunTraceRecorder(
        kind="task",
        role=infer_role_label(args, model, prompt_preview),
        model=model,
        prompt_preview=prompt_preview,
        conversation_id=conv_id,
        files_attached=[str(pathlib.Path(f).expanduser().resolve()) for f in args.file],
    )
    if args.out:
        recorder.touch_file(args.out, action="output")

    messages = [dict(m) for m in base_messages]
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.reasoning:
        payload["reasoning"] = {"effort": args.reasoning}
    if args.json_schema:
        schema_obj = parse_json_arg(args.json_schema)
        if "schema" not in schema_obj:
            schema_obj = {"name": "response", "strict": True, "schema": schema_obj}
        payload["response_format"] = {"type": "json_schema", "json_schema": schema_obj}
    elif args.json_object:
        payload["response_format"] = {"type": "json_object"}

    provider_cfg: dict[str, Any] = {}
    if args.provider_only:
        provider_cfg["only"] = [s.strip() for s in args.provider_only.split(",") if s.strip()]
    if args.no_fallbacks:
        provider_cfg["allow_fallbacks"] = False
    if args.provider_sort:
        provider_cfg["sort"] = args.provider_sort
    if provider_cfg:
        payload["provider"] = provider_cfg

    t0 = time.monotonic()
    accumulated_reasoning: list[str] = []
    accumulated_content: list[str] = []
    continuations = 0
    max_cont = 0 if args.no_auto_continue or args.json_schema or args.json_object else args.max_continuations

    try:
        turn_idx = 1
        while True:
            payload["messages"] = messages
            turn_res = stream_chat_turn(
                api_key=api_key,
                payload=payload,
                timeout=args.timeout,
                recorder=recorder,
                accumulated_reasoning=accumulated_reasoning,
                accumulated_content=accumulated_content,
                turn_idx=turn_idx,
            )
            recorder.append_event(
                "llm_turn",
                {
                    "turn": turn_idx,
                    "generationId": turn_res["generation_id"],
                    "provider": turn_res["provider"],
                    "finishReason": turn_res["finish_reason"],
                    "reasoningChars": len(turn_res["turn_reasoning"]),
                    "contentChars": len(turn_res["turn_content"]),
                    "reasoningPreview": turn_res["turn_reasoning"][-2000:],
                    "contentPreview": turn_res["turn_content"][-2000:],
                },
            )
            if turn_res["finish_reason"] != "length":
                break
            if continuations >= max_cont or not turn_res["turn_content"]:
                break
            # Seamless continuation when reasoning + output hit max_tokens!
            continuations += 1
            turn_idx += 1
            recorder.state["continuations"] = continuations
            recorder.state["turn"] = turn_idx
            tail_anchor = "".join(accumulated_content)[-240:]
            recorder.update_stream(
                status="continuing",
                phase_detail=f"Hit token cap (finish_reason=length); auto-continuing #{continuations}/{max_cont}",
                force=True,
            )
            recorder.append_event(
                "auto_continue",
                {"continuation": continuations, "tailAnchor": tail_anchor[-120:]},
            )
            sys.stderr.write(
                f"[or_task] {model} hit finish_reason=length after {len(''.join(accumulated_content)):,} chars; "
                f"auto-continuing ({continuations}/{max_cont})...\n"
            )
            messages.append({"role": "assistant", "content": turn_res["turn_content"]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous output stopped mid-stream due to max_tokens. "
                        "Continue EXACTLY from the character immediately following this ending snippet, "
                        "with ZERO preamble, ZERO repetition, and NO extra commentary:\n"
                        f"<END_SNIPPET>{tail_anchor}</END_SNIPPET>"
                    ),
                }
            )
            # Lower reasoning effort on continuation turns so tokens go into completing output!
            if "reasoning" not in payload:
                payload["reasoning"] = {"effort": "low"}

        elapsed = round(time.monotonic() - t0, 2)
        final_finish = recorder.state["finishReason"]
        truncated = final_finish == "length"
        if truncated:
            err_msg = (
                f"Output truncated at token limit (finish_reason=length after {continuations} auto-continuations; "
                f"{recorder.state['reasoningTokens']} reasoning tokens + {recorder.state['completionTokens']} total completion tokens). "
                "Increase --max-tokens, set --reasoning low, or split into single-file tasks."
            )
            recorder.finish("truncated", error=err_msg, phase_detail="Truncated at token limit")
            sys.stderr.write(f"[or_task] WARNING: {err_msg}\n")
        else:
            recorder.finish("completed", phase_detail=f"Completed in {elapsed}s")

        return {
            "run_id": recorder.run_id,
            "model": model,
            "resolved_model": recorder.state["resolvedModel"],
            "provider": recorder.state["provider"],
            "generation_id": recorder.state["generationIds"][-1] if recorder.state["generationIds"] else None,
            "generation_ids": recorder.state["generationIds"],
            "ok": not truncated,
            "truncated": truncated,
            "continuations": continuations,
            "elapsed_s": elapsed,
            "finish_reason": final_finish,
            "prompt_tokens": recorder.state["promptTokens"],
            "completion_tokens": recorder.state["completionTokens"],
            "reasoning_tokens": recorder.state["reasoningTokens"],
            "total_tokens": recorder.state["totalTokens"],
            "cost_usd": recorder.state["costUsd"],
            "content": "".join(accumulated_content),
            "error": recorder.state["error"],
        }
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        elapsed = round(time.monotonic() - t0, 2)
        recorder.finish("error", error=f"HTTP {e.code}: {body}", phase_detail=f"HTTP {e.code} error")
        return {
            "run_id": recorder.run_id,
            "model": model,
            "ok": False,
            "status": e.code,
            "elapsed_s": elapsed,
            "error": body,
        }
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError, RuntimeError, TimeoutError) as e:
        elapsed = round(time.monotonic() - t0, 2)
        recorder.finish("error", error=str(e), phase_detail="Request failed")
        return {
            "run_id": recorder.run_id,
            "model": model,
            "ok": False,
            "elapsed_s": elapsed,
            "error": str(e),
        }


def format_markdown(results: list[dict[str, Any]], raw_only: bool = False) -> str:
    if raw_only and len(results) == 1 and results[0].get("content"):
        return results[0]["content"]
    sections: list[str] = []
    for r in results:
        if not r.get("ok") and not r.get("truncated"):
            sections.append(
                f"## {r['model']} (ERROR after {r.get('elapsed_s')}s)\n\n"
                f"```\n{r.get('error')}\n```"
            )
            continue
        cost_str = f"${r['cost_usd']:.6f}" if isinstance(r.get("cost_usd"), (int, float)) else "n/a"
        status_note = " ⚠️ TRUNCATED (`finish_reason=length`)" if r.get("truncated") else ""
        cont_note = f" | **Auto-Continuations**: {r['continuations']}" if r.get("continuations") else ""
        meta = (
            f"- **Resolved Model**: `{r.get('resolved_model')}`"
            + (f" (provider: `{r['provider']}`)" if r.get("provider") else "")
            + f"{status_note}\n"
            + f"- **Latency**: {r.get('elapsed_s')}s | **Tokens**: {r.get('prompt_tokens')} in / "
            + f"{r.get('completion_tokens')} out ({r.get('reasoning_tokens', 0)} reasoning)"
            + f"{cont_note} | **Cost**: {cost_str} | **Run ID**: `{r.get('run_id')}` | **Gen ID**: `{r.get('generation_id')}`"
        )
        sections.append(f"## {r['model']}\n\n{meta}\n\n{r.get('content', '').strip()}")
    return "\n\n---\n\n".join(sections) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-m", "--model", action="append", required=True, help="OpenRouter model slug (repeatable for parallel comparison)")
    ap.add_argument("-p", "--prompt", default="", help="Task prompt text (or '-' to read stdin)")
    ap.add_argument("--prompt-file", help="Read prompt text from file")
    ap.add_argument("-s", "--system", default="", help="Optional system instructions")
    ap.add_argument("--system-file", help="Read system instructions from file")
    ap.add_argument("-f", "--file", action="append", default=[], help="Attach local text/code, image, or PDF file (repeatable)")
    ap.add_argument("--role", help="Human-readable task/subagent label shown in the OpenRouter Agents sidebar")
    ap.add_argument("--conversation-id", help="Calling Antigravity conversation UUID (auto-detected if omitted)")
    ap.add_argument("--reasoning", choices=["max", "xhigh", "high", "medium", "low", "minimal", "none"], help="Reasoning effort")
    ap.add_argument("--max-tokens", type=int, help="Maximum completion tokens per turn (omit to use model maximum)")
    ap.add_argument("--max-continuations", type=int, default=4, help="Auto-continuation turns on finish_reason=length (default: 4)")
    ap.add_argument("--no-auto-continue", action="store_true", help="Disable automatic continuation when finish_reason=length")
    ap.add_argument("--temperature", type=float, help="Sampling temperature")
    ap.add_argument("--json-schema", help="JSON schema string or path to .json file for strict structured output")
    ap.add_argument("--json-object", action="store_true", help="Request JSON object response_format")
    ap.add_argument("--provider-only", help="Comma-separated provider slugs to restrict routing")
    ap.add_argument("--provider-sort", choices=["price", "throughput", "latency", "exacto"], help="Provider sort order")
    ap.add_argument("--no-fallbacks", action="store_true", help="Disable provider fallbacks")
    ap.add_argument("--timeout", type=int, default=600, help="HTTP timeout in seconds (default: 600)")
    ap.add_argument("--format", choices=["markdown", "json", "raw"], default="markdown", help="Output format ('raw' writes pure model content)")
    ap.add_argument("-o", "--out", help="Optional file path to write output")
    args = ap.parse_args()

    prompt_parts: list[str] = []
    if args.prompt == "-":
        prompt_parts.append(sys.stdin.read())
    elif args.prompt:
        prompt_parts.append(args.prompt)
    if args.prompt_file:
        prompt_parts.append(pathlib.Path(args.prompt_file).expanduser().read_text(encoding="utf-8"))
    prompt_text = "\n\n".join(p for p in prompt_parts if p).strip()
    if not prompt_text and not args.file:
        raise SystemExit("Error: Provide --prompt, --prompt-file, stdin ('-'), or at least one --file.")

    sys_parts: list[str] = []
    if args.system:
        sys_parts.append(args.system)
    if args.system_file:
        sys_parts.append(pathlib.Path(args.system_file).expanduser().read_text(encoding="utf-8"))
    system_text = "\n\n".join(s for s in sys_parts if s).strip()

    messages: list[dict[str, Any]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": build_user_content(prompt_text, args.file)})

    conv_id = detect_conversation_id(
        args.conversation_id,
        hints=[args.prompt_file, args.system_file, args.out, *args.file],
    )
    api_key = resolve_api_key()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(args.model), 8)) as pool:
        futures = [
            pool.submit(call_one_model, api_key, m, messages, prompt_text, args, conv_id)
            for m in args.model
        ]
        results = [f.result() for f in futures]

    if args.format == "json":
        rendered = json.dumps(results if len(results) > 1 else results[0], indent=2) + "\n"
    elif args.format == "raw":
        rendered = format_markdown(results, raw_only=True)
    else:
        rendered = format_markdown(results, raw_only=False)

    if args.out:
        out_path = pathlib.Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    if any(not r.get("ok") for r in results):
        sys.exit(2 if any(r.get("truncated") for r in results) else 1)


if __name__ == "__main__":
    main()
