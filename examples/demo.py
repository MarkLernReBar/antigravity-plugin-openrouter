#!/usr/bin/env python3
"""Offline demo of OpenRouter plugin trace recording, KV-cache telemetry, and continuation.

Runs with zero API keys and no network access inside a temporary directory.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import sys
import tempfile
from typing import Any, Self
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "openrouter" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import or_task
import trace_store


class DemoSseResponse:
    """Deterministic SSE stream stub for offline continuation demonstrations."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.headers = {"Content-Type": "text/event-stream"}
        raw = [f"data: {json.dumps(item)}\n\n".encode() for item in payloads]
        raw.append(b"data: [DONE]\n\n")
        self._stream = io.BytesIO(b"".join(raw))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._stream.close()

    def __iter__(self):
        return iter(self._stream)


def main() -> None:
    turn1 = DemoSseResponse(
        [
            {
                "id": "gen-demo-1",
                "model": "deepseek/deepseek-v4.1-flash-1017",
                "provider": "DeepSeek",
                "choices": [
                    {
                        "delta": {
                            "reasoning": "Structuring retry helper with exponential backoff.",
                            "content": "def retry_call(fn, attempts=3):\n",
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "gen-demo-1",
                "choices": [{"delta": {}, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 180,
                    "cost": 0.0014,
                    "completion_tokens_details": {"reasoning_tokens": 64},
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ]
    )
    turn2 = DemoSseResponse(
        [
            {
                "id": "gen-demo-2",
                "model": "deepseek/deepseek-v4.1-flash-1017",
                "provider": "DeepSeek",
                "choices": [
                    {
                        "delta": {
                            "content": "    for attempt in range(attempts):\n        return fn()\n"
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1410,
                    "completion_tokens": 90,
                    "cost": 0.0005,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                    "prompt_tokens_details": {"cached_tokens": 1080},
                },
            }
        ]
    )

    args = argparse.Namespace(
        role="Offline Continuation Demo",
        file=[],
        out=None,
        max_tokens=512,
        temperature=0.0,
        reasoning="medium",
        json_schema=None,
        json_object=False,
        provider_only=None,
        provider_sort=None,
        no_fallbacks=False,
        no_auto_continue=False,
        timeout=10,
        max_continuations=2,
    )

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = pathlib.Path(tmp)
        with (
            mock.patch.dict(os.environ, {"OPENROUTER_PLUGIN_DATA": str(data_dir)}),
            mock.patch.object(or_task.urllib.request, "urlopen", side_effect=[turn1, turn2]),
        ):
            result = or_task.call_one_model(
                api_key="offline-demo-key",
                model="deepseek/deepseek-v4.1-flash-1017",
                base_messages=[{"role": "user", "content": "Write a small Python retry helper."}],
                prompt_preview="Write a small Python retry helper.",
                args=args,
                conv_id="demo-conv-0001",
            )

        summary_path = data_dir / "runs" / f"{result['run_id']}.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        # Also demonstrate checkpoint save and resume
        rec = trace_store.RunTraceRecorder(
            kind="subagent",
            role="Checkpoint Resume Demo",
            model="deepseek/deepseek-v4.1-flash-1017",
            prompt_preview="Resume after compaction",
            cwd=str(REPO_ROOT),
            data_dir=data_dir,
        )
        rec.add_generation_usage(
            generation_id="gen-cp-1",
            provider="DeepSeek",
            prompt_tokens=900,
            completion_tokens=150,
            cached_tokens=720,
            cost_usd=0.0004,
            finish_reason="stop",
        )
        rec.save_checkpoint([{"role": "user", "content": "Audit auth module"}], {"read_only": True})
        rec.finish("completed", phase_detail="Checkpoint saved")
        resumed, messages = trace_store.RunTraceRecorder.load_for_resume(rec.run_id, data_dir=data_dir)

        print("OpenRouter Plugin Offline Demo")
        print(f"Continuation run: {result['run_id']} | ok={result['ok']} | continuations={result['continuations']}")
        print(
            f"Telemetry rollup: prompt={summary['promptTokens']} cached={summary['cachedTokens']} "
            f"completion={summary['completionTokens']} reasoning={summary['reasoningTokens']} "
            f"cost=${summary['costUsd']:.5f}"
        )
        print(f"Checkpoint resume: run_id={resumed.run_id} | cached_tokens={resumed.state['cachedTokens']} | restored_messages={len(messages)}")
        print("Stitched output:")
        print(result["content"].rstrip())


if __name__ == "__main__":
    main()
