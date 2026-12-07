"""Offline unit tests for OpenRouter subagent, model resolver, task runner, and trace store scripts."""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from typing import Any, Self
from unittest import mock

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "skills" / "openrouter" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import model_resolver
import or_agent
import or_task
import trace_store


class _FakeSseResponse:
    """Minimal urllib response stub yielding pre-built SSE lines."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.headers = {"Content-Type": "text/event-stream"}
        chunks = [f"data: {json.dumps(ev)}\n\n".encode() for ev in events]
        chunks.append(b"data: [DONE]\n\n")
        self._buf = io.BytesIO(b"".join(chunks))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._buf.close()

    def __iter__(self):
        return iter(self._buf)


class ModelResolverTest(unittest.TestCase):
    def test_default_model_round_trips_and_aliases_resolve(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            self.assertEqual(model_resolver.get_default_model(data_dir), model_resolver.FALLBACK_DEFAULT_MODEL)
            saved = model_resolver.set_default_model("openai/gpt-5", data_dir)
            self.assertEqual(saved, "openai/gpt-5")
            self.assertEqual(model_resolver.resolve_model_slug("default", "", data_dir), "openai/gpt-5")
            self.assertEqual(
                model_resolver.resolve_model_slug("deepseek flash latest", "", data_dir),
                "deepseek/deepseek-v4.1-flash-1017",
            )
            self.assertEqual(
                model_resolver.resolve_model_slug("anthropic/claude-sonnet-4:online", "", data_dir),
                "anthropic/claude-sonnet-4:online",
            )

    def test_fuzzy_catalog_resolution_and_corrupt_config_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            (data_dir / "config.json").write_text("{corrupt", encoding="utf-8")
            self.assertEqual(model_resolver.get_default_model(data_dir), model_resolver.FALLBACK_DEFAULT_MODEL)

            catalog = [
                {"id": "moonshotai/kimi-k3.1-pro", "name": "Kimi K3.1 Pro", "created": 1730000000},
                {"id": "moonshotai/kimi-k3.1-pro:free", "name": "Kimi K3.1 Pro Free", "created": 1730000001},
                {"id": "z-ai/glm-5.3", "name": "GLM 5.3", "created": 1730000002},
            ]
            (data_dir / "models_cache.json").write_text(json.dumps(catalog), encoding="utf-8")

            self.assertEqual(
                model_resolver.resolve_model_slug("kimi k3.1 pro", "fake-key", data_dir),
                "moonshotai/kimi-k3.1-pro",
            )
            self.assertEqual(
                model_resolver.resolve_model_slug("glm 5.3", "fake-key", data_dir),
                "z-ai/glm-5.3",
            )


class PromptDirectivesAndSandboxTest(unittest.TestCase):
    def test_parse_prompt_directives_extracts_headers_and_inline_slug(self):
        prompt = (
            "Model: deepseek/deepseek-v4.1-flash-1017\n"
            "Verify: pytest -q\n"
            "Reasoning: medium\n\n"
            "Implement token refresh rotation."
        )
        directives, body = or_agent.parse_prompt_directives(prompt)
        self.assertEqual(directives["model"], "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(directives["verify"], "pytest -q")
        self.assertEqual(directives["reasoning"], "medium")
        self.assertEqual(body, "Implement token refresh rotation.")

        inline_dirs, inline_body = or_agent.parse_prompt_directives(
            "Run an audit with moonshotai/kimi-k3.1-pro across src/auth.py"
        )
        self.assertEqual(inline_dirs["model"], "moonshotai/kimi-k3.1-pro")
        self.assertIn("src/auth.py", inline_body)

    def test_parse_prompt_directives_supports_all_header_keys(self):
        prompt = (
            "Verify-Cmd: npm test\n"
            "Cwd: /tmp/project\n"
            "Read-Only: true\n"
            "Max-Turns: 12\n\n"
            "Inspect repository health."
        )
        directives, body = or_agent.parse_prompt_directives(prompt)
        self.assertEqual(directives["verify-cmd"], "npm test")
        self.assertEqual(directives["cwd"], "/tmp/project")
        self.assertEqual(directives["read-only"], "true")
        self.assertEqual(directives["max-turns"], "12")
        self.assertEqual(body, "Inspect repository health.")

    def test_workspace_path_sandboxing_blocks_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp).resolve()
            inside = or_agent.resolve_scoped_path(ws, "src/app.py")
            self.assertEqual(inside, (ws / "src/app.py").resolve())
            with self.assertRaises(ValueError):
                or_agent.resolve_scoped_path(ws, "../etc/passwd")

    def test_read_write_edit_and_readonly_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp).resolve()
            data_dir = ws / ".plugin_data"
            recorder = trace_store.RunTraceRecorder(
                kind="subagent",
                role="Test Worker",
                model="deepseek/deepseek-v4.1-flash-1017",
                prompt_preview="test",
                cwd=str(ws),
                data_dir=data_dir,
            )
            out, ok = or_agent.execute_tool(
                "write_file",
                {"path": "hello.py", "content": "def greet():\n    return 'hi'\n"},
                workspace=ws,
                read_only=False,
                allow_shell=False,
                recorder=recorder,
            )
            self.assertTrue(ok, out)
            ro_out, ro_ok = or_agent.execute_tool(
                "write_file",
                {"path": "blocked.py", "content": "x = 1\n"},
                workspace=ws,
                read_only=True,
                allow_shell=False,
                recorder=recorder,
            )
            self.assertFalse(ro_ok)
            self.assertIn("read-only", ro_out.lower())

            edit_out, edit_ok = or_agent.execute_tool(
                "edit_file",
                {"path": "hello.py", "target": "return 'hi'", "replacement": "return 'hello'"},
                workspace=ws,
                read_only=False,
                allow_shell=False,
                recorder=recorder,
            )
            self.assertTrue(edit_ok, edit_out)
            read_out, read_ok = or_agent.execute_tool(
                "read_file",
                {"path": "hello.py"},
                workspace=ws,
                read_only=True,
                allow_shell=False,
                recorder=recorder,
            )
            self.assertTrue(read_ok)
            self.assertIn("return 'hello'", read_out)

    def test_search_outline_list_dir_and_shell_secret_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = pathlib.Path(tmp).resolve()
            (ws / "mod.py").write_text("class Engine:\n    pass\n\ndef run_step():\n    return 42\n", encoding="utf-8")
            recorder = trace_store.RunTraceRecorder(
                kind="subagent",
                role="Tools Worker",
                model="deepseek/deepseek-v4.1-flash-1017",
                prompt_preview="test",
                cwd=str(ws),
                data_dir=ws / ".plugin_data",
            )
            outline_out, outline_ok = or_agent.execute_tool(
                "file_outline",
                {"path": "mod.py"},
                workspace=ws,
                read_only=True,
                allow_shell=False,
                recorder=recorder,
            )
            self.assertTrue(outline_ok)
            self.assertIn("class Engine:", outline_out)
            self.assertIn("def run_step():", outline_out)

            search_out, search_ok = or_agent.execute_tool(
                "search_files",
                {"pattern": "return 42", "glob": "*.py"},
                workspace=ws,
                read_only=True,
                allow_shell=False,
                recorder=recorder,
            )
            self.assertTrue(search_ok)
            self.assertIn("mod.py:5:", search_out)

            blocked_out, blocked_ok = or_agent.execute_tool(
                "run_command",
                {"command": "echo hi"},
                workspace=ws,
                read_only=False,
                allow_shell=False,
                recorder=recorder,
            )
            self.assertFalse(blocked_ok)
            self.assertIn("disabled", blocked_out.lower())

            with mock.patch.dict(
                os.environ,
                {"MY_TEST_API_KEY": "synthetic_secret_value_123456", "OPENROUTER_API_KEY": "stripped_from_child"},
                clear=False,
            ):
                shell_out, shell_ok = or_agent.execute_tool(
                    "run_command",
                    {"command": "python3 -c \"import os; print(os.environ.get('MY_TEST_API_KEY', ''), os.environ.get('OPENROUTER_API_KEY', 'MISSING'))\""},
                    workspace=ws,
                    read_only=False,
                    allow_shell=True,
                    recorder=recorder,
                )
            self.assertTrue(shell_ok, shell_out)
            self.assertIn("<REDACTED_SECRET>", shell_out)
            self.assertIn("MISSING", shell_out)
            self.assertNotIn("synthetic_secret_value_123456", shell_out)

    def test_compaction_shortens_old_tool_outputs_only(self):
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
        messages.append({"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x" * 3000})
        for idx in range(20):
            messages.append({"role": "assistant", "content": f"step {idx}"})
        wire, count = or_agent.build_compacted_wire_messages(messages, keep_recent_messages=16)
        self.assertEqual(count, 1)
        self.assertIn("compacted", wire[2]["content"])
        self.assertLess(len(wire[2]["content"]), 2000)


class TraceStoreAndTaskKeyTest(unittest.TestCase):
    def test_checkpoint_save_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            rec = trace_store.RunTraceRecorder(
                kind="subagent",
                role="Checkpoint Test",
                model="deepseek/deepseek-v4.1-flash-1017",
                prompt_preview="test",
                cwd=tmp,
                data_dir=data_dir,
            )
            rec.add_generation_usage(
                generation_id="gen-1",
                prompt_tokens=100,
                completion_tokens=40,
                reasoning_tokens=15,
                cached_tokens=50,
                cost_usd=0.0012,
                finish_reason="stop",
            )
            rec.save_checkpoint([{"role": "user", "content": "hello"}], {"read_only": False})
            rec.finish("completed", phase_detail="done")

            resumed, msgs = trace_store.RunTraceRecorder.load_for_resume(rec.run_id, data_dir=data_dir)
            self.assertEqual(resumed.run_id, rec.run_id)
            self.assertEqual(resumed.state["promptTokens"], 100)
            self.assertEqual(resumed.state["cachedTokens"], 50)
            self.assertEqual(msgs, [{"role": "user", "content": "hello"}])

    def test_multi_generation_cost_and_kv_cache_telemetry_rollup(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            rec = trace_store.RunTraceRecorder(
                kind="task",
                role="Telemetry Rollup",
                model="deepseek/deepseek-v4.1-flash-1017",
                prompt_preview="rollup test",
                cwd=tmp,
                data_dir=data_dir,
            )
            rec.add_generation_usage(
                generation_id="gen-a",
                resolved_model="deepseek/deepseek-v4.1-flash-1017",
                provider="DeepSeek",
                prompt_tokens=1000,
                completion_tokens=300,
                reasoning_chars_fallback=400,
                cached_tokens=0,
                cost_usd=0.0015,
                finish_reason="length",
            )
            rec.add_generation_usage(
                generation_id="gen-b",
                provider="DeepSeek",
                prompt_tokens=1400,
                completion_tokens=200,
                reasoning_tokens=50,
                cached_tokens=950,
                cost_usd=0.00075,
                finish_reason="stop",
            )
            rec.touch_file(str(data_dir / "out.py"), action="write")
            rec.touch_file(str(data_dir / "out.py"), action="write")
            self.assertEqual(rec.state["promptTokens"], 2400)
            self.assertEqual(rec.state["completionTokens"], 500)
            self.assertEqual(rec.state["reasoningTokens"], 150)
            self.assertEqual(rec.state["cachedTokens"], 950)
            self.assertEqual(rec.state["totalTokens"], 2900)
            self.assertAlmostEqual(rec.state["costUsd"], 0.00225, places=6)
            self.assertEqual(rec.state["generationIds"], ["gen-a", "gen-b"])
            self.assertEqual(len(rec.state["filesTouched"]), 1)

    def test_load_for_resume_raises_for_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            trace_store.RunTraceRecorder.load_for_resume("or-does-not-exist", data_dir=pathlib.Path(tmp))

    def test_conv_session_round_trip_and_detect_conversation_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            trace_store.save_conv_session("sub-1", {"runId": "or-99"}, data_dir=data_dir)
            self.assertEqual(trace_store.load_conv_session("sub-1", data_dir=data_dir), {"runId": "or-99"})
            (data_dir / "conv_sessions" / "broken.json").write_text("{bad", encoding="utf-8")
            self.assertIsNone(trace_store.load_conv_session("broken", data_dir=data_dir))

            uid = "12345678-1234-1234-1234-123456789abc"
            with mock.patch.dict(os.environ, {"ANTIGRAVITY_CONVERSATION_ID": "", "AGY_CONVERSATION_ID": ""}):
                self.assertEqual(
                    trace_store.detect_conversation_id(hints=[f"/tmp/brain/{uid}/scratch/file.py"]),
                    uid,
                )
                self.assertEqual(trace_store.detect_conversation_id(explicit="explicit-id"), "explicit-id")

    def test_extract_latest_subagent_turn_skips_task_and_bad_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = pathlib.Path(tmp)
            conv_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
            parent_id = "11111111-2222-3333-4444-555555555555"
            logs_dir = fake_home / ".gemini/antigravity/brain" / conv_id / ".system_generated/logs"
            logs_dir.mkdir(parents=True)
            lines = [
                json.dumps(
                    {
                        "step_index": 3,
                        "type": "SYSTEM_MESSAGE",
                        "content": (
                            f"[Message] timestamp=2026-01-01T00:00:00Z sender={parent_id} "
                            "priority=HIGH content=Model: openai/gpt-5\n\nAudit auth.</SYSTEM_MESSAGE>"
                        ),
                    }
                ),
                json.dumps(
                    {
                        "step_index": 4,
                        "type": "SYSTEM_MESSAGE",
                        "content": f"[Message] timestamp=2026-01-01T00:01:00Z sender={conv_id}/task-9 priority=HIGH content=done",
                    }
                ),
                "{malformed jsonl line",
            ]
            (logs_dir / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with mock.patch.object(pathlib.Path, "home", return_value=fake_home):
                turn = trace_store.extract_latest_subagent_turn(conv_id)
            self.assertIsNotNone(turn)
            assert turn is not None
            self.assertEqual(turn["step_index"], 3)
            self.assertEqual(turn["parent_conversation_id"], parent_id)
            self.assertIn("Audit auth.", turn["prompt"])

    def test_resolve_api_key_prefers_env_without_default_aws_secret(self):
        self.assertEqual(or_task.DEFAULT_AWS_SECRET_ID, "")
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-placeholder-key"}, clear=False):
            os.environ.pop("OPENROUTER_AWS_SECRET_ID", None)
            or_task._CACHED_SM_KEY = None
            self.assertEqual(or_task.resolve_api_key(), "test-placeholder-key")


class TaskContinuationAndFormattingTest(unittest.TestCase):
    def _make_task_args(self, max_continuations: int = 2) -> argparse.Namespace:
        return argparse.Namespace(
            role="Continuation Test",
            file=[],
            out=None,
            max_tokens=1024,
            temperature=0.0,
            reasoning=None,
            json_schema=None,
            json_object=False,
            provider_only=None,
            provider_sort=None,
            no_fallbacks=False,
            no_auto_continue=False,
            timeout=15,
            max_continuations=max_continuations,
        )

    def test_call_one_model_auto_continues_on_length_and_merges_telemetry(self):
        turn1 = _FakeSseResponse(
            [
                {
                    "id": "gen-1",
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "provider": "DeepSeek",
                    "choices": [{"delta": {"reasoning": "planning...", "content": "part one "}, "finish_reason": None}],
                },
                {
                    "id": "gen-1",
                    "choices": [{"delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 100,
                        "cost": 0.001,
                        "completion_tokens_details": {"reasoning_tokens": 30},
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            ]
        )
        turn2 = _FakeSseResponse(
            [
                {
                    "id": "gen-2",
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "provider": "DeepSeek",
                    "choices": [{"delta": {"content": "and part two."}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 620,
                        "completion_tokens": 60,
                        "cost": 0.0006,
                        "prompt_tokens_details": {"cached_tokens": 450},
                    },
                }
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, {"OPENROUTER_PLUGIN_DATA": tmp}),
            mock.patch.object(or_task.urllib.request, "urlopen", side_effect=[turn1, turn2]),
        ):
            res = or_task.call_one_model(
                api_key="test-key",
                model="deepseek/deepseek-v4.1-flash-1017",
                base_messages=[{"role": "user", "content": "Write full module"}],
                prompt_preview="Write full module",
                args=self._make_task_args(max_continuations=2),
                conv_id="conv-cont",
            )
        self.assertTrue(res["ok"])
        self.assertFalse(res["truncated"])
        self.assertEqual(res["continuations"], 1)
        self.assertEqual(res["content"], "part one and part two.")
        self.assertEqual(res["prompt_tokens"], 1120)
        self.assertEqual(res["completion_tokens"], 160)
        self.assertEqual(res["generation_ids"], ["gen-1", "gen-2"])

    def test_call_one_model_marks_truncated_when_continuations_exhausted(self):
        turn_only = _FakeSseResponse(
            [
                {
                    "id": "gen-cut",
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "choices": [{"delta": {"content": "unfinished..."}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0002},
                }
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, {"OPENROUTER_PLUGIN_DATA": tmp}),
            mock.patch.object(or_task.urllib.request, "urlopen", return_value=turn_only),
        ):
            res = or_task.call_one_model(
                api_key="test-key",
                model="deepseek/deepseek-v4.1-flash-1017",
                base_messages=[{"role": "user", "content": "Long output"}],
                prompt_preview="Long output",
                args=self._make_task_args(max_continuations=0),
                conv_id=None,
            )
        self.assertFalse(res["ok"])
        self.assertTrue(res["truncated"])
        self.assertEqual(res["finish_reason"], "length")

    def test_build_user_content_and_format_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            code_file = root / "sample.py"
            code_file.write_text("print('ok')\n", encoding="utf-8")
            png_file = root / "pixel.png"
            png_file.write_bytes(b"\x89PNG\r\n\x1a\n")

            plain = or_task.build_user_content("Inspect code", [str(code_file)])
            self.assertIsInstance(plain, str)
            assert isinstance(plain, str)
            self.assertIn("print('ok')", plain)

            rich = or_task.build_user_content("Inspect image", [str(png_file)])
            self.assertIsInstance(rich, list)
            assert isinstance(rich, list)
            self.assertEqual(rich[1]["type"], "image_url")

            md = or_task.format_markdown(
                [
                    {
                        "model": "deepseek/deepseek-v4.1-flash-1017",
                        "resolved_model": "deepseek/deepseek-v4.1-flash-1017",
                        "provider": "DeepSeek",
                        "ok": True,
                        "truncated": False,
                        "continuations": 1,
                        "elapsed_s": 1.2,
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "reasoning_tokens": 10,
                        "cost_usd": 0.0005,
                        "run_id": "or-1",
                        "generation_id": "gen-1",
                        "content": "Summary body",
                    }
                ]
            )
            self.assertIn("Auto-Continuations", md)
            self.assertIn("Summary body", md)
            self.assertEqual(
                or_task.format_markdown([{"model": "m", "ok": True, "content": "raw text"}], raw_only=True),
                "raw text",
            )


if __name__ == "__main__":
    unittest.main()
