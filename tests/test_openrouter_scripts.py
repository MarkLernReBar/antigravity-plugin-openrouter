"""Offline unit tests for OpenRouter subagent, model resolver, task runner, and trace store scripts."""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "skills" / "openrouter" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import model_resolver  # noqa: E402
import or_agent  # noqa: E402
import or_task  # noqa: E402
import trace_store  # noqa: E402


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

    def test_resolve_api_key_prefers_env_without_default_aws_secret(self):
        self.assertEqual(or_task.DEFAULT_AWS_SECRET_ID, "")
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-placeholder-key"}, clear=False):
            os.environ.pop("OPENROUTER_AWS_SECRET_ID", None)
            or_task._CACHED_SM_KEY = None
            self.assertEqual(or_task.resolve_api_key(), "test-placeholder-key")


if __name__ == "__main__":
    unittest.main()
