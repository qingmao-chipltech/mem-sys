import asyncio
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

from agentic_memory.cli import main
from agentic_memory.memory_system import AgenticMemorySystem


class TestCLI(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "cli.db"
        config = self.db.with_suffix(".json")
        config.write_text('{"backend":"openai"}', encoding="utf-8")
        self.config = config
        patcher = patch("agentic_memory.memory_system.LLMController", autospec=True)
        self.controller = patcher.start()
        self.addCleanup(patcher.stop)
        self.completion = self.controller.return_value.llm = Mock()
        self.completion.get_completion.side_effect = lambda prompt, **kwargs: (
            '{"should_evolve": false}' if "nearest neighbors" in prompt
            else '{"keywords": [], "context": "General", "tags": []}'
        )

    def run_cli(self, lines, argv=None):
        output, errors = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(lines)), redirect_stdout(output), redirect_stderr(errors):
            code = main(["--db-path", str(self.db)] if argv is None else argv)
        return code, output.getvalue(), errors.getvalue()

    def test_crud_and_reopen(self):
        code, output, errors = self.run_cli(
            'add "月度 报表" --tags "报表,偏好"\n'
            'add "月度 会议"\nlist --limit 1 --offset 1\nexit\n')
        self.controller.return_value.check_available.assert_called_once_with()
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        self.assertIn("'月度 报表'", output)
        self.assertNotIn("'月度 会议'", output)
        with AgenticMemorySystem(db_path=self.db) as memory:
            second, first = memory.list_notes()
            self.assertEqual(first.tags, ["报表", "偏好"])
            self.assertEqual(second.content, "月度 会议")

        code, output, errors = self.run_cli(
            f'show {first.id}\nupdate {first.id} --content "季度 汇总" --tags ""\n'
            f'search "季度 汇总" -k 1\ndelete {first.id}\n\n'
            f'show {first.id}\ndelete {first.id}\ny\nshow {first.id}\nquit\n')
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        self.assertIn('"content": "月度 报表"', output)
        self.assertIn("[BM25=", output)
        self.assertIn('"tags": []', output)
        self.assertIn("已取消删除", output)
        self.assertIn("已删除", output)
        self.assertIn("未找到记忆", output)
        with AgenticMemorySystem(db_path=self.db) as memory:
            self.assertIsNone(memory.read(first.id))
            self.assertIsNotNone(memory.read(second.id))

    def test_invalid_commands_do_not_end_session(self):
        code, output, errors = self.run_cli(
            'not-a-command\nadd "unterminated\nadd " "\nsearch test -k 0\n'
            'list --offset -1\nupdate id\nhelp update\nlist\n')
        self.assertEqual(code, 0)
        self.assertEqual(errors.count("操作失败"), 6)
        self.assertIn("--content", output)
        self.assertIn("当前页没有记忆", output)

    def test_eof_cancels_delete(self):
        with AgenticMemorySystem(db_path=self.db) as memory:
            note_id = memory.add_note("keep me")
        code, output, errors = self.run_cli(f"delete {note_id}\n")
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        self.assertIn("未确认的操作已取消", output)
        with AgenticMemorySystem(db_path=self.db) as memory:
            self.assertIsNotNone(memory.read(note_id))

    def test_llm_uses_config_and_generates_metadata(self):
        with patch.object(self.completion, "get_completion") as complete:
            complete.return_value = (
                '{"keywords":["test"],"context":"demo","tags":["generated"]}')
            code, _, errors = self.run_cli('add "hello"\nexit\n', [
                "--db-path", str(self.db), "--config", str(self.config)])
            self.assertEqual(code, 0)
            self.assertEqual(errors, "")
            self.assertEqual(self.controller.call_args.kwargs["config_path"], self.config)
            complete.assert_called_once()
        with AgenticMemorySystem(db_path=self.db) as memory:
            self.assertEqual(memory.list_notes()[0].tags, ["generated"])

    def test_custom_link_condition_can_be_set_in_cli(self):
        self.completion.get_completion.side_effect = lambda prompt, **kwargs: (
            '{"should_evolve": false, "actions": [], "suggested_connections": [], '
            '"tags_to_update": [], "new_context_neighborhood": [], '
            '"new_tags_neighborhood": []}' if "nearest neighbors" in prompt else
            '{"keywords": ["cache"], "context": "infra", "tags": ["cache"]}'
        )
        code, _, errors = self.run_cli(
            'add "Redis cache" --keywords cache --context infra --tags cache\n'
            'add "Redis cache persistence" --keywords cache --context infra --tags storage '
            '--link-condition "仅当讨论同一个持久化方案时才建立链接"\n'
            'exit\n'
        )
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        prompts = [call.args[0] for call in self.completion.get_completion.call_args_list]
        self.assertTrue(any("仅当讨论同一个持久化方案时才建立链接" in prompt
                            for prompt in prompts))

    def test_unavailable_llm_prevents_session(self):
        self.controller.return_value.check_available.side_effect = RuntimeError("LLM 验证失败")
        code, output, errors = self.run_cli('add "not saved"\n')
        self.assertEqual(code, 1)
        self.assertNotIn("memory>", output)
        self.assertIn("LLM 验证失败", errors)
        self.assertFalse(self.db.exists())

    def test_merge_passes_custom_link_condition(self):
        with patch("agentic_memory.cli.merge_memory_libraries", return_value={}) as merge:
            code, _, errors = self.run_cli("", [
                "--merge", "a.db", "b.db", "--output", "merged.db",
                "--dry-run", "--decisions", "review.json",
                "--config", str(self.config),
                "--link-condition", "仅当两条记忆属于同一项目时才建链",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        merge.assert_called_once_with(
            "a.db", "b.db", "merged.db", dry_run=True, decisions_path="review.json",
            link_condition_prompt="仅当两条记忆属于同一项目时才建链",
            llm_kwargs={"config_path": self.config},
        )

    def test_interactive_merge_inherits_and_overrides_link_condition(self):
        with patch("agentic_memory.cli.merge_memory_libraries", return_value={}) as merge:
            code, output, errors = self.run_cli(
                'help merge\n'
                'merge "source a.db" b.db --output merged.db --dry-run --decisions review.json\n'
                'merge "source a.db" b.db --output merged.db --link-condition "仅限同一项目"\n'
                'merge "source a.db" b.db --output merged.db --link-condition ""\n'
                'list\nexit\n',
                ["--db-path", str(self.db), "--config", str(self.config),
                 "--link-condition", "会话默认规则"],
            )
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        self.assertIn("SOURCE_A SOURCE_B", output)
        self.assertIn("当前页没有记忆", output)
        self.assertEqual(merge.call_count, 3)
        for call, rule in zip(merge.call_args_list, ("会话默认规则", "仅限同一项目", "")):
            self.assertEqual(call.args, ("source a.db", "b.db", "merged.db"))
            self.assertEqual(call.kwargs["link_condition_prompt"], rule)
            self.assertIs(call.kwargs["llm"], self.controller.return_value)
        self.assertTrue(merge.call_args_list[0].kwargs["dry_run"])
        self.assertEqual(merge.call_args_list[0].kwargs["decisions_path"], "review.json")

    def test_interactive_merge_error_does_not_end_session(self):
        code, output, errors = self.run_cli(
            'merge missing-a.db missing-b.db --output merged.db\nlist\nexit\n')
        self.assertEqual(code, 0)
        self.assertIn("操作失败", errors)
        self.assertIn("当前页没有记忆", output)

    def test_module_entry_point_requires_api_key(self):
        env = dict(os.environ, AGENTIC_MEMORY_DB_PATH=str(self.db))
        env.pop("OPENAI_API_KEY", None)
        result = subprocess.run([sys.executable, "-m", "agentic_memory", "--config", str(self.config)],
                                env=env, input="list\nexit\n", capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("OPENAI_API_KEY", result.stderr)
        self.assertNotIn("memory>", result.stdout)
        self.assertFalse(self.db.exists())

    def test_arrow_keys_browse_session_history(self):
        with create_pipe_input() as keys:
            batches = iter(['add "记忆正文"\r', 'list\r', '\x1b[A\x1b[A\x1b[B\r', 'exit\r'])

            def session_factory(history):
                self.assertIsInstance(history, InMemoryHistory)
                session = PromptSession(history=history, input=keys, output=DummyOutput())

                def prompt(message):
                    def feed_after_render(app):
                        app.after_render -= feed_after_render
                        # The first render schedules loading history for this prompt.
                        asyncio.get_running_loop().call_soon(keys.send_text, batch)

                    batch = next(batches, 'exit\r')
                    session.app.after_render += feed_after_render
                    return session.prompt(message)

                return Mock(prompt=prompt)

            # Up twice then down selects the newer list command (not add).
            output = io.StringIO()
            with patch("sys.stdin.isatty", return_value=True), redirect_stdout(output), \
                    patch.object(output, "isatty", return_value=True), \
                    patch("agentic_memory.cli.PromptSession", side_effect=session_factory):
                self.assertEqual(main(["--db-path", str(self.db)]), 0)
            self.assertEqual(output.getvalue().count("已新增"), 1)
            self.assertEqual(output.getvalue().count("'记忆正文'"), 2)


if __name__ == "__main__":
    unittest.main()
