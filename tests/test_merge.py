import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agentic_memory import merge_memory_libraries
from agentic_memory.memory_system import AgenticMemorySystem


class TestMergeLinkCondition(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.a, self.b, self.target = (base / name for name in ("a.db", "b.db", "merged.db"))
        self.controller = Mock()
        with patch("agentic_memory.memory_system.LLMController", return_value=self.controller):
            for path, content in ((self.a, "Alpha cache"), (self.b, "Beta cache")):
                with AgenticMemorySystem(db_path=path) as memory:
                    note_id = memory.add_note(content, keywords=["cache"],
                                              context="infra", tags=["cache"])
                    if path == self.a:
                        original_id = memory.add_note("unmatched", keywords=["unmatched"],
                                                      context="other", tags=["other"])
                        memory.update(note_id, links=[original_id])
        self.complete = self.controller.llm.get_completion
        self.complete.reset_mock()
        self.rule = "仅当两条记忆属于同一项目时才建链。"

    def merge(self, **kwargs):
        return merge_memory_libraries(self.a, self.b, self.target, llm=self.controller, **kwargs)

    def links(self):
        with sqlite3.connect(self.target) as db:
            return db.execute("SELECT created_by, relation FROM memory_links ORDER BY created_by").fetchall()

    def test_no_condition_preserves_default_links_and_schema(self):
        self.complete.return_value = json.dumps(dict(relation="related", confidence=0.9, reason="cache"))
        self.merge(link_condition_prompt="  ")
        self.complete.assert_called_once()
        prompt, response_format = self.complete.call_args.args
        self.assertNotIn("Custom link condition", prompt)
        self.assertNotIn("create_link", response_format["json_schema"]["schema"]["properties"])
        self.assertEqual(self.links(), [("llm", "related")] * 2 + [("original", "related")])

    def test_decisions_path_cannot_overwrite_database(self):
        original = self.a.read_bytes()
        for path in (self.a, self.target):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "must be separate"):
                self.merge(dry_run=True, decisions_path=path)
        self.assertEqual(self.a.read_bytes(), original)
        self.assertFalse(self.target.exists())

    def test_condition_controls_links_and_is_reused_from_dry_run(self):
        for allow in (False, True):
            with self.subTest(allow=allow):
                self.complete.return_value = json.dumps(dict(
                    relation="related", confidence=0.9, reason="cache", create_link=allow))
                result = self.merge(dry_run=True, link_condition_prompt=self.rule)
                self.assertFalse(self.target.exists())
                self.assertIs(result["decisions"][0]["create_link"], allow)
                self.complete.assert_called_once()
                prompt, response_format = self.complete.call_args.args
                self.assertIn(self.rule, prompt)
                self.assertIn("create_link", response_format["json_schema"]["schema"]["required"])
                self.complete.reset_mock()

                final = self.merge(decisions_path=result["decision_file"])
                self.complete.assert_not_called()
                self.assertEqual(final["related"], 1)
                self.assertEqual(self.links(), [("llm", "related")] * (2 if allow else 0)
                                 + [("original", "related")])
                self.target.unlink()

    def test_condition_does_not_skip_conflict_rewrite(self):
        revised = dict(content="cache by project", context="infra", keywords=["cache"], tags=[])
        self.complete.side_effect = [
            json.dumps(dict(relation="conflict", confidence=0.9, reason="scope", create_link=False)),
            json.dumps(dict(memory_a=revised, memory_b=revised, summary="clarify scope")),
        ]
        result = self.merge(link_condition_prompt=self.rule)
        self.assertEqual(result["conflict"], 1)
        self.assertEqual(self.links(), [("original", "related")])
        self.assertNotIn(self.rule, self.complete.call_args.args[0])
        with sqlite3.connect(self.target) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM memory_revisions").fetchone(), (2,))
