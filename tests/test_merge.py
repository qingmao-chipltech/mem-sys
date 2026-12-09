import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agentic_memory import merge_memory_libraries
from agentic_memory.library_settings import read_background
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
        self.background = "跨项目缓存经验"

    def merge(self, **kwargs):
        kwargs.setdefault("target_background", self.background)
        return merge_memory_libraries(self.a, self.b, self.target, llm=self.controller, **kwargs)

    def links(self):
        with sqlite3.connect(self.target) as db:
            return db.execute("SELECT created_by, relation FROM memory_links ORDER BY created_by").fetchall()

    def test_no_condition_preserves_default_links_and_schema(self):
        self.complete.return_value = json.dumps(dict(relation="related", confidence=0.9, reason="cache"))
        self.merge(link_condition_prompt="  ")
        self.complete.assert_called_once()
        prompt, response_format = self.complete.call_args.args
        self.assertIn(self.background, prompt)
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

    def test_required_nonempty_background_is_validated_before_side_effects(self):
        with self.assertRaisesRegex(TypeError, "target_background"):
            merge_memory_libraries(self.a, self.b, self.target, llm=self.controller)
        with patch("agentic_memory.merge._fingerprint") as fingerprint:
            for background, error in ((" \n\t", ValueError), (None, TypeError)):
                with self.subTest(background=background), self.assertRaises(error):
                    self.merge(dry_run=True, target_background=background)
        fingerprint.assert_not_called()
        self.complete.assert_not_called()
        self.assertFalse(self.target.exists())
        self.assertFalse(self.target.with_suffix(".db.decisions.json").exists())

    def test_decisions_are_bound_to_normalized_background(self):
        self.complete.return_value = json.dumps(dict(relation="related", confidence=0.9, reason="cache"))
        source_bytes = [source.read_bytes() for source in (self.a, self.b)]
        result = self.merge(dry_run=True, target_background=f" \n{self.background}\t")
        path = Path(result["decision_file"])
        original = path.read_text(encoding="utf-8")
        document = json.loads(original)
        self.assertEqual(document["background_sha256"],
                         hashlib.sha256(self.background.encode("utf-8")).hexdigest())
        self.assertNotIn(self.background, original)
        self.complete.reset_mock()

        with self.assertRaisesRegex(ValueError, "does not match target_background"):
            self.merge(decisions_path=path, target_background="another library")
        self.assertEqual(path.read_text(encoding="utf-8"), original)
        self.assertFalse(self.target.exists())

        del document["background_sha256"]
        path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing background_sha256.*dry run"):
            self.merge(decisions_path=path)
        self.assertFalse(self.target.exists())

        path.write_text(original, encoding="utf-8")
        self.merge(decisions_path=path)
        self.complete.assert_not_called()
        with sqlite3.connect(self.target) as db:
            self.assertEqual(read_background(db), self.background)
        self.assertEqual([source.read_bytes() for source in (self.a, self.b)], source_bytes)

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
        self.assertIn(self.background, self.complete.call_args.args[0])
        with sqlite3.connect(self.target) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM memory_revisions").fetchone(), (2,))

    def test_reused_duplicate_decision_passes_background_to_rewrite(self):
        self.complete.return_value = json.dumps(dict(relation="duplicate", confidence=0.9, reason="cache"))
        result = self.merge(dry_run=True)
        self.complete.reset_mock()
        self.complete.return_value = json.dumps(dict(
            content="Canonical cache", context="infra", keywords=["cache"], tags=[], reason="deduplicate"))
        self.merge(decisions_path=result["decision_file"])
        self.complete.assert_called_once()
        prompt = self.complete.call_args.args[0]
        self.assertIn("Create one canonical memory", prompt)
        self.assertIn(self.background, prompt)
        with sqlite3.connect(self.target) as db:
            self.assertEqual(db.execute("SELECT new_content FROM memory_revisions").fetchone(),
                             ("Canonical cache",))
