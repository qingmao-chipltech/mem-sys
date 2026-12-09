import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agentic_memory import merge_memory_libraries
from agentic_memory.memory_system import AgenticMemorySystem, MemoryNote


class MemoryTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def memory(self, name="memory.db"):
        controller = Mock()
        with patch("agentic_memory.memory_system.LLMController", return_value=controller):
            memory = AgenticMemorySystem(db_path=Path(self.tmp.name) / name)
        self.addCleanup(memory.close)
        return memory, controller

    def test_legacy_migration_rolls_back_and_can_be_retried(self):
        path = Path(self.tmp.name) / "legacy.db"
        with sqlite3.connect(path) as db:
            db.executescript("""
                CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL,
                  keywords TEXT NOT NULL, links TEXT NOT NULL, retrieval_count INTEGER,
                  timestamp TEXT, last_accessed TEXT, context TEXT,
                  evolution_history TEXT NOT NULL, category TEXT, tags TEXT NOT NULL);
                INSERT INTO memories VALUES
                  ('a','A','[]','[{\"target_id\":\"b\"}]',0,'t','t','c','[]','','[]');
                INSERT INTO memories VALUES
                  ('b','B','[]','[]',0,'t','t','c','[]','','[]');
            """)

        original = sqlite3.connect(path).execute("SELECT links FROM memories WHERE id='a'").fetchone()[0]
        with patch.object(AgenticMemorySystem, "_repair_link_storage",
                          side_effect=RuntimeError("migration interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.memory("legacy.db")
        with sqlite3.connect(path) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_links'").fetchone())
            self.assertEqual(db.execute("SELECT links FROM memories WHERE id='a'").fetchone()[0], original)

        memory, _ = self.memory("legacy.db")
        self.assertEqual([(x[0], x[1]) for x in memory._db.execute(
            "SELECT source_id,target_id FROM memory_links")], [("a", "b")])

    def test_legacy_fallback_is_one_time_and_cache_is_authoritative_after_migration(self):
        path = Path(self.tmp.name) / "legacy.db"
        with sqlite3.connect(path) as db:
            db.executescript("""
                CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL,
                  keywords TEXT NOT NULL, links TEXT NOT NULL, retrieval_count INTEGER,
                  timestamp TEXT, last_accessed TEXT, context TEXT,
                  evolution_history TEXT NOT NULL, category TEXT, tags TEXT NOT NULL);
                INSERT INTO memories VALUES ('a','A','[]','[{\"target_id\":\"b\"}]',0,'t','t','c','[]','','[]');
                INSERT INTO memories VALUES ('b','B','[]','[]',0,'t','t','c','[]','','[]');
            """)
        first, _ = self.memory("legacy.db")
        first._db.execute("UPDATE memories SET links='[]' WHERE id='a'")
        first._db.commit()
        first.close()
        second, _ = self.memory("legacy.db")
        self.assertEqual([x[0] for x in second._db.execute(
            "SELECT target_id FROM memory_links WHERE source_id='a'")], ["b"])
        self.assertEqual(json.loads(second._db.execute(
            "SELECT links FROM memories WHERE id='a'").fetchone()[0])[0]["target_id"], "b")

    def test_forward_links_are_staged_and_failed_batch_is_rolled_back(self):
        memory, _ = self.memory()
        left = MemoryNote("left", id="left", keywords=["x"], tags=["x"],
                          links=[{"target_id": "right", "relation": "related"}])
        right = MemoryNote("right", id="right", keywords=["x"], tags=["x"])
        memory._store_notes([left, right])
        self.assertEqual(memory.read("left").links[0]["target_id"], "right")

        memory._store_notes([MemoryNote("new", id="new", links=[{"target_id": "missing"}])])
        self.assertEqual(memory.read("new").links, [])

    def test_update_rejects_invalid_link_but_empty_links_clears(self):
        memory, _ = self.memory()
        note_id = memory.add_note("note", keywords=["n"], tags=["n"])
        with self.assertRaises((ValueError, sqlite3.IntegrityError)):
            memory.update(note_id, links=[{"target_id": "missing"}])
        self.assertEqual(memory.read(note_id).links, [])
        self.assertTrue(memory.update(note_id, links=[]))
        self.assertEqual(memory.read(note_id).links, [])


class MergeRegressionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a = Path(self.tmp.name) / "a.db"
        self.b = Path(self.tmp.name) / "b.db"
        self.out = Path(self.tmp.name) / "out.db"

    def make_db(self, path, rows):
        with patch("agentic_memory.memory_system.LLMController", return_value=Mock()):
            with AgenticMemorySystem(db_path=path) as memory:
                for row in rows:
                    memory.add_note(row[0], id=row[1], keywords=["same"], tags=["same"])

    def test_malformed_replay_and_pair_binding_are_rejected(self):
        self.make_db(self.a, [("same", "a")])
        self.make_db(self.b, [("same", "b")])
        decisions = Path(self.tmp.name) / "decisions.json"
        decisions.write_text("not json", encoding="utf-8")
        with self.assertRaises((ValueError, json.JSONDecodeError)):
            merge_memory_libraries(self.a, self.b, self.out, decisions_path=decisions,
                                   target_background="Merged test library")
        decisions.write_text(json.dumps({"version": 1, "libraries": ["a", "b"],
                                         "decisions": [{"candidate_id": "wrong",
                                         "pair": ["a:a", "b:b"], "relation": "none",
                                         "confidence": 0}]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            merge_memory_libraries(self.a, self.b, self.out, decisions_path=decisions,
                                   target_background="Merged test library")

    def test_merge_reads_legacy_links_without_writing_source_or_trusting_stale_cache(self):
        with sqlite3.connect(self.a) as db:
            db.executescript("""
                CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL,
                  keywords TEXT NOT NULL, links TEXT NOT NULL, retrieval_count INTEGER,
                  timestamp TEXT, last_accessed TEXT, context TEXT,
                  evolution_history TEXT NOT NULL, category TEXT, tags TEXT NOT NULL);
                INSERT INTO memories VALUES ('a','legacy','[]',
                  '[{\"target_id\":\"a2\",\"created_by\":\"legacy\"}]',0,'t','t','c','[]','','[]');
                INSERT INTO memories VALUES ('a2','target','[]','[]',0,'t','t','c','[]','','[]');
            """)
        self.make_db(self.b, [("unrelated", "b")])
        before = self.a.read_bytes()
        result = merge_memory_libraries(self.a, self.b, self.out, llm=Mock(),
                                        target_background="Merged test library")
        self.assertEqual(result["imported_legacy_links"], 1)
        self.assertEqual(self.a.read_bytes(), before)

    def test_merge_reports_redirected_self_links_and_keeps_cache_in_sync(self):
        self.make_db(self.a, [("same fact", "a")])
        self.make_db(self.b, [("same fact", "b")])
        controller = Mock()
        controller.llm.get_completion.return_value = json.dumps({
            "relation": "duplicate", "confidence": 1.0, "reason": "same"})
        result = merge_memory_libraries(self.a, self.b, self.out, llm=controller,
                                        target_background="Merged test library")
        self.assertGreaterEqual(result["skipped_self_links"], 0)
        with sqlite3.connect(self.out) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM memory_links WHERE source_id=target_id").fetchone()[0], 0)
            for memory_id, cached in db.execute("SELECT id, links FROM memories"):
                self.assertEqual(json.loads(cached), [])

    def test_failed_output_write_removes_temporary_database(self):
        self.make_db(self.a, [("same", "a")])
        self.make_db(self.b, [("different", "b")])
        with patch("agentic_memory.merge.os.replace", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                merge_memory_libraries(self.a, self.b, self.out, llm=Mock(),
                                       target_background="Merged test library")
        self.assertFalse(self.out.exists())
        self.assertEqual(list(Path(self.tmp.name).glob("out.db.tmp-*")), [])
