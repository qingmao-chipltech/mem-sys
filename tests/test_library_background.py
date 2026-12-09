import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agentic_memory import AgenticMemorySystem


class LibraryBackgroundTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "memory.db"
        self.controller = Mock()
        factory = patch("agentic_memory.memory_system.LLMController", return_value=self.controller)
        factory.start()
        self.addCleanup(factory.stop)

    def test_legacy_empty_persistence_clear_and_isolation(self):
        with AgenticMemorySystem(db_path=self.path):
            pass
        with sqlite3.connect(self.path) as db:
            db.execute("DROP TABLE library_settings")
        with AgenticMemorySystem(db_path=self.path) as memory:
            self.assertEqual(memory.get_background(), "")
            memory.set_background("  术语说明\nslot 指发射槽  ")
            with self.assertRaises(ValueError):
                memory.set_background("x" * 4001)
            with self.assertRaises(TypeError):
                memory.set_background(None)
            with sqlite3.connect(self.path) as db:
                db.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON library_settings "
                           "BEGIN SELECT RAISE(ABORT, 'test write failure'); END;")
            with self.assertRaises(sqlite3.IntegrityError):
                memory.set_background("new value")
        with AgenticMemorySystem(db_path=self.path) as memory, AgenticMemorySystem(
                db_path=self.path.with_name("other.db")) as other:
            self.assertEqual(memory.get_background(), "术语说明\nslot 指发射槽")
            self.assertEqual(other.get_background(), "")
            memory.set_background(" \n ")
        with AgenticMemorySystem(db_path=self.path) as memory:
            self.assertEqual(memory.get_background(), "")
        self.controller.llm.get_completion.assert_not_called()

    def test_prompt_scope_and_single_add_snapshot(self):
        completion = self.controller.llm.get_completion
        metadata = {"context": "topic", "keywords": ["slot"], "tags": ["tag"]}
        with AgenticMemorySystem(db_path=self.path) as memory:
            completion.return_value = json.dumps(metadata)
            memory.analyze_content("slot pressure")
            baseline = completion.call_args.args[0]
            memory.add_note("slot pressure", **metadata)
            memory.set_background("first glossary")

            def respond(prompt, response_format):
                if "Extract metadata describing the memory note" in prompt:
                    with AgenticMemorySystem(db_path=self.path) as writer:
                        writer.set_background("second glossary")
                    return json.dumps(metadata)
                if "Extract metadata describing the memory the search query" in prompt:
                    return json.dumps({**metadata, "category": ""})
                return json.dumps({"should_evolve": False})

            completion.reset_mock()
            completion.side_effect = respond
            memory.add_note("slot pressure", link_condition_prompt="explicit condition")
            metadata_prompt, evolution_prompt = [call.args[0] for call in completion.call_args_list]
            for prompt in (metadata_prompt, evolution_prompt):
                self.assertIn('"first glossary"', prompt)
                self.assertNotIn("second glossary", prompt)
            self.assertIn("explicit condition", evolution_prompt)
            self.assertTrue(memory.search("slot"))
            self.assertIn('"second glossary"', completion.call_args.args[0])
            memory.set_background("")
            memory.analyze_content("slot pressure")
            self.assertEqual(completion.call_args.args[0], baseline)
        for call in self.controller.check_available.call_args_list:
            self.assertEqual(call.args, ())
            self.assertEqual(call.kwargs, {})
