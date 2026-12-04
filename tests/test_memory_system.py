import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from agentic_memory.memory_system import AgenticMemorySystem, MemoryNote
from datetime import datetime

class TestAgenticMemorySystem(unittest.TestCase):
    def setUp(self):
        """Set up test environment before each test."""
        patcher = patch("agentic_memory.memory_system.LLMController")
        self.addCleanup(patcher.stop)
        controller = patcher.start()
        self.complete = controller.return_value.llm.get_completion
        self.complete.side_effect = lambda prompt, **kwargs: (
            '{"should_evolve": false}' if "nearest neighbors" in prompt
            else '{"keywords": [], "context": "General", "tags": []}'
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db_path = Path(directory.name) / "memory.db"
        self.memory_system = AgenticMemorySystem(db_path=self.db_path)
        self.addCleanup(self.memory_system.close)
        
    def test_create_memory(self):
        """Test creating a new memory with complete metadata."""
        content = "Test memory content"
        tags = ["test", "memory"]
        keywords = ["test", "content"]
        links = ["link1", "link2"]
        context = "Test context"
        category = "Test category"
        timestamp = datetime.now().strftime("%Y%m%d%H%M")
        
        memory_id = self.memory_system.add_note(
            content=content,
            tags=tags,
            keywords=keywords,
            links=links,
            context=context,
            category=category,
            timestamp=timestamp
        )
        
        # Verify memory was created
        self.assertIsNotNone(memory_id)
        memory = self.memory_system.read(memory_id)
        self.assertIsNotNone(memory)
        self.assertEqual(memory.content, content)
        self.assertEqual(memory.tags, tags)
        self.assertEqual(memory.keywords, keywords)
        # Invalid targets are dropped and logged; memory_links is authoritative.
        self.assertEqual(memory.links, [])
        self.assertEqual(memory.context, context)
        self.assertEqual(memory.category, category)
        self.assertEqual(memory.timestamp, timestamp)
        
    def test_memory_metadata_persistence(self):
        """Test that memory metadata is included in BM25 search results."""
        # Create a memory with complex metadata
        content = "Complex test memory"
        tags = ["test", "complex", "metadata"]
        keywords = ["test", "complex", "keywords"]
        links = ["link1", "link2", "link3"]
        context = "Complex test context"
        category = "Complex test category"
        timestamp = datetime.now().strftime("%Y%m%d%H%M")
        evolution_history = ["evolution1", "evolution2"]
        
        memory_id = self.memory_system.add_note(
            content=content,
            tags=tags,
            keywords=keywords,
            links=links,
            context=context,
            category=category,
            timestamp=timestamp,
            evolution_history=evolution_history
        )
        
        # Search for the memory using BM25
        results = self.memory_system.search_agentic(content, k=1)
        self.assertGreater(len(results), 0)
        
        # Verify metadata in search results
        result = results[0]
        self.assertEqual(result['content'], content)
        self.assertEqual(result['tags'], tags)
        self.assertEqual(result['keywords'], keywords)
        self.assertEqual(result['context'], context)
        self.assertEqual(result['category'], category)
        
    def test_memory_update(self):
        """Test updating memory metadata and the corresponding BM25 index."""
        # Create initial memory
        content = "Initial content"
        memory_id = self.memory_system.add_note(content=content)
        
        # Update memory with new metadata
        new_content = "Updated content"
        new_tags = ["updated", "tags"]
        new_keywords = ["updated", "keywords"]
        new_context = "Updated context"
        
        success = self.memory_system.update(
            memory_id,
            content=new_content,
            tags=new_tags,
            keywords=new_keywords,
            context=new_context
        )
        
        self.assertTrue(success)
        
        self.assertEqual(self.memory_system.search("Initial"), [])
        # Verify updates in BM25 results
        results = self.memory_system.search_agentic(new_content, k=1)
        self.assertGreater(len(results), 0)
        result = results[0]
        self.assertEqual(result['content'], new_content)
        self.assertEqual(result['tags'], new_tags)
        self.assertEqual(result['keywords'], new_keywords)
        self.assertEqual(result['context'], new_context)
        
    def test_memory_relationships(self):
        """Test memory relationships and linked memories."""
        # Create related memories
        content1 = "First memory"
        content2 = "Second memory"
        content3 = "Third memory"
        
        id1 = self.memory_system.add_note(content1)
        id2 = self.memory_system.add_note(content2)
        id3 = self.memory_system.add_note(content3)
        
        # Add relationships
        memory1 = self.memory_system.read(id1)
        memory2 = self.memory_system.read(id2)
        memory3 = self.memory_system.read(id3)
        
        memory1.links.append(id2)
        memory2.links.append(id1)
        memory2.links.append(id3)
        memory3.links.append(id2)
        
        # Update memories with relationships
        self.memory_system.update(id1, links=memory1.links)
        self.memory_system.update(id2, links=memory2.links)
        self.memory_system.update(id3, links=memory3.links)
        
        # Test relationship retrieval
        results = self.memory_system.search_agentic("First", k=3)
        self.assertEqual([hit['id'] for hit in results], [id1, id2])
        self.assertTrue(results[1]['is_neighbor'])
        self.assertIn(content2, self.memory_system.find_related_memories_raw("First", k=1))
        
        # Verify relationships are maintained
        memory1_updated = self.memory_system.read(id1)
        self.assertIn(id2, [link["target_id"] for link in memory1_updated.links])
        
    def test_memory_evolution(self):
        """Test memory evolution system with BM25."""
        # Create related memories
        contents = [
            "Deep learning neural networks",
            "Neural network architectures",
            "Training deep neural networks"
        ]
        
        memory_ids = []
        for content in contents:
            memory_id = self.memory_system.add_note(content)
            memory_ids.append(memory_id)
            
        # Verify that memories have been properly evolved
        for memory_id in memory_ids:
            memory = self.memory_system.read(memory_id)
            self.assertIsNotNone(memory.tags)
            self.assertIsNotNone(memory.context)
            self.assertIsNotNone(memory.keywords)
            
        # Test evolution through search
        results = self.memory_system.search_agentic("neural networks", k=3)
        self.assertGreater(len(results), 0)
        
        # Verify evolution metadata
        for result in results:
            self.assertIsNotNone(result['tags'])
            self.assertIsNotNone(result['context'])
            self.assertIsNotNone(result['keywords'])
            
    def test_memory_deletion(self):
        """Test memory deletion from the BM25 index."""
        # Create and delete a memory
        content = "Memory to delete"
        memory_id = self.memory_system.add_note(content)
        
        # Verify memory exists
        memory = self.memory_system.read(memory_id)
        self.assertIsNotNone(memory)
        self.assertEqual(self.memory_system.search(content, k=1)[0]['id'], memory_id)
        
        # Delete memory
        success = self.memory_system.delete(memory_id)
        self.assertTrue(success)
        
        # Verify deletion
        memory = self.memory_system.read(memory_id)
        self.assertIsNone(memory)
        
        # Verify memory is removed from the BM25 index
        results = self.memory_system.search_agentic(content, k=1)
        self.assertEqual(len(results), 0)
        
    def test_memory_consolidation(self):
        """Test memory consolidation with BM25."""
        # Create multiple memories
        contents = [
            "Memory 1",
            "Memory 2",
            "Memory 3"
        ]
        
        for content in contents:
            self.memory_system.add_note(content)
            
        # Force consolidation
        self.memory_system.consolidate_memories()
        
        # Verify memories are still accessible
        for content in contents:
            results = self.memory_system.search_agentic(content, k=1)
            self.assertGreater(len(results), 0)
            self.assertEqual(results[0]['content'], content)
            
    def test_find_related_memories(self):
        """Test finding related memories."""
        # Create test memories
        contents = [
            "Python programming language",
            "Python data science",
            "Machine learning with Python",
            "Web development with JavaScript"
        ]
        
        for content in contents:
            self.memory_system.add_note(content)
            
        # Test finding related memories
        text, ids = self.memory_system.find_related_memories("Python", k=2)
        self.assertEqual(len(ids), 2)
        for memory_id in ids:
            self.assertIn(f"memory_id:{memory_id}\t", text)
        
    def test_find_related_memories_raw(self):
        """Test finding related memories with raw format."""
        # Create test memories
        contents = [
            "Python programming language",
            "Python data science",
            "Machine learning with Python"
        ]
        
        for content in contents:
            self.memory_system.add_note(content)
            
        # Test finding related memories in raw format
        results = self.memory_system.find_related_memories_raw("Python", k=2)
        self.assertIn("Python", results)
        
    def test_process_memory(self):
        """Test memory processing and evolution."""
        # Create a test memory
        content = "Test memory for processing"
        memory_id = self.memory_system.add_note(content)
        
        # Get the memory
        memory = self.memory_system.read(memory_id)
        
        # Process the memory
        should_evolve, processed_memory = self.memory_system.process_memory(memory)
        
        # Verify processing results
        self.assertIsInstance(should_evolve, bool)
        self.assertIsInstance(processed_memory, MemoryNote)
        self.assertIsNotNone(processed_memory.tags)
        self.assertIsNotNone(processed_memory.context)
        self.assertIsNotNone(processed_memory.keywords)

    def test_no_lexical_match_skips_evolution(self):
        self.memory_system.add_note("Redis", keywords=["cache"], tags=["database"], context="infra")
        self.complete.reset_mock()
        self.memory_system.add_note("Python", keywords=["code"], tags=["language"],
                                    context="scripting", category="software")
        self.complete.assert_not_called()
        self.assertEqual(self.memory_system.search("unrelated"), [])
        self.assertEqual(self.memory_system.search_agentic("unrelated"), [])
        self.assertEqual(self.memory_system.find_related_memories("unrelated"), ("", []))

    def test_custom_link_condition_prompt_is_passed_to_evolution(self):
        self.memory_system.add_note("Redis cache", tags=["cache"], context="infra")
        self.complete.reset_mock()
        self.complete.return_value = json.dumps({
            "should_evolve": False, "actions": [], "suggested_connections": [],
            "tags_to_update": [], "new_context_neighborhood": [],
            "new_tags_neighborhood": [],
        })
        self.memory_system.add_note(
            "Redis cache persistence", keywords=["cache"], tags=["storage"],
            context="infra", link_condition_prompt="仅当两个记忆讨论同一个持久化方案时才建立链接。",
        )
        self.assertIn("仅当两个记忆讨论同一个持久化方案时才建立链接。",
                      self.complete.call_args.args[0])

    def test_instance_link_condition_prompt_is_used_by_default(self):
        self.memory_system.link_condition_prompt = "必须属于同一个项目。"
        self.memory_system.add_note("项目 Alpha 的缓存", tags=["cache"], context="Alpha")
        self.complete.reset_mock()
        self.complete.return_value = json.dumps({
            "should_evolve": False, "actions": [], "suggested_connections": [],
            "tags_to_update": [], "new_context_neighborhood": [],
            "new_tags_neighborhood": [],
        })
        self.memory_system.add_note("项目 Alpha 的数据库", tags=["db"], context="Alpha")
        self.assertIn("必须属于同一个项目。", self.complete.call_args.args[0])

    def test_evolution_refreshes_neighbor_metadata_in_index(self):
        original = self.memory_system.add_note("Redis 缓存", tags=["旧标签"])
        self.assertEqual(self.memory_system.search("旧标签")[0]['id'], original)
        self.complete.side_effect = [json.dumps({
            "should_evolve": True,
            "actions": ["update_neighbor"],
            "new_tags_neighborhood": [["持久化"]],
            "new_context_neighborhood": ["数据恢复"],
        })]
        self.memory_system.add_note("Redis", keywords=["缓存"], tags=["配置"],
                                    context="部署", category="运维")
        self.complete.side_effect = None
        self.complete.return_value = "{}"
        self.assertEqual(self.memory_system.search("持久化")[0]['id'], original)
        self.assertEqual(self.memory_system.search("数据恢复")[0]['id'], original)
        self.assertEqual(self.memory_system.search("旧标签"), [])

    def test_legacy_model_name_is_ignored(self):
        with self.assertWarns(DeprecationWarning):
            with AgenticMemorySystem(model_name="unused", db_path=self.db_path) as memory_system:
                self.assertEqual(memory_system.search("test"), [])

    def test_memory_systems_keep_separate_indexes(self):
        original = self.memory_system.add_note("Redis")
        with AgenticMemorySystem(db_path=self.db_path.with_name("other.db")) as other:
            self.assertEqual(other.search("Redis"), [])
        self.assertEqual(self.memory_system.search("Redis")[0]['id'], original)

    def test_reopen_restores_fields_search_and_links(self):
        linked_id = self.memory_system.add_note("归档", id="archive")
        note_id = self.memory_system.add_note(
            "用户偏好", keywords=["报表"], context="月度总结", tags=["自动化"],
            links=[linked_id], timestamp="202511261200", last_accessed="202511261201",
            retrieval_count=4, category="习惯", evolution_history=[{"action": "新增"}],
        )
        expected = vars(self.memory_system.read(note_id))
        self.memory_system.close()
        self.complete.reset_mock()

        with AgenticMemorySystem(db_path=self.db_path) as reopened:
            self.assertEqual(vars(reopened.read(note_id)), expected)
            self.complete.assert_not_called()
            hits = reopened.search_agentic("自动化", k=2)
            self.assertEqual([hit['id'] for hit in hits], [note_id, linked_id])
            self.assertTrue(hits[1]['is_neighbor'])
            reopened.read(note_id).links.clear()
            self.assertEqual(
                [link["target_id"] for link in reopened.read(note_id).links],
                [linked_id],
            )
        self.complete.assert_called_once()

    def test_reopen_after_update_and_delete(self):
        note_id = self.memory_system.add_note("original")
        removed_id = self.memory_system.add_note("discard")
        self.assertTrue(self.memory_system.update(note_id, content="revised", context=""))
        self.assertTrue(self.memory_system.delete(removed_id))
        self.memory_system.close()

        with AgenticMemorySystem(db_path=self.db_path) as reopened:
            self.assertEqual(reopened.read(note_id).context, "")
            self.assertEqual(reopened.search("revised")[0]['id'], note_id)
            self.assertEqual(reopened.search("original discard"), [])
            self.assertIsNone(reopened.read(removed_id))

    def test_evolution_and_note_are_committed_together(self):
        original = self.memory_system.add_note("Redis 缓存", tags=["旧标签"])
        response = json.dumps({
            "should_evolve": True, "actions": ["update_neighbor"],
            "new_tags_neighborhood": [["持久化"]],
            "new_context_neighborhood": ["数据恢复"],
        })
        self.complete.return_value = response
        self.complete.side_effect = None
        fields = dict(id="new", keywords=["缓存"], tags=["配置"], context="部署", category="运维")
        with closing(sqlite3.connect(self.db_path)) as database, database:
            database.execute("""
                CREATE TRIGGER reject_new BEFORE INSERT ON memories WHEN NEW.id = 'new'
                BEGIN SELECT RAISE(ABORT, 'test write failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.memory_system.add_note("Redis", **fields)
        self.assertIsNone(self.memory_system.read("new"))
        self.assertEqual(self.memory_system.read(original).tags, ["旧标签"])
        self.assertEqual(self.memory_system.search("旧标签")[0]['id'], original)
        with closing(sqlite3.connect(self.db_path)) as database, database:
            database.execute("DROP TRIGGER reject_new")
        self.memory_system.add_note("Redis", **fields)
        self.memory_system.close()

        with AgenticMemorySystem(db_path=self.db_path) as reopened:
            self.assertIsNotNone(reopened.read("new"))
            self.assertEqual(reopened.read(original).context, "数据恢复")
            self.assertEqual(reopened.search("持久化")[0]['id'], original)
            self.assertEqual(reopened.search("旧标签"), [])

    def test_database_path_from_environment(self):
        with patch.dict(os.environ, {"AGENTIC_MEMORY_DB_PATH": str(self.db_path)}):
            with AgenticMemorySystem() as memory:
                note_id = memory.add_note("persistent")
            with AgenticMemorySystem() as memory:
                self.assertEqual(memory.search("persistent")[0]['id'], note_id)
        for path in ("", ":memory:", "file::memory:?cache=shared"):
            with self.assertRaises(ValueError):
                AgenticMemorySystem(db_path=path)

    def test_llm_query_metadata_ranks_by_category(self):
        fields = dict(context="月度简报", keywords=["汇总"], tags=["模板"])
        other = self.memory_system.add_note("笔记甲", **fields, category="行政")
        target = self.memory_system.add_note("笔记乙", **fields, category="财务")
        self.complete.reset_mock()
        self.complete.side_effect = None
        self.complete.return_value = json.dumps({**fields, "category": "财务"})

        hits = self.memory_system.search("我想找之前那份资料", k=2)
        self.assertEqual([hit["id"] for hit in hits], [target, other])
        self.assertGreater(hits[0]["score"], hits[1]["score"])
        self.assertEqual(hits[0]["category"], "财务")
        self.complete.assert_called_once()
        self.assertIn("我想找之前那份资料", self.complete.call_args.args[0])
        schema = self.complete.call_args.kwargs["response_format"]["json_schema"]["schema"]
        self.assertEqual(set(schema["required"]), {"context", "keywords", "tags", "category"})
        self.assertEqual(self.memory_system.search_agentic("我想找之前那份资料", k=1)[0]["id"], target)

    def test_note_without_category_ignores_llm_category(self):
        self.complete.side_effect = None
        self.complete.return_value = '{"tags":["模板"],"category":"财务"}'
        note_id = self.memory_system.add_note("笔记")
        note = self.memory_system.read(note_id)
        self.assertEqual(note.category, "")
        self.assertEqual(note.tags, ["模板"])
        schema = self.complete.call_args.kwargs["response_format"]["json_schema"]["schema"]
        self.assertEqual(set(schema["properties"]), {"context", "keywords", "tags"})
        self.assertNotIn("category", self.complete.call_args.args[0])
        self.complete.return_value = '{"category":"财务"}'
        self.assertEqual(self.memory_system.search("找资料"), [])

    def test_missing_category_alone_does_not_trigger_extraction(self):
        note_id = self.memory_system.add_note("笔记", context="简报", keywords=["汇总"], tags=["模板"])
        self.assertEqual(self.memory_system.read(note_id).category, "")
        self.complete.assert_not_called()

    def test_manual_category_is_searchable_after_update_and_reopen(self):
        self.complete.side_effect = None
        self.complete.return_value = '{"category":"行政"}'
        note_id = self.memory_system.add_note("笔记", category="财务")
        self.assertEqual(self.memory_system.read(note_id).category, "财务")
        self.complete.return_value = '{"category":"财务"}'
        self.assertEqual(self.memory_system.search("找资料")[0]["id"], note_id)
        self.memory_system.update(note_id, category="行政")
        self.assertEqual(self.memory_system.search("找资料"), [])
        self.complete.return_value = '{"category":"行政"}'
        with AgenticMemorySystem(db_path=self.db_path) as reopened:
            self.assertEqual(reopened.search("找资料")[0]["id"], note_id)

    def test_query_extraction_failure_falls_back_to_text(self):
        note_id = self.memory_system.add_note("Redis")
        for response in ("[]", "not json", '{"context":3,"keywords":"bad","tags":[null]}'):
            with self.subTest(response=response):
                self.complete.side_effect = None
                self.complete.return_value = response
                self.assertEqual(self.memory_system.search("Redis")[0]["id"], note_id)
        self.complete.side_effect = RuntimeError("unavailable")
        self.assertEqual(self.memory_system.search("Redis")[0]["id"], note_id)
        self.complete.reset_mock()
        self.assertEqual(self.memory_system.search("..."), [])
        self.assertEqual(self.memory_system.search("Redis", k=0), [])
        self.complete.assert_not_called()

    def test_default_database_is_persistent(self):
        previous_directory = os.getcwd()
        try:
            os.chdir(self.db_path.parent)
            with patch.dict(os.environ):
                os.environ.pop("AGENTIC_MEMORY_DB_PATH", None)
                with AgenticMemorySystem() as memory:
                    note_id = memory.add_note("default persistence")
                self.assertTrue(self.db_path.is_file())
                with AgenticMemorySystem() as memory:
                    self.assertEqual(memory.read(note_id).content, "default persistence")
        finally:
            os.chdir(previous_directory)

if __name__ == '__main__':
    unittest.main()
