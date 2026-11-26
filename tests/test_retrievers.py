import unittest

from agentic_memory.retrievers import BM25Retriever


class TestBM25Retriever(unittest.TestCase):
    def test_lexical_ranking_and_top_k(self):
        retriever = BM25Retriever()
        retriever.add_document("Redis cache eviction", {}, "exact")
        retriever.add_document("Redis cluster replicas", {}, "partial")
        retriever.add_document("PostgreSQL backup", {}, "unrelated")

        hits = retriever.search("ＲＥＤＩＳ cache")
        self.assertEqual([hit['id'] for hit in hits], ["exact", "partial"])
        self.assertGreater(hits[0]['score'], hits[1]['score'])
        self.assertEqual(retriever.search("redis cache", k=1), hits[:1])

    def test_chinese_and_metadata_fields(self):
        retriever = BM25Retriever()
        retriever.add_document("部署手册", {
            "keywords": ["缓存穿透"], "tags": ["高可用"], "context": "如何处理缓存失效",
        }, "note")
        for query in ("部署", "穿透", "高可用", "缓存失效", "册"):
            with self.subTest(query=query):
                self.assertEqual(retriever.search(query)[0]['id'], "note")
        self.assertEqual(retriever.search("志愿者"), [])

    def test_empty_queries_and_tokenless_documents(self):
        retriever = BM25Retriever()
        self.assertEqual(retriever.search("cache"), [])
        retriever.add_document("...", {}, "punctuation")
        self.assertEqual(retriever.search("cache"), [])
        retriever.add_document("cache", {}, "note")
        self.assertEqual([hit['id'] for hit in retriever.search("cache")], ["note"])
        self.assertEqual(retriever.search("cache", k=0), [])
        self.assertEqual(retriever.search("..."), [])
        retriever.add_document("...", {}, "note")
        self.assertEqual(retriever.search("cache"), [])

    def test_structured_metadata_matches_only_corresponding_fields(self):
        retriever = BM25Retriever()
        retriever.add_document("notes", {
            "context": "部署手册", "keywords": ["缓存穿透"], "tags": ["高可用"], "category": "运维",
        }, "note")
        retriever.add_document("部署手册 缓存穿透 高可用 运维", {
            "keywords": ["部署手册", "运维"], "tags": ["缓存穿透"], "category": "高可用",
        }, "cross-field")
        for metadata in ({"context": "部署手册"}, {"keywords": ["缓存穿透"]},
                         {"tags": ["高可用"]}, {"category": "运维"}):
            with self.subTest(metadata=metadata):
                hits = retriever.search("ignored text", metadata=metadata)
                self.assertEqual([hit["id"] for hit in hits], ["note"])
