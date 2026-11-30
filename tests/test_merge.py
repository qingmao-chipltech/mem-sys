import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from agentic_memory.memory_system import AgenticMemorySystem
from agentic_memory.merge import merge_memory_libraries


class Model:
    model = 'test-model'

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get_completion(self, prompt, response_format, temperature):
        fields = response_format['json_schema']['schema']['properties']
        data = json.loads(prompt.split('\n', 1)[1].split('\n', 1)[1])
        self.calls.append(fields)
        return json.dumps(self.handler(fields, data))


def classification(relation):
    return dict(relation=relation, confidence=.9, reason='test evidence')


def rewrite(content):
    return dict(content=content, context='clarified', keywords=['evidence'], tags=['reviewed'])


class TestMerge(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.a, self.b, self.target, self.plan = [base / name for name in
                                                 ('a.db', 'b.db', 'out.db', 'decisions.json')]
        controller = patch('agentic_memory.memory_system.LLMController')
        self.addCleanup(controller.stop)
        controller.start().return_value.llm.get_completion.return_value = '{}'

    def seed(self, path, notes):
        with AgenticMemorySystem(db_path=path) as system:
            for nid, content, category in notes:
                system.add_note(content, id=nid, category=category)

    def apply(self, **kwargs):
        return merge_memory_libraries(self.a, self.b, self.target, **kwargs)

    def sql(self, query):
        with closing(sqlite3.connect(self.target)) as db:
            return db.execute(query).fetchall()

    def test_reviewed_duplicate_uses_neighbors_and_redirects(self):
        self.seed(self.a, [('same', 'python budget', 'a'), ('context', 'supporting evidence', '')])
        self.seed(self.b, [('same', 'python budget overview', 'b')])
        with AgenticMemorySystem(db_path=self.a) as system:
            system.update('context', links=[dict(target_id='same')])
        originals = [path.read_bytes() for path in (self.a, self.b)]
        preview = Model(lambda fields, data: classification('related'))
        self.apply(dry_run=True, decisions_path=self.plan, llm=preview)
        self.assertFalse(self.target.exists())
        doc = json.loads(self.plan.read_text())
        decision = doc['decisions'][0]
        decision.update(relation='duplicate', canonical_side='right', decision_source='manual')
        self.plan.write_text(json.dumps(doc))
        reviewed = self.plan.read_bytes()

        def generate(fields, data):
            self.assertEqual(set(fields), {'memory', 'summary'})
            self.assertEqual(len(data['memories']), 2)
            self.assertIn('supporting evidence', [item['memory']['content'] for item in data['related']])
            return dict(memory=rewrite('canonical budget'), summary='combined')

        model = Model(generate)
        report = self.apply(decisions_path=self.plan, llm=model)
        self.assertEqual(report['duplicates_absorbed'], 1)
        self.assertEqual(report['rewrites_completed'], 1)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(self.plan.read_bytes(), reviewed)
        self.assertEqual([path.read_bytes() for path in (self.a, self.b)], originals)
        self.assertEqual(self.sql('SELECT count(distinct memory_id) FROM memory_sources '
                                  "WHERE source_memory_id='same'"), [(1,)])
        with AgenticMemorySystem(db_path=self.target) as system:
            hits = system.search_agentic('supporting evidence', k=2)
            self.assertEqual([(h['content'], h['category']) for h in hits],
                             [('supporting evidence', ''), ('canonical budget', 'b')])
            system.update(hits[0]['id'], context='updated')
            self.assertEqual(system.read(hits[0]['id']).links[0]['target_id'], hits[1]['id'])
            system.delete(hits[1]['id'])
            self.assertEqual(system.read(hits[0]['id']).links, [])

    def test_conflict_rewrites_separately_and_preserves_categories(self):
        self.seed(self.a, [('same', 'office temperature 18', 'a'), ('neighbor', 'sensor evidence', '')])
        self.seed(self.b, [('same', 'office temperature 24', 'b')])
        with AgenticMemorySystem(db_path=self.a) as system:
            system.update('same', links=[dict(target_id='neighbor')])

        def model(fields, data):
            if 'relation' in fields:
                return classification('conflict')
            self.assertEqual(len(data['conflicts']), 1)
            self.assertTrue(data['related'])
            return {**{k: rewrite(v['content'] + ' as recorded') for k, v in data['memories'].items()},
                    'summary': 'different readings'}

        report = self.apply(llm=Model(model))
        self.assertEqual((report['conflict_links'], report['rewrites_completed']), (2, 2))
        self.assertEqual(self.sql("SELECT content,category FROM memories WHERE category<>'' ORDER BY category"),
                         [('office temperature 18 as recorded', 'a'), ('office temperature 24 as recorded', 'b')])
        self.assertEqual(self.sql('SELECT DISTINCT status,revision_type FROM memory_revisions'),
                         [('resolved', 'merge_conflict_rewrite')])

    def test_bad_rewrite_and_bad_classification_are_pending(self):
        self.seed(self.a, [('same', 'office temperature 18', 'a')])
        self.seed(self.b, [('same', 'office temperature 24', 'b')])
        report = self.apply(dry_run=True, decisions_path=self.plan, llm=Model(lambda f, d: {}))
        self.assertEqual(report['pending'], 1)
        report = self.apply(decisions_path=self.plan, llm=Model(lambda f, d: self.fail('must not classify')))
        self.assertEqual((report['pending_classifications'], report['output_notes']), (1, 2))
        self.assertEqual(self.sql('SELECT status FROM merge_decisions'), [('pending',)])
        self.target.unlink()
        report = self.apply(llm=Model(lambda f, d: classification('conflict') if 'relation' in f else
                                      dict(memory_1=rewrite('partial'), memory_2={}, summary='invalid')))
        self.assertEqual(report['rewrites_pending'], 2)
        self.assertEqual(self.sql('SELECT content FROM memories ORDER BY content'),
                         [('office temperature 18',), ('office temperature 24',)])

    def test_stale_snapshot_and_tampered_candidate_ref_rejected(self):
        self.seed(self.a, [('a', 'python', '')])
        self.seed(self.b, [('b', 'python', '')])
        model = Model(lambda fields, data: classification('none'))
        self.apply(dry_run=True, decisions_path=self.plan, llm=model)
        original = self.plan.read_text()
        doc = json.loads(original)
        doc['decisions'][0]['right']['id'] = 'unknown'
        self.plan.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'candidate'):
            self.apply(decisions_path=self.plan)
        self.plan.write_text(original)
        self.seed(self.b, [('new', 'python archive', '')])
        with self.assertRaisesRegex(ValueError, 'snapshot'):
            self.apply(decisions_path=self.plan)
        self.assertFalse(self.target.exists())

    def test_publish_preserves_existing_target(self):
        self.seed(self.a, [('a', 'python', '')])
        self.seed(self.b, [('b', 'python', '')])

        def model(fields, data):
            self.target.write_text('created while fusion ran')
            return classification('related')

        with self.assertRaises(FileExistsError):
            self.apply(llm=Model(model))
        self.assertEqual(self.target.read_text(), 'created while fusion ran')
        self.assertEqual(list(self.target.parent.glob('.memory-fusion-*')), [])

    def test_legacy_database_is_rejected(self):
        self.seed(self.a, [])
        with closing(sqlite3.connect(self.b)) as db:
            db.execute('CREATE TABLE memories (id TEXT, links TEXT)')
        with self.assertRaisesRegex(ValueError, 'no legacy migration'):
            self.apply()
        self.assertFalse(self.target.exists())
