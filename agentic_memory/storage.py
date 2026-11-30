"""SQLite schema shared by ordinary libraries and offline fusion."""
from datetime import datetime, timezone

VERSION = 1
NOTE_FIELDS = ('id', 'content', 'keywords', 'retrieval_count', 'timestamp',
               'last_accessed', 'context', 'evolution_history', 'category', 'tags')
JSON_FIELDS = ('keywords', 'evolution_history', 'tags')
LINK_FIELDS = ('target_id', 'relation', 'confidence', 'reason', 'created_by',
               'created_at', 'model')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def check_schema(db):
    if db.execute('PRAGMA user_version').fetchone()[0] != VERSION:
        raise ValueError('Unsupported memory database schema; create a new library (no legacy migration)')


def initialize(db):
    db.execute('PRAGMA foreign_keys = ON')
    if (db.execute('PRAGMA user_version').fetchone()[0] or
            db.execute('SELECT 1 FROM sqlite_master WHERE name NOT LIKE \'sqlite_%\'').fetchone()):
        check_schema(db)
        return
    db.executescript(f'''
        BEGIN IMMEDIATE;
        CREATE TABLE memories (
            id TEXT NOT NULL PRIMARY KEY, content TEXT NOT NULL, keywords TEXT NOT NULL,
            retrieval_count INTEGER, timestamp TEXT, last_accessed TEXT, context TEXT,
            evolution_history TEXT NOT NULL, category TEXT, tags TEXT NOT NULL
        );
        CREATE TABLE memory_links (
            source_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            target_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            relation TEXT NOT NULL CHECK (relation IN ('related', 'conflict')),
            confidence REAL CHECK (confidence BETWEEN 0 AND 1), reason TEXT,
            created_by TEXT NOT NULL, created_at TEXT NOT NULL, model TEXT,
            PRIMARY KEY (source_id, target_id, relation), CHECK (source_id <> target_id)
        );
        CREATE INDEX memory_links_target ON memory_links(target_id);
        CREATE TABLE merge_batches (id TEXT PRIMARY KEY, sources TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE memory_sources (
            batch_id TEXT NOT NULL REFERENCES merge_batches(id), source_side TEXT NOT NULL,
            source_memory_id TEXT NOT NULL, memory_id TEXT REFERENCES memories(id) ON DELETE SET NULL,
            original_json TEXT NOT NULL, is_canonical INTEGER NOT NULL,
            PRIMARY KEY (batch_id, source_side, source_memory_id)
        );
        CREATE TABLE merge_decisions (
            batch_id TEXT NOT NULL REFERENCES merge_batches(id), candidate_id TEXT NOT NULL,
            relation TEXT NOT NULL, status TEXT NOT NULL, decision_json TEXT NOT NULL,
            PRIMARY KEY (batch_id, candidate_id)
        );
        CREATE TABLE memory_revisions (
            id INTEGER PRIMARY KEY, batch_id TEXT NOT NULL REFERENCES merge_batches(id),
            memory_id TEXT REFERENCES memories(id) ON DELETE SET NULL, revision_type TEXT NOT NULL,
            status TEXT NOT NULL, previous_json TEXT NOT NULL, new_json TEXT,
            reason TEXT, model TEXT, created_at TEXT NOT NULL
        );
        PRAGMA user_version = {VERSION};
        COMMIT;
    ''')


def put_link(db, source_id, link):
    target = link['target_id']
    if not isinstance(target, str) or not target:
        raise ValueError('target_id must be a nonempty string')
    db.execute('INSERT INTO memory_links VALUES (?,?,?,?,?,?,?,?)', (
        source_id, target, link.get('relation', 'related'), link.get('confidence'),
        link.get('reason'), link.get('created_by', 'manual'), link.get('created_at') or now(),
        link.get('model')))
