"""Offline two-library merge with reviewable decisions.

The merge deliberately writes a new database.  Source databases are only read.
"""
import hashlib
import json
import logging
import math
import os
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .library_settings import (
    ensure_library_settings, normalize_background, with_library_background, write_background,
)
from .llm_controller import LLMController
from .link_storage import LINK_SCHEMA_VERSION, parse_legacy_links
from .retrievers import BM25Retriever

logger = logging.getLogger(__name__)


RELATIONS = {"duplicate", "related", "conflict", "none"}


def _now():
    return datetime.now().strftime("%Y%m%d%H%M%S")


def _fingerprint(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path: str) -> List[Dict[str, Any]]:
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        db.row_factory = sqlite3.Row
        has_link_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_links'"
        ).fetchone() is not None
        authoritative = (db.execute("PRAGMA user_version").fetchone()[0] >= LINK_SCHEMA_VERSION
                         or bool(db.execute("PRAGMA foreign_key_list(memory_links)").fetchall()))
        table_links = {}
        if has_link_table:
            for link in db.execute(
                    "SELECT source_id, target_id, relation, confidence, reason, "
                    "created_by, created_at, model FROM memory_links"):
                table_links.setdefault(link[0], []).append({
                    "target_id": link[1], "relation": link[2], "confidence": link[3],
                    "reason": link[4], "created_by": link[5], "created_at": link[6],
                    "model": link[7]})
        rows = []
        for row in db.execute("SELECT * FROM memories ORDER BY rowid"):
            item = dict(row)
            for key in ("keywords", "evolution_history", "tags"):
                item[key] = json.loads(item.get(key) or "[]")
            item["links_from_legacy"] = not authoritative and item["id"] not in table_links
            item["links"] = (list(parse_legacy_links(item.get("links"), item["id"]))
                             if item["links_from_legacy"] else table_links.get(item["id"], []))
            rows.append(item)
        return rows


def _validate_saved_decisions(saved, all_items, names, background_sha256):
    if not isinstance(saved, dict) or type(saved.get("version")) is not int or saved["version"] != 1:
        raise ValueError("invalid merge decision file")
    if "background_sha256" not in saved:
        raise ValueError("decision file is missing background_sha256; regenerate it with a dry run "
                         "using the intended target_background")
    if saved["background_sha256"] != background_sha256:
        raise ValueError("decision file does not match target_background; use the original "
                         "target_background or regenerate the file with a dry run")
    if saved.get("libraries") != names:
        raise ValueError("decision file does not match library names")
    if not isinstance(saved.get("decisions"), list):
        raise ValueError("invalid merge decisions")
    libraries_by_key = {item["source_key"]: item["source_library"] for item in all_items}
    seen = set()
    for decision in saved.get("decisions", []):
        if not isinstance(decision, dict):
            raise ValueError("invalid merge decision")
        pair = decision.get("pair")
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(key, str) and key in libraries_by_key for key in pair)
                or libraries_by_key[pair[0]] == libraries_by_key[pair[1]]):
            raise ValueError("invalid merge decision pair")
        candidate_id = decision.get("candidate_id")
        if not isinstance(candidate_id, str) or candidate_id in seen:
            raise ValueError("invalid or duplicate merge candidate")
        expected_id = _candidate_id(pair)
        if candidate_id != expected_id:
            raise ValueError("merge candidate does not match pair")
        seen.add(candidate_id)
        if not isinstance(decision.get("relation"), str) or decision["relation"] not in RELATIONS:
            raise ValueError("invalid merge decision relation")
        try:
            if not math.isfinite(float(decision.get("confidence", 0))):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid merge decision confidence") from exc
        for key in ("reason", "decision_source"):
            if key in decision and not isinstance(decision[key], str):
                raise ValueError(f"invalid merge decision {key}")
        if "create_link" in decision and not isinstance(decision["create_link"], bool):
            raise ValueError("invalid merge decision create_link")


def _candidate_id(pair):
    return hashlib.sha256("|".join(sorted(pair)).encode()).hexdigest()


def _metadata(item):
    return {key: item.get(key) for key in ("keywords", "context", "tags", "category")}


def _llm_json(controller, prompt, properties, required, *, background):
    schema = {"type": "object", "properties": properties, "required": required,
              "additionalProperties": False}
    raw = controller.llm.get_completion(with_library_background(prompt, background), {
        "type": "json_schema", "json_schema": {"name": "merge", "strict": True, "schema": schema}
    }, temperature=0)
    value = json.loads(raw)
    if not isinstance(value, dict) or any(key not in value for key in required):
        raise ValueError("invalid merge response")
    return value


def _classify(controller, left, right, related, link_condition_prompt="", *, background):
    prompt = f"""Classify the relationship between two memories. Return only JSON.
Allowed relation values: duplicate, related, conflict, none.
Do not call memories duplicate when their facts differ by time, condition, project, or scope."""
    properties = {"relation": {"type": "string", "enum": sorted(RELATIONS)},
                  "confidence": {"type": "number"}, "reason": {"type": "string"}}
    if link_condition_prompt:
        prompt += f"""
Classify the relationship independently of the custom link condition below.
Set create_link to true only if the relation is related or conflict AND the condition is satisfied.
Otherwise set create_link to false. The condition must not change the relation.
Custom link condition: {json.dumps(link_condition_prompt, ensure_ascii=False)}"""
        properties["create_link"] = {"type": "boolean"}
    prompt += f"""
Memory A: {json.dumps(left, ensure_ascii=False)}
Memory B: {json.dumps(right, ensure_ascii=False)}
Related context: {json.dumps(related, ensure_ascii=False)}"""
    return _llm_json(controller, prompt, properties, list(properties), background=background)


def _rewrite_duplicate(controller, items, related, *, background):
    prompt = f"""Create one canonical memory from these duplicate memories. Preserve only facts supported
by the inputs. Use related memories as context. Return JSON. The category must be supplied unchanged
by the caller and is not part of your response.
Duplicates: {json.dumps(items, ensure_ascii=False)}
Related memories: {json.dumps(related, ensure_ascii=False)}"""
    return _llm_json(controller, prompt, {
        "content": {"type": "string"}, "context": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    }, ["content", "context", "keywords", "tags", "reason"], background=background)


def _rewrite_conflict(controller, left, right, related, *, background):
    prompt = f"""Rewrite both conflicting memories so their differing scope, conditions, or time are clear.
Return two memories, never merge or delete either one, and do not invent facts. Category is immutable and
must not be returned. Related memories are only context.
Memory A: {json.dumps(left, ensure_ascii=False)}
Memory B: {json.dumps(right, ensure_ascii=False)}
Related memories: {json.dumps(related, ensure_ascii=False)}"""
    item_schema = {"type": "object", "properties": {
        "content": {"type": "string"}, "context": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
    }, "required": ["content", "context", "keywords", "tags"], "additionalProperties": False}
    return _llm_json(controller, prompt,
                     {"memory_a": item_schema, "memory_b": item_schema,
                      "summary": {"type": "string"}},
                     ["memory_a", "memory_b", "summary"], background=background)


def _load_controller(kwargs):
    return LLMController(**kwargs)


def _decisions_path(path):
    return str(path) if path else None


def merge_memory_libraries(source_a, source_b, target, *, target_background: str, dry_run=False,
                           decisions_path=None, llm=None, top_k=5,
                           llm_kwargs=None, library_names=("a", "b"),
                           link_condition_prompt: Optional[str] = None):
    """Merge exactly two SQLite memory databases.

    ``target_background`` must be nonempty. It provides context for all merge
    LLM calls and is stored in the output library.
    ``dry_run`` writes a decision file. Passing that file on a later run reuses
    its decisions after validating source fingerprints and the background hash.
    ``link_condition_prompt`` adds a model-evaluated condition for new cross-library
    links on freshly classified pairs; reused decisions are not re-evaluated.
    ``llm_kwargs`` are passed to the LLM controller (e.g. ``config_path``)
    unless an existing controller is supplied as ``llm``.
    """
    target_background = normalize_background(target_background)
    if not target_background:
        raise ValueError("target_background must not be empty")
    background_sha256 = hashlib.sha256(target_background.encode("utf-8")).hexdigest()
    if link_condition_prompt is not None and not isinstance(link_condition_prompt, str):
        raise TypeError("link_condition_prompt must be a string or None")
    link_condition_prompt = (link_condition_prompt or "").strip()
    source_a, source_b, target = map(lambda p: os.path.abspath(os.fspath(p)),
                                     (source_a, source_b, target))
    if source_a == source_b:
        raise ValueError("source databases must be different")
    if os.path.exists(target):
        raise FileExistsError(target)
    paths = [source_a, source_b]
    decision_file = _decisions_path(decisions_path or (target + ".decisions.json"))
    for db_path in [*paths, target]:
        if (os.path.realpath(decision_file) == os.path.realpath(db_path)
                or (os.path.exists(decision_file) and os.path.exists(db_path)
                    and os.path.samefile(decision_file, db_path))):
            raise ValueError("decision file must be separate from source and target databases")
    names = list(library_names)
    if (len(names) != 2 or not all(isinstance(name, str) and name and ":" not in name for name in names)
            or names[0] == names[1]):
        raise ValueError("library_names must contain two distinct nonempty strings without colons")
    fingerprint = [_fingerprint(path) for path in paths]
    all_items = []
    for name, path in zip(names, paths):
        for item in _rows(path):
            item = dict(item)
            item["source_library"] = name
            item["source_memory_id"] = item["id"]
            item["source_key"] = f"{name}:{item['id']}"
            all_items.append(item)

    saved = None
    if decision_file and os.path.exists(decision_file) and not dry_run:
        with open(decision_file, encoding="utf-8") as stream:
            saved = json.load(stream)
        if not isinstance(saved, dict):
            raise ValueError("invalid merge decision file")
        if saved.get("fingerprints") != fingerprint or saved.get("version") != 1:
            raise ValueError("decision file does not match source databases")
        _validate_saved_decisions(saved, all_items, names, background_sha256)

    # A reviewed decision file skips classification, but final merge still needs
    # the LLM for canonical duplicate generation and conflict rewriting.
    indexes = {name: BM25Retriever() for name in names}
    for item in all_items:
        indexes[item["source_library"]].add_document(
            item["content"], _metadata(item), item["source_key"])
    candidates = []
    seen_pairs = set()
    by_key = {x["source_key"]: x for x in all_items}
    for item in all_items:
        other = names[1] if item["source_library"] == names[0] else names[0]
        query = " ".join([item["content"], *(item.get("keywords") or []),
                           *(item.get("tags") or [])])
        hits = indexes[other].search(query, top_k)
        for hit in hits:
            pair = tuple(sorted((item["source_key"], hit["id"])))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                candidates.append({"candidate_id": _candidate_id(pair),
                                   "pair": list(pair), "score": hit["score"]})

    decisions = []
    saved_by_id = {x["candidate_id"]: x for x in (saved or {}).get("decisions", [])}
    candidate_pairs = {c["candidate_id"]: c["pair"] for c in candidates}
    if len(candidate_pairs) != len(candidates):
        raise ValueError("ambiguous merge candidate IDs")
    if saved_by_id.keys() - candidate_pairs.keys():
        raise ValueError("decision file contains candidates not found in this merge")
    if any(old["pair"] != candidate_pairs[key] for key, old in saved_by_id.items()):
        raise ValueError("merge decision pair does not match candidate")
    controller = llm or _load_controller(llm_kwargs or {})
    for candidate in candidates:
        old = saved_by_id.get(candidate["candidate_id"])
        if old:
            decision = dict(old)
        elif controller:
            try:
                decision = _classify(controller, by_key[candidate["pair"][0]],
                                      by_key[candidate["pair"][1]], [], link_condition_prompt,
                                      background=target_background)
                decision["decision_source"] = "llm"
            except Exception as exc:
                decision = {"relation": "none", "confidence": 0,
                            "reason": str(exc), "status": "pending",
                            "decision_source": "fallback"}
        else:
            decision = {"relation": "none", "confidence": 0,
                        "reason": "classification unavailable", "status": "pending",
                        "decision_source": "fallback"}
        if decision.get("relation") not in RELATIONS:
            decision["relation"] = "none"
            decision["status"] = "pending"
        decisions.append({**decision, **candidate})

    document = {"version": 1, "fingerprints": fingerprint, "libraries": names,
                "background_sha256": background_sha256, "decisions": decisions,
                "generated_at": _now()}
    if decision_file:
        with open(decision_file, "w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
    if dry_run:
        return {"dry_run": True, "decision_file": decision_file, "candidates": len(candidates),
                "decisions": decisions}

    # Start with one output record per source item, then collapse duplicate components.
    parent = {item["source_key"]: item["source_key"] for item in all_items}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    for decision in decisions:
        if decision["relation"] == "duplicate":
            union(*decision["pair"])
    groups = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    final_id = {key: str(uuid.uuid4()) for group in groups.values()
                for key in group[:1] for _ in [0]}
    for group in groups.values():
        output_id = final_id[group[0]]
        for key in group:
            final_id[key] = output_id
    canonical = {root: max(group, key=lambda key: len(by_key[key].get("content", "")))
                 for root, group in groups.items()}
    output = []
    for root, group in groups.items():
        base = dict(by_key[canonical[root]])
        base["id"] = final_id[canonical[root]]
        base["links"] = []
        base["source_library"] = base.pop("source_library")
        base["source_memory_id"] = base.pop("source_memory_id")
        base["merge_batch_id"] = str(uuid.uuid4())
        base["source_keys"] = group
        # The actual LLM rewrite is done after the duplicate components exist.
        duplicate_decision = next((d for d in decisions
                                   if d["relation"] == "duplicate" and
                                   set(d["pair"]).issubset(set(group))), None)
        if len(group) > 1 and controller and duplicate_decision:
            try:
                rewritten = _rewrite_duplicate(controller, [by_key[key] for key in group], [],
                                               background=target_background)
                base.update({key: rewritten[key] for key in ("content", "context", "keywords", "tags")})
                base["_rewrite"] = {"status": "complete", "reason": rewritten["reason"]}
            except Exception as exc:
                base["_rewrite"] = {"status": "pending", "reason": str(exc)}
        elif len(group) > 1:
            base["_rewrite"] = {"status": "pending", "reason": "LLM unavailable"}
        output.append(base)
    # Conflict rewrites are applied to independent output records. Categories remain untouched.
    if controller:
        for decision in decisions:
            if decision["relation"] != "conflict":
                continue
            left, right = (by_key[key] for key in decision["pair"])
            if final_id[left["source_key"]] == final_id[right["source_key"]]:
                continue
            try:
                rewritten = _rewrite_conflict(controller, left, right, [],
                                              background=target_background)
                # Validate both patches before applying either one.
                patches = [{field: rewritten[name][field]
                            for field in ("content", "context", "keywords", "tags")}
                           for name in ("memory_a", "memory_b")]
                for patch, key in zip(patches, decision["pair"]):
                    target_item = next(x for x in output if x["id"] == final_id[key])
                    target_item.update(patch)
                    target_item["_rewrite"] = {"status": "complete", "reason": rewritten["summary"]}
            except Exception as exc:
                for key in decision["pair"]:
                    next(x for x in output if x["id"] == final_id[key])["_rewrite"] = {
                        "status": "pending", "reason": str(exc)}
    return _write_output(target, output, all_items, decisions, final_id, document,
                         target_background=target_background)


def _write_output(target, output, all_items, decisions, final_id, document, *, target_background):
    # Schema is intentionally self-contained so merging does not instantiate an LLM-backed system.
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    temp = target + ".tmp-" + uuid.uuid4().hex
    skipped_orphan_links = 0
    skipped_self_links = 0
    imported_legacy_links = 0
    with _output_database(temp, target) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript("""
        CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, keywords TEXT NOT NULL,
          links TEXT NOT NULL, retrieval_count INTEGER, timestamp TEXT, last_accessed TEXT,
          context TEXT, evolution_history TEXT NOT NULL, category TEXT, tags TEXT NOT NULL,
          source_library TEXT, source_memory_id TEXT, merge_batch_id TEXT);
        CREATE TABLE memory_links (source_id TEXT NOT NULL, target_id TEXT NOT NULL,
          relation TEXT NOT NULL CHECK (relation IN ('related', 'conflict')),
           confidence REAL NOT NULL, reason TEXT, created_by TEXT NOT NULL, created_at TEXT NOT NULL, model TEXT,
          PRIMARY KEY(source_id,target_id,relation), CHECK (source_id != target_id),
          FOREIGN KEY(source_id) REFERENCES memories(id) ON DELETE CASCADE,
          FOREIGN KEY(target_id) REFERENCES memories(id) ON DELETE CASCADE);
        CREATE TABLE memory_revisions (id TEXT PRIMARY KEY, memory_id TEXT NOT NULL, revision_type TEXT NOT NULL,
          previous_content TEXT NOT NULL, new_content TEXT NOT NULL, previous_context TEXT, new_context TEXT,
          reason TEXT, model TEXT, created_at TEXT NOT NULL);
        CREATE TABLE duplicate_records (id TEXT PRIMARY KEY, kept_memory_id TEXT NOT NULL,
          source_library TEXT NOT NULL, source_memory_id TEXT NOT NULL, confidence REAL NOT NULL,
          reason TEXT, created_at TEXT NOT NULL);
        CREATE TABLE merge_decisions (id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, left_key TEXT NOT NULL,
          right_key TEXT NOT NULL, relation TEXT NOT NULL, confidence REAL NOT NULL, reason TEXT,
          decision_json TEXT NOT NULL, created_at TEXT NOT NULL);
        """)
        ensure_library_settings(db)
        write_background(db, target_background)
        by_key = {x["source_key"]: x for x in all_items}
        for item in output:
            # Keep the column list explicit: merged databases have the three
            # provenance columns in addition to the original memory schema.
            # Relying on an unnamed VALUES list made it easy for the number of
            # placeholders to drift from the table definition.
            db.execute("""
                INSERT INTO memories
                (id, content, keywords, links, retrieval_count, timestamp,
                 last_accessed, context, evolution_history, category, tags,
                 source_library, source_memory_id, merge_batch_id)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
                       (item["id"], item["content"], json.dumps(item.get("keywords") or []), "[]",
                         item.get("retrieval_count", 0), item.get("timestamp"), item.get("last_accessed"),
                         item.get("context"), json.dumps(item.get("evolution_history") or []),
                        item.get("category", ""), json.dumps(item.get("tags") or []),
                        item.get("source_library"), item.get("source_memory_id"), item.get("merge_batch_id")))
        # Rebuild source-library links after duplicate redirects have been resolved.
        source_by_key = {item["source_key"]: item for item in all_items}
        for source in all_items:
            source_id = final_id[source["source_key"]]
            for link in source.get("links") or []:
                target_key = f"{source['source_library']}:{link.get('target_id')}"
                if not isinstance(link.get("target_id"), str) or target_key not in source_by_key:
                    skipped_orphan_links += 1
                    logger.warning("Skipping orphan source link %s -> %s", source["source_key"], target_key)
                    continue
                target_id = final_id[target_key]
                if source_id == target_id:
                    skipped_self_links += 1
                    continue
                relation = link.get("relation", "related")
                if relation not in ("related", "conflict"):
                    relation = "related"
                inserted = db.execute("INSERT OR IGNORE INTO memory_links VALUES (?,?,?,?,?,?,?,?)",
                           (source_id, target_id, relation, float(link.get("confidence", 1.0)),
                            link.get("reason"), link.get("created_by") or "original",
                            link.get("created_at") or _now(), link.get("model"))).rowcount
                if source.get("links_from_legacy"):
                    imported_legacy_links += inserted
        for decision in decisions:
            db.execute("INSERT INTO merge_decisions VALUES (?,?,?,?,?,?,?,?,?)",
                       (str(uuid.uuid4()), decision["candidate_id"], decision["pair"][0], decision["pair"][1],
                        decision["relation"], float(decision.get("confidence", 0)), decision.get("reason"),
                        json.dumps(decision, ensure_ascii=False), _now()))
            if (decision["relation"] in ("related", "conflict")
                    and decision.get("create_link", True) is True):
                a, b = (final_id[x] for x in decision["pair"])
                if a == b:
                    skipped_self_links += 1
                    continue
                for source, target_id in ((a, b), (b, a)):
                    db.execute("INSERT OR REPLACE INTO memory_links VALUES (?,?,?,?,?,?,?,?)",
                               (source, target_id, decision["relation"], float(decision.get("confidence", 0)),
                                decision.get("reason"), decision.get("decision_source", "merge"), _now(), None))
            elif decision["relation"] == "duplicate":
                a, b = decision["pair"]
                kept = final_id[a]
                removed = by_key[b]
                db.execute("INSERT INTO duplicate_records VALUES (?,?,?,?,?,?,?)",
                           (str(uuid.uuid4()), kept, removed["source_library"], removed["source_memory_id"],
                            float(decision.get("confidence", 0)), decision.get("reason"), _now()))
        # Keep the legacy JSON cache synchronized with the authoritative relation table.
        for item in output:
            links = []
            for row in db.execute(
                    "SELECT target_id, relation, confidence, reason, created_by, created_at, model "
                    "FROM memory_links WHERE source_id = ? ORDER BY rowid", (item["id"],)):
                links.append({"target_id": row[0], "relation": row[1], "confidence": row[2],
                              "reason": row[3], "created_by": row[4], "created_at": row[5],
                              "model": row[6]})
            db.execute("UPDATE memories SET links = ? WHERE id = ?",
                       (json.dumps(links, ensure_ascii=False), item["id"]))
        for item in output:
            rewrite = item.get("_rewrite")
            if rewrite and rewrite.get("status") == "complete":
                original = next((x for x in all_items if x["source_key"] in item["source_keys"]), item)
                db.execute("INSERT INTO memory_revisions VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (str(uuid.uuid4()), item["id"], "merge_rewrite",
                             original.get("content", ""), item["content"], original.get("context"),
                             item.get("context"), rewrite.get("reason"), None, _now()))
        db.execute(f"PRAGMA user_version = {LINK_SCHEMA_VERSION}")
    return {"target": target, "notes": len(output), "decisions": len(decisions),
            "duplicate": sum(d["relation"] == "duplicate" for d in decisions),
            "related": sum(d["relation"] == "related" for d in decisions),
            "conflict": sum(d["relation"] == "conflict" for d in decisions),
            "decision_file": document, "imported_legacy_links": imported_legacy_links,
            "skipped_orphan_links": skipped_orphan_links, "skipped_self_links": skipped_self_links}


@contextmanager
def _output_database(temp, target):
    try:
        with closing(sqlite3.connect(temp)) as db, db:
            yield db
        # Publish atomically after the temporary database is fully committed.
        os.replace(temp, target)
    finally:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
