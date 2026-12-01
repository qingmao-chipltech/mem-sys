"""Offline two-library merge with reviewable decisions.

The merge deliberately writes a new database.  Source databases are only read.
"""
import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .llm_controller import LLMController
from .retrievers import BM25Retriever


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
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        rows = []
        for row in db.execute("SELECT * FROM memories ORDER BY rowid"):
            item = dict(row)
            for key in ("keywords", "links", "evolution_history", "tags"):
                item[key] = json.loads(item.get(key) or "[]")
            return_links = []
            for link in item["links"]:
                return_links.append(link if isinstance(link, dict) else {
                    "target_id": link, "relation": "related", "confidence": 1.0,
                    "created_by": "original", "reason": None,
                })
            item["links"] = return_links
            rows.append(item)
        return rows


def _metadata(item):
    return {key: item.get(key) for key in ("keywords", "context", "tags", "category")}


def _llm_json(controller, prompt, properties, required):
    schema = {"type": "object", "properties": properties, "required": required,
              "additionalProperties": False}
    raw = controller.llm.get_completion(prompt, {
        "type": "json_schema", "json_schema": {"name": "merge", "strict": True, "schema": schema}
    }, temperature=0)
    value = json.loads(raw)
    if not isinstance(value, dict) or any(key not in value for key in required):
        raise ValueError("invalid merge response")
    return value


def _classify(controller, left, right, related, link_condition_prompt=""):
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
    return _llm_json(controller, prompt, properties, list(properties))


def _rewrite_duplicate(controller, items, related):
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
    }, ["content", "context", "keywords", "tags", "reason"])


def _rewrite_conflict(controller, left, right, related):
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
                     ["memory_a", "memory_b", "summary"])


def _load_controller(kwargs):
    return LLMController(**kwargs)


def _decisions_path(path):
    return str(path) if path else None


def merge_memory_libraries(source_a, source_b, target, *, dry_run=False,
                           decisions_path=None, llm=None, top_k=5,
                           llm_kwargs=None, library_names=("a", "b"),
                           link_condition_prompt: Optional[str] = None):
    """Merge exactly two SQLite memory databases.

    ``dry_run`` writes a decision file.  Passing that file on a later run reuses
    its decisions after validating source fingerprints.
    ``link_condition_prompt`` adds a model-evaluated condition for new cross-library
    links on freshly classified pairs; reused decisions are not re-evaluated.
    ``llm_kwargs`` are passed to the LLM controller (e.g. ``config_path``)
    unless an existing controller is supplied as ``llm``.
    """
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
        if saved.get("fingerprints") != fingerprint or saved.get("version") != 1:
            raise ValueError("decision file does not match source databases")

    # A reviewed decision file skips classification, but final merge still needs
    # the LLM for canonical duplicate generation and conflict rewriting.
    controller = llm or _load_controller(llm_kwargs or {})
    indexes = {name: BM25Retriever() for name in names}
    for item in all_items:
        indexes[item["source_library"]].add_document(
            item["content"], _metadata(item), item["source_key"])
    candidates = []
    for item in all_items:
        other = names[1] if item["source_library"] == names[0] else names[0]
        query = " ".join([item["content"], *(item.get("keywords") or []),
                           *(item.get("tags") or [])])
        hits = indexes[other].search(query, top_k)
        for hit in hits:
            right = next(x for x in all_items if x["source_key"] == hit["id"])
            pair = tuple(sorted((item["source_key"], right["source_key"])))
            if pair not in {tuple(x["pair"]) for x in candidates}:
                candidates.append({"candidate_id": hashlib.sha256("|".join(pair).encode()).hexdigest(),
                                   "pair": list(pair), "score": hit["score"]})

    decisions = []
    saved_by_id = {x["candidate_id"]: x for x in (saved or {}).get("decisions", [])}
    by_key = {x["source_key"]: x for x in all_items}
    for candidate in candidates:
        old = saved_by_id.get(candidate["candidate_id"])
        if old:
            decision = dict(old)
        elif controller:
            try:
                decision = _classify(controller, by_key[candidate["pair"][0]],
                                     by_key[candidate["pair"][1]], [], link_condition_prompt)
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
        decisions.append({**candidate, **decision})

    document = {"version": 1, "fingerprints": fingerprint, "libraries": names,
                "decisions": decisions, "generated_at": _now()}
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
                rewritten = _rewrite_duplicate(controller, [by_key[key] for key in group], [])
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
                rewritten = _rewrite_conflict(controller, left, right, [])
                for item, key in ((rewritten["memory_a"], left["source_key"]),
                                  (rewritten["memory_b"], right["source_key"])):
                    target_item = next(x for x in output if x["id"] == final_id[key])
                    category = target_item.get("category", "")
                    target_item.update(item)
                    target_item["category"] = category
                    target_item["_rewrite"] = {"status": "complete", "reason": rewritten["summary"]}
            except Exception as exc:
                for key in decision["pair"]:
                    next(x for x in output if x["id"] == final_id[key])["_rewrite"] = {
                        "status": "pending", "reason": str(exc)}
    return _write_output(target, output, all_items, decisions, final_id, groups, document)


def _write_output(target, output, all_items, decisions, final_id, groups, document):
    # Schema is intentionally self-contained so merging does not instantiate an LLM-backed system.
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    temp = target + ".tmp-" + uuid.uuid4().hex
    with sqlite3.connect(temp) as db:
        db.executescript("""
        CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, keywords TEXT NOT NULL,
          links TEXT NOT NULL, retrieval_count INTEGER, timestamp TEXT, last_accessed TEXT,
          context TEXT, evolution_history TEXT NOT NULL, category TEXT, tags TEXT NOT NULL,
          source_library TEXT, source_memory_id TEXT, merge_batch_id TEXT);
        CREATE TABLE memory_links (source_id TEXT NOT NULL, target_id TEXT NOT NULL, relation TEXT NOT NULL,
          confidence REAL NOT NULL, reason TEXT, created_by TEXT NOT NULL, created_at TEXT NOT NULL, model TEXT,
          PRIMARY KEY(source_id,target_id,relation));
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
        by_key = {x["source_key"]: x for x in all_items}
        root_for = {}
        for group in groups.values():
            for key in group:
                root_for[key] = group[0]
        root_to_id = {group[0]: output_i["id"] for group, output_i in zip(groups.values(), output)}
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
                if target_key not in source_by_key:
                    continue
                target_id = final_id[target_key]
                if source_id == target_id:
                    continue
                relation = link.get("relation", "related")
                if relation not in ("related", "conflict"):
                    relation = "related"
                db.execute("INSERT OR IGNORE INTO memory_links VALUES (?,?,?,?,?,?,?,?)",
                           (source_id, target_id, relation, float(link.get("confidence", 1.0)),
                            link.get("reason"), link.get("created_by", "original"),
                            link.get("created_at", _now()), link.get("model")))
        for decision in decisions:
            db.execute("INSERT INTO merge_decisions VALUES (?,?,?,?,?,?,?,?,?)",
                       (str(uuid.uuid4()), decision["candidate_id"], decision["pair"][0], decision["pair"][1],
                        decision["relation"], float(decision.get("confidence", 0)), decision.get("reason"),
                        json.dumps(decision, ensure_ascii=False), _now()))
            if (decision["relation"] in ("related", "conflict")
                    and decision.get("create_link", True) is True):
                a, b = (final_id[x] for x in decision["pair"])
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
        for item in output:
            rewrite = item.get("_rewrite")
            if rewrite and rewrite.get("status") == "complete":
                original = next((x for x in all_items if x["source_key"] in item["source_keys"]), item)
                db.execute("INSERT INTO memory_revisions VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (str(uuid.uuid4()), item["id"], "merge_rewrite",
                            original.get("content", ""), item["content"], original.get("context"),
                            item.get("context"), rewrite.get("reason"), None, _now()))
        db.commit()
    os.replace(temp, target)
    return {"target": target, "notes": len(output), "decisions": len(decisions),
            "duplicate": sum(d["relation"] == "duplicate" for d in decisions),
            "related": sum(d["relation"] == "related" for d in decisions),
            "conflict": sum(d["relation"] == "conflict" for d in decisions),
            "decision_file": document}
