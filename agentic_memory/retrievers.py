import re
import unicodedata
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Plus


_METADATA_FIELDS = ("context", "keywords", "tags", "category")
_DEFAULT_LABELS = {"context": "general", "category": "uncategorized"}
_HAN = "\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af"
_TOKEN_RUNS = re.compile(rf"(?P<han>[{_HAN}]+)|(?:(?![{_HAN}])[^\W_])+")


def _tokenize(text: str, *, query: bool = False) -> List[str]:
    """Normalize words and use character bigrams for multi-character Han queries."""
    tokens = []
    for match in _TOKEN_RUNS.finditer(unicodedata.normalize("NFKC", text).casefold()):
        run = match.group()
        if match.group("han"):
            if not query or len(run) == 1:
                tokens.extend(run)
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
        else:
            tokens.append(run)
    return tokens


def _metadata_tokens(metadata: Dict[str, Any], *, query: bool = False):
    for field in _METADATA_FIELDS:
        value = metadata.get(field)
        if isinstance(value, str):
            values = [] if value.strip().casefold() == _DEFAULT_LABELS.get(field) else [value]
        else:
            values = value if isinstance(value, list) else []
        for text in values:
            if isinstance(text, str):
                for token in _tokenize(text, query=query):
                    yield field, token


class _BM25Index:
    """Lazily rebuilt token index keyed by memory ID."""

    def __init__(self):
        self._documents: Dict[str, List[str]] = {}
        self._ids: List[str] = []
        self._index: Optional[BM25Plus] = None

    def __bool__(self) -> bool:
        return bool(self._documents)

    def set_document(self, doc_id: str, tokens: List[str]):
        if tokens:
            self._documents[doc_id] = tokens
        else:
            self._documents.pop(doc_id, None)
        self._index = None

    def delete_document(self, doc_id: str):
        if doc_id in self._documents:
            del self._documents[doc_id]
            self._index = None

    def search(self, tokens: List[str], k: int) -> List[Dict[str, Any]]:
        if k <= 0 or not self._documents or not tokens:
            return []
        terms = list(dict.fromkeys(tokens))

        if self._index is None:
            self._ids = list(self._documents)
            # Positive IDF even when every note shares a term. With delta=0,
            # non-matching documents get zero instead of a constant baseline.
            self._index = BM25Plus(list(self._documents.values()), delta=0)

        scores = self._index.get_scores(terms)
        matches = [(doc_id, float(score)) for doc_id, score in zip(self._ids, scores) if score > 0]
        matches.sort(key=lambda match: match[1], reverse=True)
        return [{"id": doc_id, "score": score} for doc_id, score in matches[:k]]


class BM25Retriever:
    """BM25 over free text or matching metadata fields, without embeddings."""

    def __init__(self):
        self._text_index = _BM25Index()
        self._metadata_index = _BM25Index()

    def add_document(self, document: str, metadata: Dict[str, Any], doc_id: str):
        terms = list(_metadata_tokens(metadata))
        self._text_index.set_document(doc_id, _tokenize(document) + [token for _, token in terms])
        # Prefix terms so, e.g., a query category only matches a note's category.
        self._metadata_index.set_document(doc_id, [f"{field}:{token}" for field, token in terms])

    def delete_document(self, doc_id: str):
        self._text_index.delete_document(doc_id)
        self._metadata_index.delete_document(doc_id)

    def can_search(self, query: str, k: int) -> bool:
        return k > 0 and bool(self._text_index) and bool(_tokenize(query, query=True))

    def search(
        self, query: str, k: int = 5, *, metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Rank matching metadata; fall back to free text when no usable metadata was extracted."""
        terms = [f"{field}:{token}" for field, token in _metadata_tokens(metadata or {}, query=True)]
        if terms:
            return self._metadata_index.search(terms, k)
        return self._text_index.search(_tokenize(query, query=True), k)
