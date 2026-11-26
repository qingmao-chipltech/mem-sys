import re
import unicodedata
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Plus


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


class BM25Retriever:
    """In-memory lexical index keyed by memory ID, with no embedding model."""

    def __init__(self):
        self._documents: Dict[str, List[str]] = {}
        self._ids: List[str] = []
        self._index: Optional[BM25Plus] = None

    def add_document(self, document: str, metadata: Dict[str, Any], doc_id: str):
        """Add or replace a document's searchable fields."""
        fields = [document]
        context = metadata.get("context")
        if context and context != "General":
            fields.append(context)
        fields.extend(metadata.get("keywords") or [])
        fields.extend(metadata.get("tags") or [])
        tokens = [token for field in fields for token in _tokenize(field)]
        if tokens:
            self._documents[doc_id] = tokens
        else:
            self._documents.pop(doc_id, None)
        self._index = None

    def delete_document(self, doc_id: str):
        if doc_id in self._documents:
            del self._documents[doc_id]
            self._index = None

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Return up to k lexical matches, with higher scores ranked first."""
        if k <= 0 or not self._documents:
            return []
        terms = list(dict.fromkeys(_tokenize(query, query=True)))
        if not terms:
            return []

        if self._index is None:
            self._ids = list(self._documents)
            # Positive IDF even when every note shares a term. With delta=0,
            # non-matching documents get zero instead of a constant baseline.
            self._index = BM25Plus(list(self._documents.values()), delta=0)

        scores = self._index.get_scores(terms)
        matches = [(doc_id, float(score)) for doc_id, score in zip(self._ids, scores) if score > 0]
        matches.sort(key=lambda match: match[1], reverse=True)
        return [{"id": doc_id, "score": score} for doc_id, score in matches[:k]]
