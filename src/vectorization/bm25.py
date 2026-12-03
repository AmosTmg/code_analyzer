
"""BM25 retrieval strategy for context-aware code search."""

import re
from typing import List, Optional, Set

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

from src.models import CodeChunk, SearchResult
from src.vectorization.base import (
    BaseRetriever,
    NotIndexedError,
    validate_top_k,
)


_WORD = re.compile(r"[A-Za-z0-9_]+")


def _split_identifier(word: str) -> List[str]:
    """Split snake_case, camelCase, PascalCase, and acronym boundaries."""

    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", word)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)

    return [
        part
        for part in re.split(r"[_\s]+", spaced)
        if part
    ]


def _normalize_token(token: str) -> str:
    """Normalize common code-search word variants."""

    token = token.lower()

    # Simple normalization for common programming vocabulary.
    # Keep this conservative to avoid changing arbitrary identifiers.
    aliases = {
        "connection": "connect",
        "connections": "connect",
        "connecting": "connect",
    }

    return aliases.get(token, token)


def tokenize_code(text: str) -> List[str]:
    """Tokenize code into complete identifiers and identifier components."""

    tokens: List[str] = []

    for word in _WORD.findall(text):
        parts = [
            _normalize_token(part)
            for part in _split_identifier(word)
        ]

        if not parts:
            continue

        full_identifier = word.lower()

        # Preserve complete compound identifiers.
        if len(parts) > 1:
            tokens.append(full_identifier)

        tokens.extend(parts)

    return tokens


class BM25Retriever(BaseRetriever):
    """BM25 Okapi keyword retrieval engine."""

    def __init__(
        self,
        chunks: Optional[List[CodeChunk]] = None,
    ) -> None:
        super().__init__()

        self._bm25 = None
        self._token_sets: List[Set[str]] = []

        if chunks is not None:
            self.index(chunks)

    def index(self, chunks: List[CodeChunk]) -> None:
        """Build or rebuild the BM25 index."""

        chunks = list(chunks)

        tokenized = [
            tokenize_code(chunk.content)
            for chunk in chunks
        ]

        bm25 = None

        if any(tokenized):
            if BM25Okapi is None:
                raise ImportError(
                    "Install rank-bm25 to use BM25Retriever: "
                    "pip install rank-bm25"
                )

            bm25 = BM25Okapi(tokenized)

        self._chunks = chunks
        self._token_sets = [
            set(tokens)
            for tokens in tokenized
        ]
        self._bm25 = bm25
        self._is_indexed = True

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Return matching chunks ranked by BM25 relevance."""

        if not self._is_indexed:
            raise NotIndexedError(
                "BM25Retriever has not been indexed. "
                "Call index() before searching."
            )

        top_k = validate_top_k(top_k)

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            return []

        if self._bm25 is None:
            return []

        query_tokens = tokenize_code(query)

        if not query_tokens:
            return []

        query_token_set = set(query_tokens)

        # BM25 scores are aligned with the original chunk indexes.
        scores = self._bm25.get_scores(query_tokens)

        scored = []

        for index, token_set in enumerate(self._token_sets):
            matched_tokens = query_token_set.intersection(token_set)

            # Do not return chunks with no lexical overlap.
            if not matched_tokens:
                continue

            score = float(scores[index])

            # In very small corpora, BM25 IDF may be zero or negative.
            # Use a positive lexical-overlap fallback in that case.
            if score <= 0.0:
                score = (
                    len(matched_tokens)
                    / len(query_token_set)
                )

            scored.append((index, score))

        # Sort by descending relevance score.
        # Equal scores are resolved by chunk_id, not upload order.
        scored.sort(
            key=lambda item: (
                -item[1],
                self._chunks[item[0]].chunk_id,
            )
        )

        results: List[SearchResult] = []

        for index, score in scored[:top_k]:
            results.append(
                SearchResult(
                    chunk=self._chunks[index],
                    score=float(score),
                )
            )

        return results
