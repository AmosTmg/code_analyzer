
"""Hybrid retrieval: BM25 + Dense fused with Reciprocal Rank Fusion."""

import math
from typing import Dict, List, Optional, Sequence, Tuple

from src.models import CodeChunk, SearchResult
from src.vectorization.base import (
    BaseRetriever,
    NotIndexedError,
    validate_top_k,
)
from src.vectorization.bm25 import BM25Retriever
from src.vectorization.config import RRF_K
from src.vectorization.dense import DenseRetriever


def _validate_rrf_k(value: object) -> float:
    """Validate the Reciprocal Rank Fusion constant."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"rrf_k must be a positive finite number, got {value!r}"
        )

    return float(value)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: float = RRF_K,
) -> List[Tuple[str, float]]:
    """Fuse ranked lists using Reciprocal Rank Fusion.

    RRF(d) = sum(1 / (k + rank(d)))

    Ranks are 1-based.
    Duplicate IDs within one ranking are counted only once.
    Missing IDs contribute nothing.
    Ties are resolved deterministically.
    """

    k = _validate_rrf_k(k)

    scores: Dict[str, float] = {}
    best_rank: Dict[str, int] = {}

    for ranking in rankings:
        seen = set()
        rank = 0

        for chunk_id in ranking:
            if chunk_id in seen:
                continue

            seen.add(chunk_id)
            rank += 1

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (k + rank)
            )

            best_rank[chunk_id] = min(
                best_rank.get(chunk_id, rank),
                rank,
            )

    return sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            best_rank[item[0]],
            item[0],
        ),
    )


class HybridRetriever(BaseRetriever):
    """Combine BM25 and Dense rankings using RRF."""

    def __init__(
        self,
        chunks: Optional[List[CodeChunk]] = None,
        *,
        rrf_k: float = RRF_K,
        bm25: Optional[BM25Retriever] = None,
        dense: Optional[DenseRetriever] = None,
    ) -> None:
        """
        Args:
            chunks: Optional chunks to index immediately.
            rrf_k: Reciprocal Rank Fusion constant.
            bm25: Optional BM25 retriever.
            dense: Optional Dense retriever.
        """

        super().__init__()

        self._rrf_k = _validate_rrf_k(rrf_k)
        self._bm25 = bm25 if bm25 is not None else BM25Retriever()
        self._dense = dense if dense is not None else DenseRetriever()

        if chunks is not None:
            self.index(chunks)

    @property
    def rrf_k(self) -> float:
        """Return the RRF constant."""
        return self._rrf_k

    @property
    def bm25_retriever(self) -> BM25Retriever:
        """Return the BM25 component retriever."""
        return self._bm25

    @property
    def dense_retriever(self) -> DenseRetriever:
        """Return the Dense component retriever."""
        return self._dense

    @classmethod
    def from_indexed(
        cls,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        rrf_k: float = RRF_K,
    ) -> "HybridRetriever":
        """Create a HybridRetriever from already-indexed retrievers."""

        if not (bm25.is_indexed and dense.is_indexed):
            raise NotIndexedError(
                "Both BM25 and Dense retrievers must be indexed first."
            )

        if bm25.chunks != dense.chunks:
            raise ValueError(
                "BM25 and Dense retrievers index different chunks."
            )

        hybrid = cls(
            rrf_k=rrf_k,
            bm25=bm25,
            dense=dense,
        )

        hybrid._chunks = bm25.chunks
        hybrid._is_indexed = True

        return hybrid

    def warmup(self) -> None:
        """Load the Dense embedding model before searching."""
        self._dense.warmup()

    def index(self, chunks: List[CodeChunk]) -> None:
        """Index the same chunks in both retrieval engines."""

        chunks = list(chunks)

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "HybridRetriever requires unique chunk_id values."
            )

        # If either index operation fails, Hybrid must not be searchable.
        self._is_indexed = False

        self._bm25.index(chunks)
        self._dense.index(chunks)

        self._chunks = chunks
        self._is_indexed = True

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Return chunks ranked by their fused RRF score."""

        if not self._is_indexed:
            raise NotIndexedError(
                "HybridRetriever has not been indexed. "
                "Call index() before searching."
            )

        top_k = validate_top_k(top_k)

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            return []

        if not self._chunks:
            return []

        # Retrieve rankings from both engines.
        depth = len(self._chunks)

        bm25_results = self._bm25.search(query, depth)
        dense_results = self._dense.search(query, depth)

        fused = reciprocal_rank_fusion(
            [
                [result.chunk.chunk_id for result in bm25_results],
                [result.chunk.chunk_id for result in dense_results],
            ],
            self._rrf_k,
        )

        chunks_by_id = {
            chunk.chunk_id: chunk
            for chunk in self._chunks
        }

        return [
            SearchResult(
                chunk=chunks_by_id[chunk_id],
                score=float(score),
            )
            for chunk_id, score in fused[:top_k]
            if chunk_id in chunks_by_id
        ]
