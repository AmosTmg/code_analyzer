
"""Automatic retrieval engine with query-based strategy selection."""

from typing import Dict, List, Optional

from src.models import CodeChunk, SearchResult
from src.vectorization.base import BaseRetriever, NotIndexedError
from src.vectorization.config import RetrievalStrategy
from src.vectorization.factory import create_retriever
from src.vectorization.router import QueryRouter


class AutoRetriever(BaseRetriever):
    """Selects a retrieval strategy using QueryRouter."""

    def __init__(
        self,
        chunks: Optional[List[CodeChunk]] = None,
    ) -> None:
        super().__init__()

        self._retrievers: Dict[RetrievalStrategy, BaseRetriever] = {}
        self._active_strategy: Optional[RetrievalStrategy] = None

        if chunks is not None:
            self.index(chunks)

    @property
    def selected_strategy(self) -> Optional[RetrievalStrategy]:
        """Return the strategy selected for the most recent search."""
        return self._active_strategy

    def index(self, chunks: List[CodeChunk]) -> None:
        """Index chunks and clear cached strategy-specific retrievers."""

        self._chunks = list(chunks)
        self._is_indexed = True

        # Cached retrievers contain indexes built from previous chunks.
        # Clear them so the next search uses the updated codebase.
        self._retrievers.clear()
        self._active_strategy = None

    def _get_retriever(
        self,
        strategy: RetrievalStrategy,
    ) -> BaseRetriever:
        """Create and cache a retriever for the selected strategy."""

        if strategy not in self._retrievers:
            retriever = create_retriever(strategy)
            retriever.index(self._chunks)

            self._retrievers[strategy] = retriever

        return self._retrievers[strategy]

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Select a strategy and retrieve matching code chunks."""

        if not self._is_indexed:
            raise NotIndexedError(
                "AutoRetriever has not been indexed. "
                "Call index() before searching."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError(
                f"top_k must be a positive integer, got {top_k}"
            )

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            return []

        if not self._chunks:
            return []

        # Select BM25, Dense, or Hybrid according to router rules.
        strategy = QueryRouter.select(query)
        self._active_strategy = strategy

        retriever = self._get_retriever(strategy)

        return retriever.search(query, top_k)
