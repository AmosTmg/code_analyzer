
"""Common interface and shared helpers for retrieval strategies."""

from abc import ABC, abstractmethod
from typing import Iterable, List, Tuple

from src.models import CodeChunk, SearchResult


class NotIndexedError(RuntimeError):
    """Raised when searching before indexing."""
    pass


class RetrieverError(RuntimeError):
    """Base class for retrieval failures."""
    pass


class ModelLoadError(RetrieverError):
    """Raised when an embedding model cannot be loaded."""
    pass


def validate_top_k(top_k: object) -> int:
    """Validate and return a positive integer top_k."""

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise ValueError(
            f"top_k must be a positive integer, got {top_k}"
        )

    return top_k


def build_ranked_results(
    chunks: List[CodeChunk],
    scored: Iterable[Tuple[float, int]],
    top_k: int,
) -> List[SearchResult]:
    """Build deterministic ranked SearchResult objects.

    Ranking order:
    1. Higher score first
    2. chunk_id ascending
    3. Original chunk index ascending
    """

    top_k = validate_top_k(top_k)

    ordered = sorted(
        scored,
        key=lambda item: (
            -item[0],
            chunks[item[1]].chunk_id,
            item[1],
        ),
    )

    return [
        SearchResult(
            chunk=chunks[index],
            score=score,
        )
        for score, index in ordered[:top_k]
    ]


class BaseRetriever(ABC):
    """Base interface for code retrieval engines."""

    def __init__(self) -> None:
        self._chunks: List[CodeChunk] = []
        self._is_indexed = False

    @property
    def is_indexed(self) -> bool:
        """Return whether the retriever has been indexed."""
        return self._is_indexed

    @property
    def total_chunks(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    @property
    def chunks(self) -> List[CodeChunk]:
        """Return a copy of the indexed chunk list."""
        return list(self._chunks)

    @abstractmethod
    def index(self, chunks: List[CodeChunk]) -> None:
        """Build an index from code chunks."""
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Return relevant code chunks."""
        raise NotImplementedError
