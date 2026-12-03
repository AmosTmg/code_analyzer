"""Backward-compatible exports for the retrieval engine."""

from src.models import SearchResult
from src.vectorization.base import (
    BaseRetriever,
    ModelLoadError,
    NotIndexedError,
    RetrieverError,
)

__all__ = [
    "BaseRetriever",
    "SearchResult",
    "NotIndexedError",
    "RetrieverError",
    "ModelLoadError",
]