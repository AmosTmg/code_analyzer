
"""Factory for creating retrieval engines."""

from typing import List, Optional

from src.models import CodeChunk
from src.vectorization.base import BaseRetriever
from src.vectorization.config import (
    DEFAULT_STRATEGY,
    DENSE_MODEL_NAME,
    RetrievalStrategy,
)

from src.vectorization.bm25 import BM25Retriever
from src.vectorization.dense import DenseRetriever
from src.vectorization.hybrid import HybridRetriever


def create_retriever(
    strategy: RetrievalStrategy | str = DEFAULT_STRATEGY,
    chunks: Optional[List[CodeChunk]] = None,
) -> BaseRetriever:
    """Create a retrieval engine based on the selected strategy."""

    try:
        strategy = RetrievalStrategy(strategy)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported retrieval strategy: {strategy}"
        ) from exc

    if strategy == RetrievalStrategy.BM25:
        retriever = BM25Retriever()

    elif strategy == RetrievalStrategy.DENSE:
        retriever = DenseRetriever(
            model_name=DENSE_MODEL_NAME,
        )

    elif strategy == RetrievalStrategy.HYBRID:
        retriever = HybridRetriever()

    else:
        raise ValueError(
            f"Unsupported retrieval strategy: {strategy}"
        )

    if chunks is not None:
        retriever.index(chunks)

    return retriever
