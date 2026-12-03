
"""Configuration for the vectorization engine."""

from enum import Enum


class RetrievalStrategy(str, Enum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


DEFAULT_STRATEGY = RetrievalStrategy.BM25
DEFAULT_TOP_K = 5

# Reciprocal Rank Fusion constant
RRF_K = 60

# Dense embedding model
DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
