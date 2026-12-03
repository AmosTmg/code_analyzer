
"""Dense embedding retrieval strategy for code search."""

import hashlib
from typing import Any, Dict, List, Optional

import numpy as np

from src.models import CodeChunk, SearchResult
from src.vectorization.base import (
    BaseRetriever,
    ModelLoadError,
    NotIndexedError,
    RetrieverError,
    build_ranked_results,
    validate_top_k,
)
from src.vectorization.config import DENSE_MODEL_NAME


def _digest(text: str) -> str:
    """Return a stable hash for embedding-cache lookup."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalize vectors safely, leaving zero vectors unchanged."""

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0

    return matrix / norms


class DenseRetriever(BaseRetriever):
    """Semantic code retrieval using Sentence Transformers."""

    def __init__(
        self,
        chunks: Optional[List[CodeChunk]] = None,
        model_name: str = DENSE_MODEL_NAME,
        encoder: Optional[Any] = None,
    ) -> None:
        """
        Args:
            chunks: Optional chunks to index immediately.
            model_name: Sentence Transformers model name.
            encoder: Optional compatible encoder, mainly for testing.
        """
        super().__init__()

        self._model_name = model_name
        self._model = encoder
        self._embeddings: Optional[np.ndarray] = None
        self._cache: Dict[str, np.ndarray] = {}

        if chunks is not None:
            self.index(chunks)

    def warmup(self) -> None:
        """Load the embedding model before retrieval is needed."""
        self._get_model()

    def _get_model(self) -> Any:
        """Load the embedding model lazily."""

        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Install sentence-transformers to use DenseRetriever: "
                    "pip install sentence-transformers"
                ) from exc

            try:
                self._model = SentenceTransformer(self._model_name)
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load embedding model "
                    f"'{self._model_name}': {exc}"
                ) from exc

        return self._model

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts and return normalized float32 vectors."""

        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._get_model()

        try:
            vectors = np.asarray(
                model.encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
        except Exception as exc:
            raise RetrieverError(
                f"Failed to encode {len(texts)} text(s): {exc}"
            ) from exc

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or vectors.shape[1] == 0
        ):
            raise RetrieverError(
                "Embedding model returned an unexpected shape "
                f"{vectors.shape} for {len(texts)} texts."
            )

        if not np.isfinite(vectors).all():
            raise RetrieverError(
                "Embedding model returned NaN or infinite values."
            )

        return _normalize_rows(vectors)

    def index(self, chunks: List[CodeChunk]) -> None:
        """Index chunks while reusing embeddings for unchanged content.

        The active index is replaced only after all required embeddings
        have been successfully computed.
        """

        chunks = list(chunks)
        keys = [_digest(chunk.content) for chunk in chunks]

        # Work on a copy so a failed indexing operation does not
        # partially modify the existing embedding cache.
        updated_cache = dict(self._cache)

        missing: Dict[str, str] = {}

        for key, chunk in zip(keys, chunks):
            if key not in updated_cache and key not in missing:
                missing[key] = chunk.content

        if missing:
            missing_keys = list(missing.keys())
            missing_texts = list(missing.values())

            vectors = self._encode(missing_texts)

            for key, vector in zip(missing_keys, vectors):
                updated_cache[key] = vector

        if keys:
            matrix = np.vstack(
                [updated_cache[key] for key in keys]
            ).astype(np.float32, copy=False)
        else:
            matrix = None

        # Commit the new index only after successful encoding.
        self._chunks = chunks
        self._embeddings = matrix
        self._cache = {
            key: updated_cache[key]
            for key in set(keys)
        }
        self._is_indexed = True

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Rank chunks by cosine similarity and return the top results."""

        if not self._is_indexed:
            raise NotIndexedError(
                "DenseRetriever has not been indexed. "
                "Call index() before searching."
            )

        top_k = validate_top_k(top_k)

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            return []

        if self._embeddings is None or not self._chunks:
            return []

        query_vector = self._encode([query])[0]

        if query_vector.shape[0] != self._embeddings.shape[1]:
            raise RetrieverError(
                "Query embedding dimension does not match "
                "the indexed embedding dimension."
            )

        # Normalized vectors: dot product equals cosine similarity.
        scores = self._embeddings @ query_vector

        scored = [
            (float(score), index)
            for index, score in enumerate(scores)
        ]

        return build_ranked_results(
            self._chunks,
            scored,
            top_k,
        )
