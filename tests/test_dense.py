
"""Unit tests for the Dense retrieval engine."""

import numpy as np
import pytest
from unittest.mock import patch

from src.models import CodeChunk, SearchResult
from src.vectorization.base import NotIndexedError
from src.vectorization.dense import DenseRetriever


def create_chunk(
    chunk_id: str,
    file_path: str,
    content: str,
) -> CodeChunk:
    """Create a CodeChunk for testing."""
    return CodeChunk(
        chunk_id=chunk_id,
        file_path=file_path,
        start_line=1,
        end_line=5,
        content=content,
        language="python",
    )


def fake_encode(texts):
    """Return deterministic embeddings without loading a model."""
    embeddings = []

    for text in texts:
        text = text.lower()

        if "authentication" in text or "authenticate" in text or "token" in text:
            embeddings.append([1.0, 0.0])

        elif "sum" in text or "math" in text:
            embeddings.append([0.0, 1.0])

        else:
            embeddings.append([0.5, 0.5])

    return np.array(embeddings, dtype=np.float32)


def test_dense_retriever_semantic_ranking():
    """Authentication query should rank the authentication chunk first."""
    chunks = [
        create_chunk(
            "auth.py:1-5",
            "auth.py",
            "def authenticate_user(token): return verify_token(token)",
        ),
        create_chunk(
            "math.py:1-5",
            "math.py",
            "def calculate_sum(a, b): return a + b",
        ),
    ]

    retriever = DenseRetriever()

    # Mock the encoder so this test does not download a model.
    with patch.object(retriever, "_encode", side_effect=fake_encode):
        retriever.index(chunks)

        results = retriever.search(
            "How is user authentication verified?",
            top_k=2,
        )

    assert retriever.is_indexed
    assert retriever.total_chunks == 2
    assert len(results) == 2

    assert isinstance(results[0], SearchResult)
    assert results[0].chunk.file_path == "auth.py"
    assert results[1].chunk.file_path == "math.py"


def test_dense_search_before_indexing_raises_error():
    """Searching before indexing should raise NotIndexedError."""
    retriever = DenseRetriever()

    with pytest.raises(NotIndexedError):
        retriever.search("authentication")


def test_dense_empty_index_returns_empty_results():
    """An empty index should return no results."""
    retriever = DenseRetriever()

    with patch.object(retriever, "_encode", side_effect=fake_encode):
        retriever.index([])

        results = retriever.search("authentication")

    assert retriever.is_indexed
    assert retriever.total_chunks == 0
    assert results == []


def test_dense_empty_query_returns_empty_results():
    """Blank queries should return an empty list."""
    chunks = [
        create_chunk(
            "auth.py:1-5",
            "auth.py",
            "authenticate user token",
        )
    ]

    retriever = DenseRetriever()

    with patch.object(retriever, "_encode", side_effect=fake_encode):
        retriever.index(chunks)

        assert retriever.search("") == []
        assert retriever.search("   ") == []


def test_dense_top_k_limiting():
    """Search should return no more than top_k results."""
    chunks = [
        create_chunk("auth.py:1-5", "auth.py", "authenticate token"),
        create_chunk("math.py:1-5", "math.py", "calculate sum"),
    ]

    retriever = DenseRetriever()

    with patch.object(retriever, "_encode", side_effect=fake_encode):
        retriever.index(chunks)

        results = retriever.search("authentication", top_k=1)

    assert len(results) <= 1


def test_dense_invalid_top_k_raises_value_error():
    """Invalid top_k values should raise ValueError."""
    chunks = [
        create_chunk("auth.py:1-5", "auth.py", "authenticate token")
    ]

    retriever = DenseRetriever()

    with patch.object(retriever, "_encode", side_effect=fake_encode):
        retriever.index(chunks)

        for invalid_k in [0, -1, True, False, "invalid"]:
            with pytest.raises(ValueError):
                retriever.search("authentication", top_k=invalid_k)


def test_dense_reindexing_replaces_old_chunks():
    """Reindexing should replace the previous chunk collection."""
    old_chunks = [
        create_chunk("auth.py:1-5", "auth.py", "authenticate token")
    ]

    new_chunks = [
        create_chunk("math.py:1-5", "math.py", "calculate sum")
    ]

    retriever = DenseRetriever()

    with patch.object(retriever, "_encode", side_effect=fake_encode):
        retriever.index(old_chunks)
        assert retriever.total_chunks == 1

        retriever.index(new_chunks)

        assert retriever.total_chunks == 1
        assert retriever.chunks[0].chunk_id == "math.py:1-5"


def test_dense_metadata_is_preserved():
    """Dense search should preserve the original CodeChunk metadata."""
    chunk = CodeChunk(
        chunk_id="auth.py:10-20",
        file_path="src/auth.py",
        start_line=10,
        end_line=20,
        content="authenticate user token",
        language="python",
    )

    retriever = DenseRetriever()

    with patch.object(retriever, "_encode", side_effect=fake_encode):
        retriever.index([chunk])
        results = retriever.search("authentication")

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "auth.py:10-20"
    assert results[0].chunk.file_path == "src/auth.py"
    assert results[0].chunk.start_line == 10
    assert results[0].chunk.end_line == 20
    assert results[0].chunk.language == "python"
