
"""Unit tests for the automatic retrieval engine."""

import pytest

from src.models import CodeChunk, SearchResult
from src.vectorization.auto import AutoRetriever
from src.vectorization.config import RetrievalStrategy
from src.vectorization.base import NotIndexedError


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


@pytest.fixture
def sample_chunks():
    """Provide sample code chunks."""
    return [
        create_chunk(
            "auth.py:1-5",
            "auth.py",
            "def authenticate_user(token): "
            "return verify_token(token)",
        ),
        create_chunk(
            "math.py:1-5",
            "math.py",
            "def calculate_sum(a, b): "
            "return a + b",
        ),
    ]


def test_auto_retriever_indexes_chunks(sample_chunks):
    """AutoRetriever should index and expose its chunks."""
    retriever = AutoRetriever(sample_chunks)

    assert retriever.is_indexed
    assert retriever.total_chunks == 2
    assert len(retriever.chunks) == 2


def test_auto_retriever_routes_identifier_to_bm25(sample_chunks):
    """Exact code identifiers should select BM25."""
    retriever = AutoRetriever(sample_chunks)

    results = retriever.search(
        "authenticate_user",
        top_k=2,
    )

    assert retriever.is_indexed
    assert retriever.selected_strategy == RetrievalStrategy.BM25
    assert len(results) > 0
    assert isinstance(results[0], SearchResult)
    assert results[0].chunk.file_path == "auth.py"


def test_auto_retriever_routes_semantic_query_to_dense(sample_chunks):
    """Semantic queries should select Dense retrieval."""
    retriever = AutoRetriever(sample_chunks)

    # The router selects Dense for this natural-language query.
    # This test checks routing only, without requiring model loading.
    from src.vectorization.router import QueryRouter

    strategy = QueryRouter.select(
        "How does authentication work?"
    )

    assert strategy == RetrievalStrategy.DENSE


def test_auto_retriever_routes_complex_query_to_hybrid():
    """Complex project questions should select Hybrid."""
    from src.vectorization.router import QueryRouter

    strategy = QueryRouter.select(
        "Explain the architecture and dependencies "
        "across the entire project codebase"
    )

    assert strategy == RetrievalStrategy.HYBRID


def test_auto_retriever_search_before_indexing_raises_error():
    """Searching before indexing should raise NotIndexedError."""
    retriever = AutoRetriever()

    with pytest.raises(NotIndexedError):
        retriever.search("authenticate_user")


def test_auto_retriever_empty_query_returns_empty(sample_chunks):
    """Blank queries should return no results."""
    retriever = AutoRetriever(sample_chunks)

    assert retriever.search("") == []
    assert retriever.search("   ") == []


def test_auto_retriever_invalid_top_k_raises_error(sample_chunks):
    """Invalid top_k values should raise ValueError."""
    retriever = AutoRetriever(sample_chunks)

    for invalid_k in [0, -1, True, False, "invalid"]:
        with pytest.raises(ValueError):
            retriever.search("authenticate_user", top_k=invalid_k)


def test_auto_retriever_reindexing_replaces_chunks(sample_chunks):
    """Reindexing should replace the previous code chunks."""
    retriever = AutoRetriever(sample_chunks)

    new_chunks = [
        create_chunk(
            "new.py:1-5",
            "new.py",
            "def create_new_feature(): pass",
        )
    ]

    retriever.index(new_chunks)

    assert retriever.is_indexed
    assert retriever.total_chunks == 1
    assert retriever.chunks[0].chunk_id == "new.py:1-5"

    results = retriever.search("create_new_feature")

    assert results
    assert results[0].chunk.file_path == "new.py"
