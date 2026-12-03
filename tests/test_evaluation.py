
"""Unit tests for retrieval evaluation metrics."""
from src.vectorization.base import NotIndexedError
from src.models import CodeChunk, SearchResult
from src.vectorization.evaluation import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    evaluate_query,
)


def make_result(chunk_id):
    chunk = CodeChunk(
        chunk_id=chunk_id,
        file_path="example.py",
        start_line=1,
        end_line=10,
        content="def example(): pass",
        language="python",
    )

    return SearchResult(chunk=chunk, score=0.9)


def test_precision_at_k():
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
        make_result("D"),
        make_result("E"),
    ]

    assert precision_at_k(results, {"B", "C"}, 5) == 0.4


def test_recall_at_k():
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
    ]

    assert recall_at_k(results, {"B", "C"}, 3) == 1.0


def test_reciprocal_rank():
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
    ]

    assert reciprocal_rank(results, {"B", "C"}) == 0.5


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([0.5, 1.0, 0.0]) == 0.5


def test_evaluate_query():
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
    ]

    metrics = evaluate_query(results, {"B", "C"}, 3)

    assert metrics["precision@3"] == 2 / 3
    assert metrics["recall@3"] == 1.0
    assert metrics["reciprocal_rank"] == 0.5
