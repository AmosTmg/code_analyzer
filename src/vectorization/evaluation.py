
"""Evaluation metrics for code retrieval strategies."""

from typing import Dict, Iterable, List, Set

from src.models import SearchResult


def _validate_k(k: int) -> int:
    """Validate that k is a positive integer."""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    return k


def _unique_chunk_ids(
    results: List[SearchResult],
    k: int,
) -> List[str]:
    """Return unique chunk IDs from the first k results, preserving order."""

    seen: Set[str] = set()
    unique_ids: List[str] = []

    for result in results[:k]:
        chunk_id = result.chunk.chunk_id

        if chunk_id not in seen:
            seen.add(chunk_id)
            unique_ids.append(chunk_id)

    return unique_ids


def precision_at_k(
    results: List[SearchResult],
    relevant_chunk_ids: Set[str],
    k: int = 5,
) -> float:
    """Calculate Precision@K.

    Precision@K = relevant results in top K / K.
    Missing result slots count as non-relevant.
    """

    k = _validate_k(k)

    retrieved_ids = _unique_chunk_ids(results, k)

    relevant_count = sum(
        chunk_id in relevant_chunk_ids
        for chunk_id in retrieved_ids
    )

    return relevant_count / k


def recall_at_k(
    results: List[SearchResult],
    relevant_chunk_ids: Set[str],
    k: int = 5,
) -> float:
    """Calculate Recall@K."""

    k = _validate_k(k)

    if not relevant_chunk_ids:
        return 0.0

    retrieved_ids = set(_unique_chunk_ids(results, k))

    relevant_found = len(
        retrieved_ids & relevant_chunk_ids
    )

    return relevant_found / len(relevant_chunk_ids)


def reciprocal_rank(
    results: List[SearchResult],
    relevant_chunk_ids: Set[str],
) -> float:
    """Return the reciprocal rank of the first relevant result."""

    if not relevant_chunk_ids:
        return 0.0

    seen: Set[str] = set()

    for rank, result in enumerate(results, start=1):
        chunk_id = result.chunk.chunk_id

        # Duplicate chunk IDs should not affect ranking.
        if chunk_id in seen:
            continue

        seen.add(chunk_id)

        if chunk_id in relevant_chunk_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    reciprocal_ranks: Iterable[float],
) -> float:
    """Calculate mean reciprocal rank across multiple queries."""

    scores = list(reciprocal_ranks)

    if not scores:
        return 0.0

    return sum(scores) / len(scores)


def evaluate_query(
    results: List[SearchResult],
    relevant_chunk_ids: Set[str],
    k: int = 5,
) -> Dict[str, float]:
    """Calculate retrieval metrics for one query."""

    k = _validate_k(k)

    return {
        f"precision@{k}": precision_at_k(
            results,
            relevant_chunk_ids,
            k,
        ),
        f"recall@{k}": recall_at_k(
            results,
            relevant_chunk_ids,
            k,
        ),
        "reciprocal_rank": reciprocal_rank(
            results,
            relevant_chunk_ids,
        ),
    }
