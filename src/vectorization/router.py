
"""Automatic retrieval strategy selection."""

import re

from src.vectorization.config import RetrievalStrategy


class QueryRouter:
    """Select a retrieval strategy based on query characteristics."""

    EXACT_IDENTIFIER = re.compile(
        r"^[A-Za-z_][A-Za-z0-9_]*$"
    )

    COMPLEX_KEYWORDS = {
        "explain",
        "architecture",
        "relationship",
        "across",
        "interact",
        "flow",
        "overall",
        "dependencies",
        "project",
    }

    SEMANTIC_KEYWORDS = {
        "how",
        "why",
        "where",
        "understand",
        "meaning",
        "purpose",
        "work",
        "implemented",
    }

    @classmethod
    def select(cls, query: str) -> RetrievalStrategy:
        """Choose a strategy based on query characteristics."""

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            return RetrievalStrategy.HYBRID

        query = query.strip()
        words = query.split()
        word_set = set(words)
        lower_words = {word.lower() for word in words}

        # Exact function, class, or variable identifier.
        if cls.EXACT_IDENTIFIER.fullmatch(query):
            return RetrievalStrategy.BM25

        # Broad repository-level questions.
        if (
            len(words) >= 7
            and lower_words.intersection(cls.COMPLEX_KEYWORDS)
        ):
            return RetrievalStrategy.HYBRID

        # Natural-language semantic questions.
        if lower_words.intersection(cls.SEMANTIC_KEYWORDS):
            return RetrievalStrategy.DENSE

        # Short keyword-oriented searches.
        if len(words) <= 4:
            return RetrievalStrategy.BM25

        # General codebase questions.
        return RetrievalStrategy.HYBRID
