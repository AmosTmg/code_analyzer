
"""Unit tests for the Hybrid retrieval engine using RRF."""

import unittest
from unittest.mock import patch

from src.models import CodeChunk, SearchResult
from src.vectorization.base import NotIndexedError
from src.vectorization.hybrid import HybridRetriever


class TestHybridRetriever(unittest.TestCase):
    """Test Hybrid retrieval, RRF ranking, and result preservation."""

    def create_chunk(
        self,
        chunk_id: str,
        content: str,
        file_path: str = "src/example.py",
        start_line: int = 1,
        end_line: int = 10,
        language: str = "python",
    ) -> CodeChunk:
        return CodeChunk(
            chunk_id=chunk_id,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            content=content,
            language=language,
        )

    def test_indexing_and_properties(self):
        chunks = [
            self.create_chunk("c1", "authenticate user"),
            self.create_chunk("c2", "connect database"),
        ]

        retriever = HybridRetriever(chunks)

        self.assertTrue(retriever.is_indexed)
        self.assertEqual(retriever.total_chunks, 2)
        self.assertEqual(len(retriever.chunks), 2)

    def test_search_before_indexing_raises(self):
        retriever = HybridRetriever()

        with self.assertRaises(NotIndexedError):
            retriever.search("authentication")

    def test_empty_index_returns_empty(self):
        retriever = HybridRetriever([])

        self.assertTrue(retriever.is_indexed)
        self.assertEqual(retriever.search("anything"), [])

    def test_blank_query_returns_empty(self):
        retriever = HybridRetriever([
            self.create_chunk("c1", "authentication service")
        ])

        self.assertEqual(retriever.search(""), [])
        self.assertEqual(retriever.search("   "), [])

    def test_invalid_top_k_raises_value_error(self):
        retriever = HybridRetriever([
            self.create_chunk("c1", "authentication service")
        ])

        for value in [0, -1, "5", True, False]:
            with self.subTest(top_k=value):
                with self.assertRaises(ValueError):
                    retriever.search("authentication", top_k=value)

    def test_top_k_limits_results(self):
        chunks = [
            self.create_chunk(
                f"c{i}",
                f"function logger event number {i}",
            )
            for i in range(8)
        ]

        retriever = HybridRetriever(chunks)
        results = retriever.search("logger event", top_k=3)

        self.assertLessEqual(len(results), 3)

    def test_results_are_search_result_objects(self):
        retriever = HybridRetriever([
            self.create_chunk("c1", "authenticate user")
        ])

        results = retriever.search("authenticate")

        self.assertTrue(results)
        self.assertIsInstance(results[0], SearchResult)

    def test_metadata_is_preserved(self):
        chunk = self.create_chunk(
            "auth.py:10-20",
            "def authenticate_user(username): pass",
            file_path="src/auth.py",
            start_line=10,
            end_line=20,
        )

        retriever = HybridRetriever([chunk])
        results = retriever.search("authenticate user")

        self.assertTrue(results)
        result = results[0]

        self.assertEqual(result.chunk.chunk_id, "auth.py:10-20")
        self.assertEqual(result.chunk.file_path, "src/auth.py")
        self.assertEqual(result.chunk.start_line, 10)
        self.assertEqual(result.chunk.end_line, 20)
        self.assertEqual(result.chunk.content, chunk.content)

    def test_rrf_combines_rankings(self):
        """A chunk ranked well by both retrievers should score highly."""
        chunks = [
            self.create_chunk("shared", "authenticate user credentials"),
            self.create_chunk("lexical", "authenticate username password"),
            self.create_chunk("semantic", "verify identity and access"),
        ]

        retriever = HybridRetriever(chunks)

        # Mock the component search results so this test checks RRF itself,
        # not the behavior or model output of BM25/Dense.
        bm25_results = [
            SearchResult(chunk=chunks[0], score=0.9),
            SearchResult(chunk=chunks[1], score=0.8),
        ]
        dense_results = [
            SearchResult(chunk=chunks[0], score=0.85),
            SearchResult(chunk=chunks[2], score=0.75),
        ]

        with patch.object(
            retriever.bm25_retriever,
            "search",
            return_value=bm25_results,
        ), patch.object(
            retriever.dense_retriever,
            "search",
            return_value=dense_results,
        ):
            results = retriever.search("authentication", top_k=3)

        self.assertTrue(results)
        self.assertEqual(results[0].chunk.chunk_id, "shared")

    def test_reindexing_replaces_old_chunks(self):
        retriever = HybridRetriever([
            self.create_chunk("old", "authenticate user")
        ])

        retriever.index([
            self.create_chunk("new", "render dashboard")
        ])

        self.assertEqual(retriever.total_chunks, 1)
        self.assertEqual(retriever.chunks[0].chunk_id, "new")


if __name__ == "__main__":
    unittest.main()
