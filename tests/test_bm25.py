"""Unit tests for the BM25 retrieval engine."""

import unittest

from src.models import CodeChunk, SearchResult
from src.vectorization.base import NotIndexedError
from src.vectorization.bm25 import BM25Retriever


class TestBM25Retriever(unittest.TestCase):
    """Test BM25 indexing, ranking, and metadata preservation."""

    @staticmethod
    def _create_chunk(
        chunk_id: str,
        content: str,
        file_path: str = "src/example.py",
        start_line: int = 1,
        end_line: int = 10,
        language: str = "python",
    ) -> CodeChunk:
        """Create a CodeChunk with test metadata."""
        return CodeChunk(
            chunk_id=chunk_id,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            content=content,
            language=language,
        )

    # Indexing and properties
    def test_indexing_and_properties(self):
        chunks = [
            self._create_chunk("chunk_1", "def add(a, b): return a + b"),
            self._create_chunk("chunk_2", "def sub(a, b): return a - b"),
        ]

        retriever = BM25Retriever(chunks)

        self.assertTrue(retriever.is_indexed)
        self.assertEqual(retriever.total_chunks, 2)
        self.assertEqual(len(retriever.chunks), 2)
        self.assertEqual(retriever.chunks[0].chunk_id, "chunk_1")

    def test_search_before_indexing_raises_error(self):
        retriever = BM25Retriever()

        self.assertFalse(retriever.is_indexed)
        with self.assertRaises(NotIndexedError):
            retriever.search("any query")

    def test_empty_chunk_collection(self):
        retriever = BM25Retriever([])

        self.assertTrue(retriever.is_indexed)
        self.assertEqual(retriever.total_chunks, 0)
        self.assertEqual(retriever.search("query"), [])

    # Query validation
    def test_empty_or_whitespace_query_returns_empty_results(self):
        retriever = BM25Retriever([
            self._create_chunk("c1", "print('hello world')")
        ])

        self.assertEqual(retriever.search(""), [])
        self.assertEqual(retriever.search("   "), [])
        self.assertEqual(retriever.search("\t\n"), [])

    def test_invalid_top_k_raises_value_error(self):
        retriever = BM25Retriever([
            self._create_chunk("c1", "print('hello')")
        ])

        invalid_values = [0, -1, -5, "three", True, False]
        for value in invalid_values:
            with self.subTest(top_k=value):
                with self.assertRaises(ValueError):
                    retriever.search("hello", top_k=value)

    def test_top_k_limiting(self):
        chunks = [
            self._create_chunk(
                f"c_{i}", f"logger.info event number {i} occurred"
            )
            for i in range(10)
        ]
        retriever = BM25Retriever(chunks)

        self.assertLessEqual(len(retriever.search("logger event", top_k=4)), 4)
        self.assertLessEqual(len(retriever.search("logger event", top_k=20)), 10)

    # Relevance and ranking
    def test_relevance_ranking(self):
        chunk_auth = self._create_chunk(
            "auth:1-5",
            "def authenticate_user(username, password): "
            "validate_credentials(username)",
            file_path="src/auth.py",
        )
        chunk_db = self._create_chunk(
            "db:1-5",
            "def connect_database(host, port, db_name): "
            "create_connection(host)",
            file_path="src/db.py",
        )
        chunk_ui = self._create_chunk(
            "ui:1-5",
            "def render_dashboard(user_theme): load_template dashboard",
            file_path="src/ui.py",
        )

        retriever = BM25Retriever([chunk_auth, chunk_db, chunk_ui])
        results = retriever.search("database connection host", top_k=3)

        self.assertTrue(results)
        self.assertEqual(results[0].chunk.chunk_id, "db:1-5")
        self.assertEqual(results[0].chunk.file_path, "src/db.py")
        scores = [result.score for result in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_query_with_no_matching_tokens_returns_empty(self):
        chunks = [
            self._create_chunk(
                "c1", "def calculate_factorial(n): math factorial"
            ),
            self._create_chunk(
                "c2", "def matrix_multiply(a, b): numpy dot"
            ),
        ]
        retriever = BM25Retriever(chunks)

        self.assertEqual(
            retriever.search("docker kubernetes container"), []
        )

    def test_results_are_search_result_objects(self):
        retriever = BM25Retriever([
            self._create_chunk("c1", "database connection")
        ])
        results = retriever.search("database")

        self.assertTrue(results)
        self.assertIsInstance(results[0], SearchResult)

    # Metadata preservation
    def test_metadata_preservation(self):
        original_chunk = self._create_chunk(
            "models.py:10-25",
            "class UserProfile(BaseModel): id name",
            file_path="src/database/models.py",
            start_line=10,
            end_line=25,
        )
        retriever = BM25Retriever([original_chunk])
        results = retriever.search("UserProfile BaseModel")

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIsInstance(result, SearchResult)
        self.assertEqual(result.chunk.chunk_id, "models.py:10-25")
        self.assertEqual(result.chunk.file_path, "src/database/models.py")
        self.assertEqual(result.chunk.start_line, 10)
        self.assertEqual(result.chunk.end_line, 25)
        self.assertEqual(result.chunk.language, "python")
        self.assertEqual(result.chunk.content, original_chunk.content)
        self.assertIsInstance(result.score, float)

    # Deterministic behavior
    def test_deterministic_tie_breaking(self):
        chunk_b = self._create_chunk(
            "b_file.py:1-5", "status check", file_path="b_file.py"
        )
        chunk_a = self._create_chunk(
            "a_file.py:1-5", "status check", file_path="a_file.py"
        )
        retriever = BM25Retriever([chunk_b, chunk_a])

        results1 = retriever.search("status check", top_k=2)
        results2 = retriever.search("status check", top_k=2)
        ids1 = [result.chunk.chunk_id for result in results1]
        ids2 = [result.chunk.chunk_id for result in results2]

        self.assertEqual(len(results1), 2)
        self.assertEqual(ids1, ids2)
        self.assertEqual(ids1, ["a_file.py:1-5", "b_file.py:1-5"])

    # Code identifier search
    def test_camel_case_identifier_search(self):
        chunk = self._create_chunk(
            "service:1-5",
            "class UserService: "
            "def getUserAccountBalance(self, userId): pass",
        )
        retriever = BM25Retriever([chunk])
        results = retriever.search("user account balance")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.chunk_id, "service:1-5")

    def test_snake_case_identifier_search(self):
        chunk = self._create_chunk(
            "service:1-5",
            "def get_user_account_balance(user_id): pass",
        )
        retriever = BM25Retriever([chunk])
        results = retriever.search("user account balance")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.chunk_id, "service:1-5")

    # Reindexing
    def test_reindexing_replaces_previous_index(self):
        retriever = BM25Retriever([
            self._create_chunk("v1_1", "authenticate admin user"),
            self._create_chunk("v1_2", "validate security token"),
        ])
        self.assertEqual(retriever.total_chunks, 2)

        results_v1 = retriever.search("authenticate")
        self.assertTrue(results_v1)
        self.assertEqual(results_v1[0].chunk.chunk_id, "v1_1")

        retriever.index([
            self._create_chunk("v2_1", "render canvas interface")
        ])

        self.assertEqual(retriever.total_chunks, 1)
        self.assertEqual(retriever.chunks[0].chunk_id, "v2_1")
        self.assertEqual(retriever.search("authenticate"), [])

        results_v2 = retriever.search("canvas")
        self.assertTrue(results_v2)
        self.assertEqual(results_v2[0].chunk.chunk_id, "v2_1")


if __name__ == "__main__":
    unittest.main()
