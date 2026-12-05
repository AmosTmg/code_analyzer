"""Core data models representing code chunks, search results, and repository metadata."""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class CodeChunk:
    """Represents an extracted snippet of source code with exact provenance metadata.
    
    Attributes:
        chunk_id: Unique identifier for the chunk (e.g., 'src/main.py:1-50').
        file_path: Relative path of the source file from repository root.
        start_line: Starting line number in the source file (1-based, inclusive).
        end_line: Ending line number in the source file (1-based, inclusive).
        content: The actual source code content.
        language: Programming language identifier (e.g., 'python', 'javascript').
    """

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    content: str
    language: str
    metadata: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def token_estimate(self) -> int:
        return int(self.metadata.get("token_estimate", len(self.content) // 4))

    def embedding_text(self) -> str:
        """Return source text with structural context for lexical/vector indexing."""
        header = [f"File: {self.file_path}", f"Language: {self.language}"]
        for key, label in (("chunk_type", "Type"), ("symbol_name", "Symbol")):
            value = self.metadata.get(key)
            if value:
                header.append(f"{label}: {value}")
        parent = self.metadata.get("class_name") or self.metadata.get("parent_symbol")
        if parent:
            header.append(f"Parent: {parent}")
        if self.metadata.get("is_partial"):
            header.append(
                f"Part: {self.metadata.get('part_number')}/"
                f"{self.metadata.get('total_parts')}"
            )
        return "\n".join(header) + "\n\n" + self.content

    def chroma_metadata(self) -> Dict[str, Any]:
        """Return flat metadata containing only Chroma-supported scalar values."""
        return {
            key: value if isinstance(value, (str, int, float, bool)) else str(value)
            for key, value in self.metadata.items()
            if value is not None
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "language": self.language,
            "content": self.content,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "metadata": dict(self.metadata),
        }

    def to_context_string(self) -> str:
        """Formats the chunk into a standardized context block.
        
        Designed for modular downstream consumption (e.g., future LLM prompts).
        """
        header = f"--- File: {self.file_path} (Lines {self.start_line}-{self.end_line}) [{self.language}] ---"
        return f"{header}\n{self.content}"


@dataclass
class SearchResult:
    """Represents a retrieved code chunk paired with its relevance score.
    
    Attributes:
        chunk: The retrieved CodeChunk instance.
        score: Relevance score (e.g., cosine similarity, higher is better).
    """

    chunk: CodeChunk
    score: float


@dataclass
class RepoSummary:
    """Summary statistics and structure of an analyzed repository.
    
    Attributes:
        repo_name: Cleaned name of the repository.
        total_files: Count of supported source files processed.
        total_chunks: Count of code chunks indexed.
        file_list: List of supported relative file paths.
        language_breakdown: Mapping of programming language name to file count.
    """

    repo_name: str
    total_files: int
    total_chunks: int
    file_list: List[str] = field(default_factory=list)
    language_breakdown: Dict[str, int] = field(default_factory=dict)
