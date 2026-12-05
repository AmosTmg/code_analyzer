"""Tests for structural and fallback chunking."""
import pytest

from src.chunking import ChunkConfig, chunk_file, chunk_repository
from src.chunking import parser_manager
from src.chunking.language_detector import detect_language


def sf(path, content):
    return {"relative_path": path, "content": content, "repository_id": "repo1"}


def assert_valid(chunks, content):
    lines = content.replace("\r\n", "\n").split("\n")
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c.content.strip()
        assert c.content == "\n".join(lines[c.start_line - 1:c.end_line])
        for key in ("chunk_id", "repository_id", "file_path", "language", "chunk_type"):
            assert c.metadata[key]


def test_language_detection():
    assert detect_language("a/b.py") == "python"
    assert detect_language("x.tsx") == "tsx"
    assert detect_language("noext", "#!/usr/bin/env python3\nprint(1)") == "python"
    assert detect_language("blob.xyz") is None


def test_empty_file_returns_no_chunks():
    assert chunk_file(sf("a.py", "  \n\n")) == []


def test_binary_and_minified_are_skipped():
    assert chunk_file(sf("a.js", "x" * 5000)) == []


def test_unknown_language_uses_fallback_with_overlap():
    content = "\n".join(f"line {i}" for i in range(1, 121))
    chunks = chunk_file(sf("notes.xyz", content))
    assert [c.start_line for c in chunks] == [1, 41, 81]
    assert chunks[0].end_line == 50 and chunks[0].metadata["chunk_strategy"] == "fixed_size"
    assert_valid(chunks, content)


def test_markdown_sections_and_parent_path():
    content = "# Title\n\n" + "intro text\n" * 5 + "\n## Setup\n\n" + "step\n" * 5
    cfg = ChunkConfig(min_chunk_tokens=1)
    chunks = chunk_file(sf("README.md", content), cfg)
    assert {c.metadata["symbol_name"] for c in chunks} == {"Title", "Setup"}
    setup = [c for c in chunks if c.metadata["symbol_name"] == "Setup"][0]
    assert setup.metadata["parent_symbol"] == "Title"
    assert_valid(chunks, content)


def test_large_markdown_section_is_split_into_parts():
    content = "# Big\n\n" + "\n\n".join("paragraph " * 30 for _ in range(30))
    chunks = chunk_file(sf("big.md", content), ChunkConfig(max_chunk_tokens=200))
    assert len(chunks) > 3 and all(c.metadata["is_partial"] for c in chunks)
    assert chunks[0].metadata["total_parts"] == len(chunks)
    assert_valid(chunks, content)


def test_chunk_repository_survives_bad_file():
    files = [sf("ok.md", "# Hi\n\ntext"), {"content": "no path"}]
    assert len(chunk_repository(files)) == 1


needs_py = pytest.mark.skipif(
    not parser_manager.is_supported("python"),
    reason="tree-sitter-python missing",
)


@needs_py
def test_python_functions_and_classes():
    content = '''import os

def a():
    return 1

class Auth:
    def login(self, u, p):
        return True

    def logout(self):
        pass
'''
    chunks = chunk_file(sf("auth.py", content))
    types = {(c.metadata["chunk_type"], c.metadata["symbol_name"]) for c in chunks}
    assert ("function", "a") in types and ("class", "Auth") in types and ("imports", None) in types
    assert_valid(chunks, content)


@needs_py
def test_oversized_class_is_split_into_methods_with_parent():
    methods = "\n".join(
        f"    def m{i}(self):\n" + "        x = 1\n" * 20 for i in range(6)
    )
    content = f"class Big:\n    '''doc'''\n\n{methods}"
    chunks = chunk_file(sf("big.py", content), ChunkConfig(max_chunk_tokens=150))
    methods_chunks = [c for c in chunks if c.metadata["chunk_type"] == "method"]
    assert len(methods_chunks) == 6
    assert all(c.metadata["class_name"] == "Big" for c in methods_chunks)
    assert_valid(chunks, content)


@needs_py
def test_oversized_function_split_at_statements():
    body = "\n".join(f"    v{i} = {i}" for i in range(200))
    content = f"def huge():\n{body}\n    return v0\n"
    chunks = chunk_file(sf("h.py", content), ChunkConfig(max_chunk_tokens=100))
    assert len(chunks) > 1
    assert all(c.metadata["symbol_name"] == "huge" and c.metadata["is_partial"] for c in chunks)
    assert_valid(chunks, content)


@needs_py
def test_syntax_error_does_not_crash():
    content = "def broken(:\n    return\n\ndef ok():\n    pass\n"
    assert_valid(chunk_file(sf("bad.py", content)), content)
