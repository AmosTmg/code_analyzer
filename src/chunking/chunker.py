"""Main entry point: chunk_file() / chunk_repository().

Pipeline: read -> detect language -> pick parser/strategy -> structural chunking
          -> metadata -> validation -> list[CodeChunk]
"""
from __future__ import annotations

import logging
import os
from typing import Any, Iterable, List, Optional, Tuple

from src.models import CodeChunk

from . import parser_manager
from .code_chunker import LANGUAGES, chunk_code
from .common import LineIndex, RawChunk
from .config import ChunkConfig
from .css_chunker import chunk_css
from .fallback_chunker import fixed_size_chunks
from .html_chunker import chunk_html
from .language_detector import detect_language, looks_binary
from .metadata import FileContext, build_chunks
from .text_chunker import chunk_text
from .validator import validate_chunks

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- input adapter
def _get(obj: Any, *names: str):
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _read_source(source_file: Any, repository_id: Optional[str]) -> Tuple[str, Optional[str], str]:
    """Accept a path string, a dict, or any object (e.g. your scanner's SourceFile).

    Recognised attributes - relative path: relative_path/file_path/path; text: content/text/source;
    disk path: absolute_path/full_path/path; repo id: repository_id.
    """
    if isinstance(source_file, (str, os.PathLike)):
        source_file = {"path": str(source_file)}
    rel = _get(source_file, "relative_path", "file_path", "path")
    disk = _get(source_file, "absolute_path", "full_path", "path", "file_path")
    text = _get(source_file, "content", "text", "source")
    repo = repository_id or _get(source_file, "repository_id") or "default"
    if rel is None:
        raise ValueError("source file has no path (expected relative_path / file_path / path)")
    rel = str(rel).replace("\\", "/")
    if text is None:
        with open(str(disk), "rb") as fh:
            raw = fh.read(ChunkConfig.max_file_bytes + 1)
        if looks_binary(raw):
            return rel, None, repo
        text = raw.decode("utf-8", errors="replace")
    elif isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return rel, text, repo


# ---------------------------------------------------------------- strategy selection
def _structural(language: Optional[str], content: str, lines: List[str], cfg: ChunkConfig) -> Tuple[List[RawChunk], str]:
    if language in ("markdown", "text"):
        return chunk_text(lines, cfg, language), "recursive_text"
    if language == "html" and parser_manager.is_supported("html"):
        tree = parser_manager.parse("html", content)
        return (chunk_html(tree, lines, cfg) if tree else []), "tree_sitter"
    if language == "css" and parser_manager.is_supported("css"):
        tree = parser_manager.parse("css", content)
        return (chunk_css(tree, lines, cfg) if tree else []), "tree_sitter"
    if language in LANGUAGES and parser_manager.is_supported(language):
        tree = parser_manager.parse(language, content)
        return (chunk_code(tree, lines, language, cfg) if tree else []), "tree_sitter"
    return [], "fixed_size"


# ---------------------------------------------------------------- public API
def chunk_file(source_file: Any, config: Optional[ChunkConfig] = None,
               repository_id: Optional[str] = None) -> List[CodeChunk]:
    cfg = config or ChunkConfig()
    path, content, repo = _read_source(source_file, repository_id)
    if content is None:
        logger.info("Skipping binary file %s", path)
        return []
    if len(content.encode("utf-8", "ignore")) > cfg.max_file_bytes:
        logger.info("Skipping %s: larger than %d bytes", path, cfg.max_file_bytes)
        return []

    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not any(l.strip() for l in lines):
        return []                                                  # empty file -> no chunks
    if max(len(l) for l in lines) > cfg.max_line_length:
        logger.info("Skipping %s: very long lines (minified/generated?)", path)
        return []

    language = detect_language(path, content)
    label = language or "unknown"
    ctx = FileContext(path, label, repo, lines, LineIndex(lines, cfg.chars_per_token))

    try:
        raws, strategy = _structural(language, content, lines, cfg)
    except Exception:
        logger.exception("Structural chunking failed for %s; using fallback", path)
        raws, strategy = [], "fixed_size"
    if not raws:
        raws, strategy = fixed_size_chunks(lines, cfg), "fixed_size"

    chunks, report = validate_chunks(build_chunks(raws, ctx, strategy), lines, cfg)
    if report.coverage < cfg.min_coverage and strategy != "fixed_size":
        logger.warning("%s: coverage %.1f%% - re-chunking with fallback", path, report.coverage * 100)
        chunks, report = validate_chunks(build_chunks(fixed_size_chunks(lines, cfg), ctx, "fixed_size"), lines, cfg)
    for issue in report.issues:
        logger.warning("%s: %s", path, issue)
    return chunks


def chunk_repository(source_files: Iterable[Any], config: Optional[ChunkConfig] = None,
                     repository_id: Optional[str] = None) -> List[CodeChunk]:
    all_chunks: List[CodeChunk] = []
    for sf in source_files:
        try:
            all_chunks.extend(chunk_file(sf, config, repository_id))
        except Exception:                                          # one bad file must not stop indexing
            logger.exception("Failed to chunk %r", sf)
    return all_chunks
