"""Step 2 - Tree-sitter parser selection.

Install (py-tree-sitter >= 0.22):
    pip install tree-sitter tree-sitter-python tree-sitter-java tree-sitter-javascript \
        tree-sitter-typescript tree-sitter-html tree-sitter-css tree-sitter-c tree-sitter-cpp \
        tree-sitter-go tree-sitter-rust
A language whose grammar package is missing is simply reported as unsupported and the
chunker falls back to fixed-size chunking for it.
"""
from __future__ import annotations

import importlib
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# language label -> (python module, function returning the grammar)
_GRAMMARS = {
    "python": ("tree_sitter_python", "language"),
    "java": ("tree_sitter_java", "language"),
    "javascript": ("tree_sitter_javascript", "language"),
    "jsx": ("tree_sitter_javascript", "language"),        # JS grammar already understands JSX
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "html": ("tree_sitter_html", "language"),
    "css": ("tree_sitter_css", "language"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
    "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"),
}

_parsers: Dict[str, object] = {}
_unavailable: set = set()


def _build_parser(language: str):
    from tree_sitter import Language, Parser

    module_name, func_name = _GRAMMARS[language]
    grammar = Language(getattr(importlib.import_module(module_name), func_name)())
    try:
        return Parser(grammar)                 # py-tree-sitter >= 0.22
    except TypeError:                          # older API
        parser = Parser()
        parser.set_language(grammar)
        return parser


def get_parser(language: str) -> Optional[object]:
    if language not in _GRAMMARS or language in _unavailable:
        return None
    if language not in _parsers:
        try:
            _parsers[language] = _build_parser(language)
        except Exception as exc:               # missing package / version mismatch
            logger.warning("Tree-sitter grammar for %s unavailable (%s); using fallback.", language, exc)
            _unavailable.add(language)
            return None
    return _parsers[language]


def is_supported(language: Optional[str]) -> bool:
    return language is not None and get_parser(language) is not None


def parse(language: str, source: str):
    """Parse source text; returns a tree-sitter Tree or None if unsupported/failed."""
    parser = get_parser(language)
    if parser is None:
        return None
    try:
        return parser.parse(source.encode("utf-8"))
    except Exception as exc:
        logger.warning("Parsing failed for %s: %s", language, exc)
        return None
