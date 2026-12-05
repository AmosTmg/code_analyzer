"""Thin public wrapper so other modules never import tree-sitter directly."""
from .parser_manager import get_parser, is_supported, parse

__all__ = ["get_parser", "is_supported", "parse"]
