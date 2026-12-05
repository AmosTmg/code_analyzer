"""CSS chunking: one chunk per rule; @media/@supports/@keyframes blocks stay whole when they fit.

Oversized at-rules are split into their inner rules and every inner chunk keeps the at-rule
header (e.g. '@media (max-width: 768px)') as `parent_symbol`, so conditions are never lost.
"""
from __future__ import annotations

import re
from typing import List, Optional

from .common import (LineIndex, RawChunk, emit_split, gap_chunks, merge_tiny, node_end_line,
                     node_start_line, node_text)
from .config import ChunkConfig

RULES = {"rule_set", "keyframe_block"}
AT_BLOCKS = {"media_statement", "supports_statement", "keyframes_statement", "at_rule", "scope_statement"}
BLOCKS = {"block", "keyframe_block_list"}


def _collapse(text: str, limit: int = 160) -> str:
    return re.sub(r"\s+", " ", text).strip()[:limit]


def chunk_css(tree, lines: List[str], cfg: ChunkConfig) -> List[RawChunk]:
    idx = LineIndex(lines, cfg.chars_per_token)
    max_tokens = cfg.max_chunk_tokens

    def leading_start(node) -> int:
        start, prev = node_start_line(node), node.prev_sibling
        while prev is not None and prev.type == "comment" and node_end_line(prev) >= start - 1:
            start, prev = node_start_line(prev), prev.prev_sibling
        return start

    def visit(nodes, out: List[RawChunk], parent: Optional[str]):
        for n in nodes:
            s, e = leading_start(n), node_end_line(n)
            if n.type in RULES:
                sel_node = next((c for c in n.named_children if c.type in ("selectors", "integer_value", "from", "to")), None)
                selector = _collapse(node_text(sel_node) if sel_node is not None else lines[s - 1])
                out.extend(emit_split(idx, s, e, max_tokens, chunk_type="css_rule", symbol_name=selector,
                                      parent_symbol=parent, extra={"selector": selector, "rule_type": n.type}))
            elif n.type in AT_BLOCKS:
                header = _collapse(node_text(n).split("{", 1)[0])
                block = next((c for c in n.named_children if c.type in BLOCKS), None)
                extra = {"rule_type": n.type.replace("_statement", ""), "at_rule": header}
                if idx.tokens(s, e) <= max_tokens or block is None:
                    out.extend(emit_split(idx, s, e, max_tokens, chunk_type="css_at_rule", symbol_name=header,
                                          parent_symbol=parent, extra=extra))
                    continue
                local: List[RawChunk] = []
                visit(list(block.named_children), local, header)
                local += gap_chunks(idx, local, s, e, max_tokens, chunk_type="css_at_rule_fragment",
                                    parent_symbol=header, label_imports=False)
                out.extend(local)
            # @import / @charset / comments are picked up by the gap pass below

    out: List[RawChunk] = []
    visit(list(tree.root_node.named_children), out, None)
    out += gap_chunks(idx, out, 1, len(lines), max_tokens, chunk_type="css_misc", label_imports=False)
    out = merge_tiny(idx, out, cfg.min_chunk_tokens, max_tokens, ("css_rule",), "css_group")
    return sorted(out, key=lambda c: (c.start_line, c.end_line))
