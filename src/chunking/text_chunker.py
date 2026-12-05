"""Markdown / plain-text chunking (recursive: headings -> paragraphs -> lines)."""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .common import LineIndex, RawChunk, emit_split, merge_tiny
from .config import ChunkConfig

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _sections(lines: List[str], markdown: bool) -> List[Tuple[int, int, Optional[str], Optional[str]]]:
    """Return (start, end, title, parent_path) for each heading section."""
    if not markdown:
        return [(1, len(lines), None, None)]
    sections, stack = [], []
    cur_start, cur_title, cur_parent = 1, None, None
    in_fence = False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        m = None if in_fence else HEADING.match(line)
        if not m:
            continue
        if i - 1 >= cur_start:
            sections.append((cur_start, i - 1, cur_title, cur_parent))
        level, title = len(m.group(1)), m.group(2)
        while stack and stack[-1][0] >= level:
            stack.pop()
        cur_parent = " > ".join(t for _, t in stack) or None
        stack.append((level, title))
        cur_start, cur_title = i, title
    sections.append((cur_start, len(lines), cur_title, cur_parent))
    return sections


def chunk_text(lines: List[str], cfg: ChunkConfig, language: str = "markdown") -> List[RawChunk]:
    idx = LineIndex(lines, cfg.chars_per_token)
    out: List[RawChunk] = []
    for s, e, title, parent in _sections(lines, language == "markdown"):
        while s <= e and not lines[s - 1].strip():
            s += 1
        while e >= s and not lines[e - 1].strip():
            e -= 1
        if s > e:
            continue
        out.extend(emit_split(idx, s, e, cfg.max_chunk_tokens, chunk_type="doc_section",
                              symbol_name=title, parent_symbol=parent))
    return merge_tiny(idx, out, cfg.min_chunk_tokens, cfg.max_chunk_tokens, ("doc_section",),
                      "doc_section", require_same_parent=False)
