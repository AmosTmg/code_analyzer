"""Shared helpers: RawChunk, token/line index, range splitting, gap filling, merging."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class RawChunk:
    """A chunk described only by line numbers + labels; text is sliced later from the source."""
    start_line: int                      # 1-based, inclusive
    end_line: int                        # 1-based, inclusive
    chunk_type: str
    symbol_name: Optional[str] = None
    class_name: Optional[str] = None
    parent_symbol: Optional[str] = None
    signature: Optional[str] = None
    part_number: int = 1
    total_parts: int = 1
    is_partial: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


class LineIndex:
    """Fast token estimates for any line range using prefix sums."""

    def __init__(self, lines: Sequence[str], chars_per_token: float = 3.5):
        self.lines = lines
        self._prefix = [0.0]
        for line in lines:
            self._prefix.append(self._prefix[-1] + (len(line) + 1) / chars_per_token)

    def tokens(self, start: int, end: int) -> int:
        if end < start:
            return 0
        return int(math.ceil(self._prefix[end] - self._prefix[start - 1]))

    def text(self, start: int, end: int) -> str:
        return "\n".join(self.lines[start - 1:end])

    def is_blank(self, start: int, end: int) -> bool:
        return all(not l.strip() for l in self.lines[start - 1:end])


# ---------------------------------------------------------------- tree-sitter node helpers
def node_start_line(node) -> int:
    return node.start_point[0] + 1


def node_end_line(node) -> int:
    row, col = node.end_point
    if col == 0 and row > node.start_point[0]:   # node ends right after a newline
        row -= 1
    return row + 1


def node_text(node) -> str:
    return node.text.decode("utf-8", "replace") if node is not None and node.text else ""


# ---------------------------------------------------------------- splitting
def split_range(idx: LineIndex, start: int, end: int, max_tokens: int) -> List[Tuple[int, int]]:
    """Split [start, end] into pieces <= max_tokens, preferring to cut after a blank line."""
    if idx.tokens(start, end) <= max_tokens:
        return [(start, end)]
    out: List[Tuple[int, int]] = []
    cur = start
    while cur <= end:
        if idx.tokens(cur, end) <= max_tokens:
            out.append((cur, end))
            break
        last = cur
        while last < end and idx.tokens(cur, last + 1) <= max_tokens:
            last += 1
        cut = last
        for k in range(last, cur + (last - cur) // 2, -1):      # look for a blank line in 2nd half
            if not idx.lines[k - 1].strip():
                cut = k
                break
        out.append((cur, cut))
        cur = cut + 1
    return out


def emit_split(idx: LineIndex, start: int, end: int, max_tokens: int, **kw) -> List[RawChunk]:
    """Create one RawChunk, or several 'part' chunks when the range is too large."""
    ranges = split_range(idx, start, end, max_tokens)
    total = len(ranges)
    return [
        RawChunk(s, e, part_number=i + 1, total_parts=total, is_partial=total > 1, **kw)
        for i, (s, e) in enumerate(ranges)
    ]


# ---------------------------------------------------------------- gap filling
_ONLY_CLOSERS = re.compile(r"^[\s\}\)\];,]*$")
_IMPORT_PREFIXES = ("import ", "from ", "#include", "using ", "package ", "use ", "require", "export *", "extern crate")


def gap_chunks(idx: LineIndex, covered: Iterable[RawChunk], start: int, end: int, max_tokens: int,
               chunk_type: str = "module_code", class_name: Optional[str] = None,
               parent_symbol: Optional[str] = None, label_imports: bool = True) -> List[RawChunk]:
    """Chunks for lines in [start, end] that no chunk covers (imports, constants, fields...)."""
    mark = [False] * (end - start + 2)
    for c in covered:
        for ln in range(max(c.start_line, start), min(c.end_line, end) + 1):
            mark[ln - start] = True
    out: List[RawChunk] = []
    ln = start
    while ln <= end:
        if mark[ln - start]:
            ln += 1
            continue
        run_start = ln
        while ln <= end and not mark[ln - start]:
            ln += 1
        s, e = run_start, ln - 1
        while s <= e and not idx.lines[s - 1].strip():
            s += 1
        while e >= s and not idx.lines[e - 1].strip():
            e -= 1
        if s > e:
            continue
        block = idx.lines[s - 1:e]
        if all(_ONLY_CLOSERS.match(l) for l in block):
            continue
        ctype = chunk_type
        if label_imports and chunk_type == "module_code":
            body = [l.strip() for l in block if l.strip()]
            if body and all(l.startswith(_IMPORT_PREFIXES) or l.startswith(("#", "//")) for l in body):
                ctype = "imports"
        out.extend(emit_split(idx, s, e, max_tokens, chunk_type=ctype,
                              class_name=class_name, parent_symbol=parent_symbol))
    return out


# ---------------------------------------------------------------- merging tiny neighbours
def merge_tiny(idx: LineIndex, chunks: List[RawChunk], min_tokens: int, max_tokens: int,
               types: Sequence[str], group_type: str, require_same_parent: bool = True) -> List[RawChunk]:
    chunks = sorted(chunks, key=lambda c: (c.start_line, c.end_line))
    out: List[RawChunk] = []
    for c in chunks:
        if out:
            p = out[-1]
            gap_blank = c.start_line > p.end_line and idx.is_blank(p.end_line + 1, c.start_line - 1)
            adjacent = c.start_line == p.end_line + 1 or gap_blank
            same_parent = (p.parent_symbol == c.parent_symbol) or not require_same_parent
            tiny = idx.tokens(p.start_line, p.end_line) < min_tokens or idx.tokens(c.start_line, c.end_line) < min_tokens
            if (adjacent and same_parent and tiny and not p.is_partial and not c.is_partial
                    and p.chunk_type in types and c.chunk_type in types
                    and idx.tokens(p.start_line, c.end_line) <= max_tokens):
                names = [n for n in (p.symbol_name, c.symbol_name) if n]
                merged_name = ", ".join(dict.fromkeys(", ".join(names).split(", ")))[:120] or None
                out[-1] = RawChunk(p.start_line, c.end_line,
                                   group_type,
                                   symbol_name=merged_name, parent_symbol=p.parent_symbol,
                                   class_name=p.class_name, extra={})
                continue
        out.append(c)
    return out
