"""Fixed-size, line-based chunker (your existing algorithm: 50 lines, 10 lines overlap).

If you already have this function, paste your own body into `fixed_size_chunks`; it only has
to return (start_line, end_line) pairs (1-based, inclusive). Everything else is handled for you.
"""
from __future__ import annotations

from typing import List

from .common import LineIndex, RawChunk, split_range
from .config import ChunkConfig


def fixed_size_chunks(lines: List[str], cfg: ChunkConfig) -> List[RawChunk]:
    idx = LineIndex(lines, cfg.chars_per_token)
    size, overlap = cfg.fallback_chunk_lines, cfg.fallback_overlap_lines
    step = max(1, size - overlap)
    out: List[RawChunk] = []
    n, i = len(lines), 0
    while i < n:
        start, end = i + 1, min(i + size, n)
        if not idx.is_blank(start, end):
            # a 50-line window can still be huge (long lines) -> keep it under the token limit
            for a, b in split_range(idx, start, end, cfg.hard_limit_tokens):
                out.append(RawChunk(a, b, "fixed_size"))
        if end >= n:
            break
        i += step
    return out
