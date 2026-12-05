"""Step 4 - metadata generation: turns RawChunk (line ranges + labels) into CodeChunk objects."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.models import CodeChunk

from .common import LineIndex, RawChunk


@dataclass
class FileContext:
    file_path: str
    language: str
    repository_id: str
    lines: List[str]
    idx: LineIndex


def make_chunk_id(repository_id: str, file_path: str, start: int, end: int) -> str:
    return f"{repository_id}:{file_path}:{start}-{end}"


def build_chunks(raws: List[RawChunk], ctx: FileContext, strategy: str) -> List[CodeChunk]:
    chunks: List[CodeChunk] = []
    for r in raws:
        start, end = max(1, r.start_line), min(len(ctx.lines), r.end_line)
        while start < end and not ctx.lines[start - 1].strip():      # trim blank edges
            start += 1
        while end > start and not ctx.lines[end - 1].strip():
            end -= 1
        content = ctx.idx.text(start, end)
        metadata = {
            "chunk_id": make_chunk_id(ctx.repository_id, ctx.file_path, start, end),
            "repository_id": ctx.repository_id,
            "file_path": ctx.file_path,
            "language": ctx.language,
            "chunk_type": r.chunk_type,
            "symbol_name": r.symbol_name,
            "class_name": r.class_name,
            "parent_symbol": r.parent_symbol,
            "signature": r.signature,
            "start_line": start,
            "end_line": end,
            "part_number": r.part_number,
            "total_parts": r.total_parts,
            "is_partial": r.is_partial,
            "chunk_strategy": strategy,
            "token_estimate": ctx.idx.tokens(start, end),
        }
        metadata.update({k: v for k, v in r.extra.items()})
        chunks.append(
            CodeChunk(
                chunk_id=metadata["chunk_id"],
                file_path=ctx.file_path,
                start_line=start,
                end_line=end,
                content=content,
                language=ctx.language,
                metadata=metadata,
            )
        )
    return chunks
