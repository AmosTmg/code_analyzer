"""Step 5 - chunk validation (size, boundaries, metadata, missing content)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from src.models import CodeChunk

from .config import ChunkConfig

REQUIRED_METADATA = ("chunk_id", "repository_id", "file_path", "language", "chunk_type",
                     "start_line", "end_line", "part_number", "total_parts")


@dataclass
class ValidationReport:
    issues: List[str] = field(default_factory=list)
    dropped: int = 0
    coverage: float = 1.0

    @property
    def ok(self) -> bool:
        return not self.issues


def validate_chunks(chunks: List[CodeChunk], lines: List[str], cfg: ChunkConfig) -> Tuple[List[CodeChunk], ValidationReport]:
    report = ValidationReport()
    valid: List[CodeChunk] = []
    seen_ids = set()
    n = len(lines)

    for c in chunks:
        if not c.content.strip():
            report.dropped += 1
            report.issues.append(f"{c.chunk_id}: empty chunk dropped")
            continue
        if not (1 <= c.start_line <= c.end_line <= n):
            report.dropped += 1
            report.issues.append(f"{c.chunk_id}: invalid line range {c.start_line}-{c.end_line} (file has {n} lines)")
            continue
        if c.content != "\n".join(lines[c.start_line - 1:c.end_line]):
            report.dropped += 1
            report.issues.append(f"{c.chunk_id}: content does not match source lines")
            continue
        missing = [k for k in REQUIRED_METADATA if c.metadata.get(k) is None]
        if missing:
            report.issues.append(f"{c.chunk_id}: missing metadata {missing}")
        if c.chunk_id in seen_ids:
            report.dropped += 1
            report.issues.append(f"{c.chunk_id}: duplicate chunk id dropped")
            continue
        if c.token_estimate > cfg.hard_limit_tokens:
            report.issues.append(f"{c.chunk_id}: {c.token_estimate} tokens exceeds limit {cfg.hard_limit_tokens}")
        seen_ids.add(c.chunk_id)
        valid.append(c)

    nonblank = {i for i, l in enumerate(lines, 1) if l.strip()}
    covered = set()
    for c in valid:
        covered.update(range(c.start_line, c.end_line + 1))
    report.coverage = len(nonblank & covered) / len(nonblank) if nonblank else 1.0
    if report.coverage < cfg.min_coverage:
        report.issues.append(f"coverage {report.coverage:.1%} below {cfg.min_coverage:.0%}: source content missing")
    return valid, report
