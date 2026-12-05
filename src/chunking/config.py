from dataclasses import dataclass


@dataclass
class ChunkConfig:
    # Size limits (estimated tokens; tokens ~= characters / chars_per_token)
    max_chunk_tokens: int = 500        # target upper bound for one chunk
    min_chunk_tokens: int = 40         # tiny HTML/CSS/doc chunks below this get merged with neighbours
    hard_limit_factor: float = 1.5     # validator warns above max_chunk_tokens * factor
    chars_per_token: float = 3.5       # code averages ~3-4 chars/token

    # Your existing fixed-size fallback (these are LINES, not tokens)
    fallback_chunk_lines: int = 50
    fallback_overlap_lines: int = 10

    # Safety limits
    max_file_bytes: int = 1_000_000    # larger files are skipped
    max_line_length: int = 2000        # longer lines => minified/generated file => skipped

    # Validation
    min_coverage: float = 0.98         # below this the file is re-chunked with the fallback

    @property
    def hard_limit_tokens(self) -> int:
        return int(self.max_chunk_tokens * self.hard_limit_factor)
