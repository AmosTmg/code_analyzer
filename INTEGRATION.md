# Structural chunking integration

The structural chunker is part of this application under `src/chunking`; it does not
need to be copied from a separate package.

The repository ingestion pipeline in `app.py` passes scanned `SourceFile` objects to
`chunk_repository`. Each resulting `CodeChunk` retains the analyzer's existing fields
and also carries structural metadata such as symbol names, chunk type, repository ID,
and source line ranges. The retriever indexes `CodeChunk.embedding_text()` so searches
can match this context, and generated answers receive the symbol and signature metadata
as untrusted code evidence.

Tree-sitter grammars are listed in `requirements.txt`. If a grammar is unavailable,
the chunker falls back to overlapping line-based chunks. The fallback's line count and
overlap use the existing `chunk_size` and `overlap` settings; structural chunk sizes
are controlled by `ChunkConfig`.

Run the analyzer and chunker tests from this directory:

```powershell
python -m pytest -q
```
