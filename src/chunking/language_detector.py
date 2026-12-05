"""Step 1 - file/language detection (extension first, content as a fallback)."""
from __future__ import annotations

import os
import re
from typing import Optional

EXTENSION_MAP = {
    ".py": "python", ".pyw": "python",
    ".java": "java",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".tsx": "tsx",
    ".html": "html", ".htm": "html",
    ".css": "css",
    ".scss": "scss", ".sass": "scss", ".less": "less",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".go": "go", ".rs": "rust",
    ".md": "markdown", ".markdown": "markdown", ".rst": "text", ".txt": "text",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".xml": "xml",
    ".ini": "ini", ".cfg": "ini", ".sql": "sql",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".rb": "ruby", ".php": "php", ".cs": "csharp", ".kt": "kotlin", ".swift": "swift",
    ".vue": "vue", ".svelte": "svelte",
}

FILENAME_MAP = {"dockerfile": "dockerfile", "makefile": "makefile", "readme": "markdown"}

_SHEBANGS = (("python", "python"), ("node", "javascript"), ("bash", "shell"), ("sh", "shell"))


def detect_language(file_path: str, content: Optional[str] = None) -> Optional[str]:
    """Return a language label, or None when unknown."""
    name = os.path.basename(file_path).lower()
    ext = os.path.splitext(name)[1]
    if ext in EXTENSION_MAP:
        return EXTENSION_MAP[ext]
    if name in FILENAME_MAP:
        return FILENAME_MAP[name]
    if content:
        head = content.lstrip()[:300]
        first = head.split("\n", 1)[0]
        if first.startswith("#!"):
            for needle, lang in _SHEBANGS:
                if re.search(rf"\b{needle}[0-9.]*\b", first):
                    return lang
        if re.match(r"(?is)<!doctype html|<html", head):
            return "html"
    return None


def looks_binary(raw: bytes) -> bool:
    return b"\x00" in raw[:8192]
