"""Transcript and golden-file loaders.

Kept thin on purpose: a transcript is just UTF-8 text. The loader normalizes
line endings to ``\n`` so character offsets in a ``source_span`` mean the same
thing across platforms (CRLF on Windows checkouts would otherwise shift every
offset by 1 per line).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


class TranscriptLoadError(ValueError):
    pass


def load_transcript(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        raise TranscriptLoadError(f"transcript not found: {p}")
    if p.is_dir():
        raise TranscriptLoadError(f"transcript path is a directory: {p}")
    raw = p.read_bytes()
    if not raw:
        raise TranscriptLoadError(f"transcript is empty: {p}")
    text = raw.decode("utf-8")
    # Normalize CRLF / CR -> LF so source_span offsets are portable.
    return text.replace("\r\n", "\n").replace("\r", "\n")


def load_golden(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise TranscriptLoadError(f"golden file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))
