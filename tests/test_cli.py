"""CLI argument parsing and dry-run behavior."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from soap_from_transcript.cli import build_parser, main
from soap_from_transcript.transcript_io import TranscriptLoadError, load_transcript


def test_parser_requires_transcript():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_parser_defaults():
    parser = build_parser()
    args = parser.parse_args(["--transcript", "x.txt"])
    assert args.prompt_variant == "skeptical"
    assert args.model.startswith("claude-3-5-sonnet")
    assert args.max_tokens == 4096
    assert args.dry_run is False


def test_dry_run_prints_tool_schema(capsys):
    rc = main(["--transcript", "anything", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["name"] == "record_soap_note"


def test_load_transcript_missing_path(tmp_path):
    with pytest.raises(TranscriptLoadError):
        load_transcript(tmp_path / "nope.txt")


def test_load_transcript_normalizes_crlf(tmp_path):
    p = tmp_path / "t.txt"
    p.write_bytes(b"line1\r\nline2\r\nline3")
    text = load_transcript(p)
    assert "\r" not in text
    assert text.count("\n") == 2


def test_load_transcript_rejects_empty(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_bytes(b"")
    with pytest.raises(TranscriptLoadError):
        load_transcript(p)


def test_load_transcript_rejects_directory(tmp_path):
    with pytest.raises(TranscriptLoadError):
        load_transcript(tmp_path)
