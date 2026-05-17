"""End-to-end eval runner over the generated eval/ corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from soap_from_transcript.eval.runner import (
    discover,
    hallucination_delta,
    render_markdown,
    run_offline,
)

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


@pytest.mark.skipif(not EVAL_DIR.exists(), reason="eval corpus not generated")
def test_discover_finds_corpus():
    records = discover(EVAL_DIR)
    assert len(records) >= 20, f"expected >=20 transcripts, found {len(records)}"


@pytest.mark.skipif(not EVAL_DIR.exists(), reason="eval corpus not generated")
def test_ab_delta_shows_baseline_worse_than_skeptical():
    records = discover(EVAL_DIR)
    rows = run_offline(records)
    base, skep = hallucination_delta(rows)
    # The baseline prompt promotes patient-reported numerics into objective;
    # the skeptical prompt keeps them in subjective. The delta should be
    # strictly positive across a corpus this size.
    assert base > skep, f"expected baseline > skeptical, got {base} vs {skep}"


@pytest.mark.skipif(not EVAL_DIR.exists(), reason="eval corpus not generated")
def test_render_markdown_includes_summary():
    records = discover(EVAL_DIR)
    rows = run_offline(records)
    md = render_markdown(rows)
    assert "A/B summary" in md
    assert "transcripts:" in md
    # The markdown table header should be present.
    assert "| transcript |" in md
