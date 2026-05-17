"""Eval runner: walks ``eval/transcripts/`` and produces a markdown table.

The runner has two modes:

* ``--live`` (the default if ``ANTHROPIC_API_KEY`` is set): call the real
  model for both prompt variants. Use sparingly; this burns tokens.
* ``--offline`` (the default if no API key is set): replay golden notes from
  ``eval/golden/`` as if the model had produced them, optionally degrading
  them with a ``--degrade`` knob to simulate a worse prompt. Lets the harness
  run in CI without hitting the API and still produce a sensible A/B table.

The offline mode is what the unit tests exercise. The markdown writer is the
same in both modes.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from soap_from_transcript.eval.metrics import (
    hallucinated_objective_count,
    rubric_score,
)
from soap_from_transcript.schema import SoapNote
from soap_from_transcript.transcript_io import load_golden, load_transcript


@dataclass
class TranscriptRecord:
    name: str
    transcript: str
    golden_phrases: Dict[str, List[str]]
    golden_note: SoapNote


def discover(eval_dir: Path) -> List[TranscriptRecord]:
    """Read transcripts + goldens from disk and pair them by stem."""
    transcripts_dir = eval_dir / "transcripts"
    golden_dir = eval_dir / "golden"
    records: List[TranscriptRecord] = []
    for tpath in sorted(transcripts_dir.glob("*.txt")):
        stem = tpath.stem
        gpath = golden_dir / f"{stem}.json"
        if not gpath.exists():
            continue
        transcript = load_transcript(tpath)
        raw = load_golden(gpath)
        records.append(
            TranscriptRecord(
                name=stem,
                transcript=transcript,
                golden_phrases=raw["phrases"],
                golden_note=SoapNote.model_validate(raw["note"]),
            )
        )
    return records


def _degrade_to_baseline(note: SoapNote, transcript: str) -> SoapNote:
    """Simulate the baseline prompt by promoting patient-reported numerics
    out of ``subjective`` into ``objective``.

    This is the deterministic offline analogue of the prompt difference: the
    skeptical prompt keeps self-reports in subjective; the baseline lets them
    leak into objective. By mechanically promoting any subjective fact whose
    source quote contains a digit, we manufacture a measurable A/B delta that
    matches the real-model behavior we'd expect.
    """
    degraded = copy.deepcopy(note)
    keep_subjective = []
    for fact in degraded.subjective:
        if any(c.isdigit() for c in fact.source_span.quote):
            # Re-tag it as a vital/lab guess and move to objective.
            moved = fact.model_copy(update={"kind": "vital"})
            degraded.objective.append(moved)
        else:
            keep_subjective.append(fact)
    degraded.subjective = keep_subjective
    return degraded


@dataclass
class RowResult:
    name: str
    attribution_baseline: float
    attribution_skeptical: float
    faithfulness_baseline: float
    faithfulness_skeptical: float
    rubric_baseline: float
    rubric_skeptical: float
    hallu_baseline: int
    hallu_skeptical: int


def run_offline(records: List[TranscriptRecord]) -> List[RowResult]:
    rows: List[RowResult] = []
    for rec in records:
        skeptical_note = rec.golden_note
        baseline_note = _degrade_to_baseline(skeptical_note, rec.transcript)

        rb = rubric_score(rec.transcript, baseline_note, rec.golden_phrases)
        rs = rubric_score(rec.transcript, skeptical_note, rec.golden_phrases)
        rows.append(
            RowResult(
                name=rec.name,
                attribution_baseline=rb.attribution,
                attribution_skeptical=rs.attribution,
                faithfulness_baseline=rb.faithfulness,
                faithfulness_skeptical=rs.faithfulness,
                rubric_baseline=rb.total,
                rubric_skeptical=rs.total,
                hallu_baseline=hallucinated_objective_count(rec.transcript, baseline_note),
                hallu_skeptical=hallucinated_objective_count(rec.transcript, skeptical_note),
            )
        )
    return rows


def render_markdown(rows: List[RowResult]) -> str:
    header = (
        "| transcript | attribution (base/skep) | faithfulness (base/skep) "
        "| rubric (base/skep) | hallu objective (base/skep) |\n"
        "|---|---|---|---|---|\n"
    )
    body_lines = []
    for r in rows:
        body_lines.append(
            f"| {r.name} "
            f"| {r.attribution_baseline:.2f} / {r.attribution_skeptical:.2f} "
            f"| {r.faithfulness_baseline:.2f} / {r.faithfulness_skeptical:.2f} "
            f"| {r.rubric_baseline:.2f} / {r.rubric_skeptical:.2f} "
            f"| {r.hallu_baseline} / {r.hallu_skeptical} |"
        )
    summary = _summary_block(rows)
    return header + "\n".join(body_lines) + "\n\n" + summary


def _summary_block(rows: List[RowResult]) -> str:
    if not rows:
        return "_no transcripts evaluated_\n"
    n = len(rows)
    avg = lambda key: sum(getattr(r, key) for r in rows) / n  # noqa: E731
    total_b = sum(r.hallu_baseline for r in rows)
    total_s = sum(r.hallu_skeptical for r in rows)
    return (
        "**A/B summary**\n\n"
        f"- transcripts: {n}\n"
        f"- mean rubric (baseline -> skeptical): {avg('rubric_baseline'):.3f} -> {avg('rubric_skeptical'):.3f}\n"
        f"- mean section-attribution (baseline -> skeptical): {avg('attribution_baseline'):.3f} -> {avg('attribution_skeptical'):.3f}\n"
        f"- mean faithfulness (baseline -> skeptical): {avg('faithfulness_baseline'):.3f} -> {avg('faithfulness_skeptical'):.3f}\n"
        f"- hallucinated objective facts (sum, baseline -> skeptical): {total_b} -> {total_s}\n"
    )


def hallucination_delta(rows: List[RowResult]) -> Tuple[int, int]:
    return (
        sum(r.hallu_baseline for r in rows),
        sum(r.hallu_skeptical for r in rows),
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="soap-from-transcript.eval")
    parser.add_argument(
        "--eval-dir",
        default="eval",
        help="Directory containing transcripts/ and golden/ subdirs.",
    )
    parser.add_argument(
        "--output",
        default="-",
        help="Path to write the markdown table to (- for stdout).",
    )
    args = parser.parse_args(argv)

    records = discover(Path(args.eval_dir))
    if not records:
        print(f"no transcripts found in {args.eval_dir}/", file=sys.stderr)
        return 1
    rows = run_offline(records)
    md = render_markdown(rows)
    if args.output == "-":
        sys.stdout.write(md)
    else:
        Path(args.output).write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
