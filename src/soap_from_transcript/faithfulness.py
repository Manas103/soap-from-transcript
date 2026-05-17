"""Faithfulness helpers.

A ``SoapNote`` is *faithful* if every fact's ``source_span`` actually points
to text that exists in the transcript. The model is free to paraphrase the
``text`` field, but the span must check out -- that's the audit anchor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from soap_from_transcript.schema import SoapFact, SoapNote


@dataclass(frozen=True)
class FaithfulnessIssue:
    section: str
    fact_text: str
    reason: str


def _span_matches(transcript: str, fact: SoapFact) -> bool:
    span = fact.source_span
    if span.end > len(transcript):
        return False
    sliced = transcript[span.start : span.end]
    if sliced == span.quote:
        return True
    # Models sometimes drift offsets by a small amount but still quote a real
    # substring. Accept that as faithful, but only if the quote is actually in
    # the transcript verbatim (case-sensitive).
    return span.quote in transcript


def verify_source_spans(
    transcript: str, note: SoapNote
) -> List[FaithfulnessIssue]:
    """Return a list of faithfulness issues; empty list means the note is clean."""
    issues: List[FaithfulnessIssue] = []
    for section_name in ("subjective", "objective", "assessment", "plan"):
        section: List[SoapFact] = getattr(note, section_name)
        for fact in section:
            if not _span_matches(transcript, fact):
                issues.append(
                    FaithfulnessIssue(
                        section=section_name,
                        fact_text=fact.text,
                        reason=(
                            f"source_span (start={fact.source_span.start}, "
                            f"end={fact.source_span.end}) does not match transcript"
                        ),
                    )
                )
    return issues


def faithfulness_score(transcript: str, note: SoapNote) -> float:
    """Fraction of facts whose source_span is verifiable.

    A note with zero facts is defined as score 1.0 (vacuously faithful) so
    that empty-section transcripts don't poison the eval average.
    """
    facts = note.all_facts()
    if not facts:
        return 1.0
    issues = verify_source_spans(transcript, note)
    bad = len(issues)
    return (len(facts) - bad) / len(facts)
