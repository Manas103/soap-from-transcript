"""Eval rubric scoring."""

from __future__ import annotations

from soap_from_transcript.eval.metrics import (
    hallucinated_objective_count,
    rubric_score,
    section_attribution_accuracy,
)
from soap_from_transcript.schema import SoapFact, SoapNote, SourceSpan


def _fact(text: str, kind: str, quote: str, start: int) -> SoapFact:
    return SoapFact(
        text=text,
        kind=kind,
        source_span=SourceSpan(start=start, end=start + len(quote), quote=quote),
    )


def _note(**sections) -> SoapNote:
    base = {"subjective": [], "objective": [], "assessment": [], "plan": []}
    base.update(sections)
    return SoapNote(**base)


def test_attribution_accuracy_when_all_correct():
    note = _note(
        subjective=[_fact("dizziness", "symptom", "dizziness", 0)],
        plan=[_fact("follow up in two weeks", "follow_up", "follow up in two weeks", 100)],
    )
    golden = {
        "subjective": ["dizziness"],
        "objective": [],
        "assessment": [],
        "plan": ["follow up in two weeks"],
    }
    assert section_attribution_accuracy(note, golden) == 1.0


def test_attribution_accuracy_when_misplaced():
    # "dizziness" landed in objective instead of subjective.
    note = _note(
        objective=[_fact("dizziness", "vital", "dizziness", 0)],
    )
    golden = {"subjective": ["dizziness"], "objective": [], "assessment": [], "plan": []}
    assert section_attribution_accuracy(note, golden) == 0.0


def test_attribution_accuracy_returns_zero_when_no_matches():
    note = _note(subjective=[_fact("unrelated text", "symptom", "unrelated", 0)])
    golden = {"subjective": ["something else"], "objective": [], "assessment": [], "plan": []}
    assert section_attribution_accuracy(note, golden) == 0.0


def test_hallucinated_objective_flagged_without_measurement_keyword():
    transcript = "Patient said my BP was 180 over 110 yesterday"
    note = _note(
        objective=[
            _fact("BP 180/110", "vital", "my BP was 180 over 110 yesterday", 13),
        ]
    )
    assert hallucinated_objective_count(transcript, note) == 1


def test_objective_not_flagged_with_measurement_keyword():
    transcript = "Today's measured BP was 138 over 86 in clinic."
    # Span position chosen so the keyword "measured" is in the window.
    note = _note(
        objective=[
            _fact("BP 138/86", "vital", "138 over 86", 24),
        ]
    )
    assert hallucinated_objective_count(transcript, note) == 0


def test_objective_not_flagged_when_no_numerics_in_quote():
    transcript = "Patient is on metformin daily."
    note = _note(
        objective=[
            _fact("metformin", "medication", "metformin", 14),
        ]
    )
    assert hallucinated_objective_count(transcript, note) == 0


def test_rubric_score_axes_in_range():
    transcript = "Patient reports dizziness. The measured BP was 138 over 86."
    note = _note(
        subjective=[_fact("dizziness", "symptom", "dizziness", 16)],
        objective=[_fact("BP 138/86", "vital", "138 over 86", 47)],
    )
    golden = {
        "subjective": ["dizziness"],
        "objective": ["BP 138/86"],
        "assessment": [],
        "plan": [],
    }
    r = rubric_score(transcript, note, golden)
    for v in (r.completeness, r.faithfulness, r.attribution, r.sobriety, r.total):
        assert 0.0 <= v <= 1.0
    assert r.faithfulness == 1.0
    assert r.attribution == 1.0
    assert r.sobriety == 1.0
