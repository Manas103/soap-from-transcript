"""Source-span verification."""

from __future__ import annotations

from soap_from_transcript.faithfulness import (
    faithfulness_score,
    verify_source_spans,
)
from soap_from_transcript.schema import SoapFact, SoapNote, SourceSpan


def _empty() -> dict:
    return {"subjective": [], "objective": [], "assessment": [], "plan": []}


def _note_with(span: SourceSpan, section: str = "subjective") -> SoapNote:
    fact = SoapFact(text="x", kind="symptom", source_span=span)
    kwargs = _empty()
    kwargs[section] = [fact]
    return SoapNote(**kwargs)


def test_verify_passes_on_matching_offsets():
    transcript = "patient says hello world"
    note = _note_with(SourceSpan(start=13, end=24, quote="hello world"))
    assert verify_source_spans(transcript, note) == []
    assert faithfulness_score(transcript, note) == 1.0


def test_verify_passes_when_quote_present_but_offsets_drift():
    transcript = "patient says hello world"
    # Offsets are wrong, but the quote substring still appears verbatim.
    note = _note_with(SourceSpan(start=0, end=11, quote="hello world"))
    assert verify_source_spans(transcript, note) == []


def test_verify_fails_when_quote_not_in_transcript():
    transcript = "patient says hello world"
    note = _note_with(SourceSpan(start=0, end=8, quote="goodbye!"))
    issues = verify_source_spans(transcript, note)
    assert len(issues) == 1
    assert issues[0].section == "subjective"


def test_faithfulness_score_partial():
    transcript = "patient says hello world"
    good = SoapFact(
        text="x",
        kind="symptom",
        source_span=SourceSpan(start=13, end=24, quote="hello world"),
    )
    bad = SoapFact(
        text="y",
        kind="symptom",
        source_span=SourceSpan(start=0, end=8, quote="goodbye!"),
    )
    note = SoapNote(subjective=[good, bad], objective=[], assessment=[], plan=[])
    assert faithfulness_score(transcript, note) == 0.5


def test_faithfulness_empty_note_is_vacuous_one():
    empty = SoapNote(subjective=[], objective=[], assessment=[], plan=[])
    assert faithfulness_score("anything", empty) == 1.0
