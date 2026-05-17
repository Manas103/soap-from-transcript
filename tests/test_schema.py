"""Pydantic schema invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from soap_from_transcript.schema import (
    SoapFact,
    SoapNote,
    SourceSpan,
)


def test_source_span_rejects_end_le_start():
    with pytest.raises(ValidationError):
        SourceSpan(start=10, end=10, quote="x")
    with pytest.raises(ValidationError):
        SourceSpan(start=10, end=5, quote="x")


def test_source_span_requires_quote():
    with pytest.raises(ValidationError):
        SourceSpan(start=0, end=3, quote="")


def test_soap_fact_rejects_unknown_kind():
    with pytest.raises(ValidationError):
        SoapFact(
            text="hello",
            kind="not-a-real-kind",  # type: ignore[arg-type]
            source_span=SourceSpan(start=0, end=5, quote="hello"),
        )


def test_soap_note_requires_all_four_sections():
    # Missing a section is a hard validation error -- that's how the
    # extractor's retry path gets armed when the model forgets a key.
    with pytest.raises(ValidationError):
        SoapNote.model_validate(  # type: ignore[arg-type]
            {"subjective": [], "objective": [], "assessment": []}
        )


def test_soap_note_accepts_empty_sections_when_all_present():
    note = SoapNote(subjective=[], objective=[], assessment=[], plan=[])
    assert note.all_facts() == []


def test_soap_note_all_facts_returns_union():
    span = SourceSpan(start=0, end=3, quote="hi.")
    f1 = SoapFact(text="a", kind="symptom", source_span=span)
    f2 = SoapFact(text="b", kind="medication", source_span=span)
    note = SoapNote(subjective=[f1], objective=[f2], assessment=[], plan=[])
    assert len(note.all_facts()) == 2
