"""Pydantic models for the four-section SOAP output.

Every fact carries a ``source_span`` that points back to a substring of the
transcript. The point is to let a downstream auditor (or a human reviewer)
verify that no fact was fabricated without having to re-run the model.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator


FactKind = Literal[
    "symptom",
    "adherence",
    "side_effect",
    "vital",
    "lab_value",
    "medication",
    "dose",
    "frequency",
    "missed_dose",
    "risk",
    "mrp",  # medication-related problem
    "recommendation",
    "follow_up",
    "education",
    "escalation",
    "other",
]


class SoapValidationError(ValueError):
    """Raised when the model output cannot be coerced into a valid SoapNote.

    The extractor retries once on this exception and then re-raises.
    """


class SourceSpan(BaseModel):
    """Pointer back to a substring of the transcript.

    ``start`` and ``end`` are character offsets, half-open: ``transcript[start:end]``
    should produce the verbatim quote the fact was lifted from.
    """

    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)
    quote: str = Field(..., min_length=1)

    @field_validator("end")
    @classmethod
    def _end_after_start(cls, v: int, info) -> int:
        start = info.data.get("start")
        if start is not None and v <= start:
            raise ValueError("source_span.end must be greater than start")
        return v


class SoapFact(BaseModel):
    """One atomic clinical fact, tagged with the section it belongs to."""

    text: str = Field(..., min_length=1)
    kind: FactKind
    source_span: SourceSpan


class SoapNote(BaseModel):
    """The four-section structured SOAP note.

    All four sections are required keys in the model payload (even if the
    list is empty for that section). The strictness is intentional: if the
    model omits ``plan`` entirely we want the validator to reject the call,
    not silently fill an empty list -- otherwise a downstream reader can't
    distinguish "model thought through this section and had nothing to add"
    from "model forgot the section existed."
    """

    subjective: List[SoapFact]
    objective: List[SoapFact]
    assessment: List[SoapFact]
    plan: List[SoapFact]

    def all_facts(self) -> List[SoapFact]:
        return [
            *self.subjective,
            *self.objective,
            *self.assessment,
            *self.plan,
        ]
