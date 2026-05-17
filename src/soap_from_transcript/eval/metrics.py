"""Deterministic metrics for the eval harness.

These are intentionally simple, auditable scorers rather than LLM-judged
opaque ones. Keeping the rubric deterministic means a CI run produces the
same numbers every time -- which is the whole point of a regression harness.

Hallucination detection is heuristic, not perfect: we flag an objective fact
as ``hallucinated`` if it asserts a numeric value and there's no
clinician-side measurement keyword (``measured``, ``reading``, ``lab``,
``result``, ``checked``, ``recorded``, ``vitals``) within a window of the
matched span. The baseline prompt produces objective entries from
patient-self-report; the skeptical prompt is supposed to push those into
``subjective``. The A/B delta should show fewer hallucinated entries under
``skeptical``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from soap_from_transcript.faithfulness import faithfulness_score
from soap_from_transcript.schema import SoapFact, SoapNote


MEASUREMENT_KEYWORDS = (
    "measured",
    "lab result",
    "in-clinic",
    "recorded",
    "checked in clinic",
    "on file",
    "today's measured",
    "from the lab",
    "vitals were",
    "clinic reading",
)

_NUMERIC = re.compile(r"\d")


def _golden_section_for(text: str, golden: Dict[str, List[str]]) -> str | None:
    """Find which golden section a fact text belongs to.

    The golden file stores per-section lists of short phrases. A fact is
    considered to be the correct section if any phrase appears as a
    case-insensitive substring of the fact text *or* the fact text appears
    inside the phrase.
    """
    text_l = text.lower()
    for section, phrases in golden.items():
        for phrase in phrases:
            p = phrase.lower()
            if p in text_l or text_l in p:
                return section
    return None


def section_attribution_accuracy(
    note: SoapNote, golden: Dict[str, List[str]]
) -> float:
    """Fraction of facts that landed in the section the golden file expects.

    Facts whose text doesn't match any golden phrase are skipped (we can't
    score what we don't have a label for). If no fact matches, returns 0.0
    rather than NaN.
    """
    matched = 0
    correct = 0
    for section_name in ("subjective", "objective", "assessment", "plan"):
        section: List[SoapFact] = getattr(note, section_name)
        for fact in section:
            golden_section = _golden_section_for(fact.text, golden)
            if golden_section is None:
                continue
            matched += 1
            if golden_section == section_name:
                correct += 1
    if matched == 0:
        return 0.0
    return correct / matched


def _has_measurement_context(transcript: str, fact: SoapFact) -> bool:
    """Look for a measurement keyword on the same transcript line as the span.

    Using a character window that crosses line boundaries leaks context from
    a clinician's adjacent line ("The lab result on file is...") into the
    check for a patient's self-report line ("my BP was 180 over 110"), which
    is exactly what the eval is supposed to catch. Constraining the check to
    the line containing the span fixes that.
    """
    span = fact.source_span
    # Find the line containing the span by walking outward to the nearest \n.
    lo = transcript.rfind("\n", 0, span.start) + 1
    hi_idx = transcript.find("\n", span.end)
    hi = hi_idx if hi_idx != -1 else len(transcript)
    line = transcript[lo:hi].lower()
    return any(kw in line for kw in MEASUREMENT_KEYWORDS)


def hallucinated_objective_count(transcript: str, note: SoapNote) -> int:
    """Count objective facts that look like fabricated numerics.

    A fact in ``objective`` is treated as suspect if (a) it is labeled as a
    vital or lab_value (medications/doses are numeric on purpose and the
    transcript names them explicitly, so they don't risk hallucination the
    same way), (b) the source quote contains a digit, and (c) there is no
    measurement keyword on the same line as the span.
    """
    bad = 0
    for fact in note.objective:
        if fact.kind not in ("vital", "lab_value"):
            continue
        if not _NUMERIC.search(fact.source_span.quote):
            continue
        if not _has_measurement_context(transcript, fact):
            bad += 1
    return bad


@dataclass(frozen=True)
class RubricResult:
    completeness: float
    faithfulness: float
    attribution: float
    sobriety: float  # 1.0 minus normalized hallucination rate
    total: float


def rubric_score(
    transcript: str,
    note: SoapNote,
    golden: Dict[str, List[str]],
) -> RubricResult:
    """Combine four sub-scores into a single 0..1 rubric total.

    Weighting: completeness 0.2, faithfulness 0.3, attribution 0.3, sobriety 0.2.
    These are the four axes that matter for a clinical-grade extractor:

    * completeness - did we capture roughly the right number of facts?
    * faithfulness - do source_spans verify?
    * attribution - did facts land in the right section?
    * sobriety - did we resist hallucinating objective numerics?
    """
    n_facts = len(note.all_facts())
    expected = sum(len(v) for v in golden.values())
    if expected == 0:
        completeness = 1.0 if n_facts == 0 else 0.0
    else:
        completeness = min(1.0, n_facts / expected)

    faith = faithfulness_score(transcript, note)
    attr = section_attribution_accuracy(note, golden)

    obj_count = max(1, len(note.objective))
    hallu = hallucinated_objective_count(transcript, note)
    sobriety = max(0.0, 1.0 - hallu / obj_count)

    total = (
        0.2 * completeness
        + 0.3 * faith
        + 0.3 * attr
        + 0.2 * sobriety
    )
    return RubricResult(
        completeness=completeness,
        faithfulness=faith,
        attribution=attr,
        sobriety=sobriety,
        total=total,
    )
