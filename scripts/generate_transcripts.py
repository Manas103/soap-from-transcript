"""Generate synthetic pharmacist-call-center transcripts + golden SOAP notes.

Why this script exists
----------------------
I cannot use real PHI. To make the eval harness reproducible and HIPAA-safe,
the transcripts are generated from a seeded random combination of templated
fragments (med adherence, side-effect reports, refill issues, vitals
self-reports). Every patient name, drug, dose, lab value, and phone number
in the eval set is synthetic.

Running this with the same seed produces the same files. Bumping the seed
or the fragment lists regenerates a new corpus.

Usage:
    python scripts/generate_transcripts.py --count 25 --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


# ---- raw fragments -------------------------------------------------------

PATIENT_NAMES = [
    "Mr. Alvarez", "Ms. Bennett", "Mr. Cho", "Ms. Devi", "Mr. Ewing",
    "Ms. Fontaine", "Mr. Gupta", "Ms. Hoang", "Mr. Iqbal", "Ms. Jensen",
]

PHARMACIST_NAMES = [
    "Pharmacist Lee", "Pharmacist Singh", "Pharmacist Okafor", "Pharmacist Reyes",
]

DRUG_PAIRS = [
    ("metformin", "500 mg twice daily"),
    ("lisinopril", "10 mg once daily"),
    ("atorvastatin", "40 mg at bedtime"),
    ("amlodipine", "5 mg once daily"),
    ("levothyroxine", "75 mcg once daily"),
    ("warfarin", "5 mg once daily"),
    ("apixaban", "5 mg twice daily"),
    ("sertraline", "50 mg once daily"),
    ("albuterol inhaler", "two puffs every 4 hours as needed"),
    ("insulin glargine", "20 units at bedtime"),
]

ADHERENCE_REPORTS = [
    "I missed my dose twice last week.",
    "I haven't picked up my refill yet.",
    "I take it most days but I forget on the weekends.",
    "I stopped taking it because I felt better.",
    "I cut the pill in half so it would last longer.",
]

SIDE_EFFECTS = [
    "I've been getting some dizziness in the mornings.",
    "It gives me an upset stomach if I take it without food.",
    "I've had a dry cough that won't go away.",
    "I notice some swelling in my ankles by evening.",
    "I feel really tired the day after I take it.",
]

PATIENT_VITAL_REPORTS = [
    ("blood pressure", "my home reading was 152 over 94 this morning"),
    ("blood sugar", "my fasting sugar was 178 yesterday"),
    ("heart rate", "my watch said my pulse was 102 last night"),
    ("weight", "I'm up about 6 pounds since last month"),
]

CLINIC_VITAL_REPORTS = [
    "Our last in-clinic reading on you was 138 over 86, measured two weeks ago.",
    "The lab result we have on file shows your A1C at 7.8 from last month.",
    "Your most recent recorded LDL was 142, that's from the lab in March.",
]

CARE_GAPS = [
    "I see you haven't done your annual diabetic eye exam yet this year.",
    "Your prescriber wants to schedule a follow-up A1C in eight weeks.",
    "We should get you in for a kidney function panel before the next refill.",
    "Based on your history I'd like to recommend the pneumococcal vaccine.",
]

PLAN_ACTIONS = [
    "I'll send a note to your prescriber about reducing the dose.",
    "Let's switch you to taking it with breakfast instead of on an empty stomach.",
    "I'm going to set you up for a follow-up call in two weeks.",
    "I'll fax a prior-auth request to your insurance today.",
    "Please bring your home BP cuff readings to the next appointment.",
]

ESCALATIONS = [
    "If the chest tightness comes back, call 911 -- don't wait.",
    "If you see any blood when you cough, please go to the ER right away.",
]


# ---- generation ----------------------------------------------------------


@dataclass
class Scenario:
    name: str
    transcript: str
    golden_phrases: Dict[str, List[str]]
    note_json: Dict[str, object]


def _find_span(transcript: str, quote: str) -> Dict[str, object]:
    start = transcript.index(quote)
    return {"start": start, "end": start + len(quote), "quote": quote}


def _make_scenario(rng: random.Random, idx: int) -> Scenario:
    patient = rng.choice(PATIENT_NAMES)
    pharmacist = rng.choice(PHARMACIST_NAMES)
    drug, dose = rng.choice(DRUG_PAIRS)
    adherence = rng.choice(ADHERENCE_REPORTS)
    side_effect = rng.choice(SIDE_EFFECTS)
    vital_label, vital_quote = rng.choice(PATIENT_VITAL_REPORTS)
    clinic_vital = rng.choice(CLINIC_VITAL_REPORTS)
    care_gap = rng.choice(CARE_GAPS)
    plan_action = rng.choice(PLAN_ACTIONS)
    include_escalation = rng.random() < 0.3
    escalation = rng.choice(ESCALATIONS) if include_escalation else None

    lines = [
        f"{pharmacist}: Hi {patient}, this is {pharmacist} calling from the care team.",
        f"{patient}: Thanks for calling.",
        f"{pharmacist}: I wanted to check in on your {drug} -- you're prescribed {dose}.",
        f"{patient}: {adherence}",
        f"{patient}: {side_effect}",
        f"{patient}: Also, {vital_quote}.",
        f"{pharmacist}: Thanks for sharing that. {clinic_vital}",
        f"{pharmacist}: {care_gap}",
        f"{pharmacist}: Here's what we'll do: {plan_action}",
    ]
    if escalation:
        lines.append(f"{pharmacist}: One more thing -- {escalation}")
    lines.append(f"{patient}: Okay, that works for me.")

    transcript = "\n".join(lines) + "\n"

    # Build the golden note. The skeptical-prompt expectation: patient
    # self-reported vital stays in subjective; only the clinic_vital is
    # objective.
    note = {
        "subjective": [
            {
                "text": f"patient reports {adherence.lower().rstrip('.')}",
                "kind": "adherence",
                "source_span": _find_span(transcript, adherence),
            },
            {
                "text": f"patient reports {side_effect.lower().rstrip('.')}",
                "kind": "side_effect",
                "source_span": _find_span(transcript, side_effect),
            },
            {
                "text": f"patient self-reports {vital_label} {vital_quote}",
                "kind": "symptom",
                "source_span": _find_span(transcript, vital_quote),
            },
        ],
        "objective": [
            {
                "text": f"prescribed {drug} {dose}",
                "kind": "medication",
                "source_span": _find_span(transcript, f"{drug} -- you're prescribed {dose}"),
            },
            {
                "text": clinic_vital.split(".")[0],
                "kind": "vital" if "blood pressure" in clinic_vital.lower() or "heart" in clinic_vital.lower() else "lab_value",
                "source_span": _find_span(transcript, clinic_vital),
            },
        ],
        "assessment": [
            {
                "text": f"care gap: {care_gap.lower()}",
                "kind": "risk",
                "source_span": _find_span(transcript, care_gap),
            },
        ],
        "plan": [
            {
                "text": plan_action,
                "kind": "recommendation",
                "source_span": _find_span(transcript, plan_action),
            },
        ],
    }
    if escalation:
        note["plan"].append(
            {
                "text": f"escalation guidance: {escalation}",
                "kind": "escalation",
                "source_span": _find_span(transcript, escalation),
            }
        )

    golden_phrases = {
        "subjective": [adherence, side_effect, vital_quote],
        "objective": [drug, dose, clinic_vital.split(".")[0]],
        "assessment": [care_gap],
        "plan": [plan_action] + ([escalation] if escalation else []),
    }

    return Scenario(
        name=f"call_{idx:03d}",
        transcript=transcript,
        golden_phrases=golden_phrases,
        note_json=note,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="eval")
    args = p.parse_args()

    out = Path(args.out)
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    (out / "golden").mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    for i in range(args.count):
        sc = _make_scenario(rng, i)
        (out / "transcripts" / f"{sc.name}.txt").write_text(sc.transcript, encoding="utf-8")
        (out / "golden" / f"{sc.name}.json").write_text(
            json.dumps({"phrases": sc.golden_phrases, "note": sc.note_json}, indent=2),
            encoding="utf-8",
        )
    print(f"wrote {args.count} transcripts + goldens under {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
