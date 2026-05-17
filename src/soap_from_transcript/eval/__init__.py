"""Eval harness for SOAP extraction.

Exposed pieces:

* :func:`section_attribution_accuracy` - how many golden facts ended up in
  the right section.
* :func:`rubric_score` - a deterministic four-axis rubric score (0..1) we use
  in place of an LLM-as-judge when an API key is unavailable. The CLI version
  of the eval can optionally call out to a judge model; the deterministic
  scorer is what unit tests pin against.
* :func:`hallucinated_objective_count` - the metric the A/B prompt comparison
  is built around: how many objective facts have no measurement event in
  the transcript.
"""

from soap_from_transcript.eval.metrics import (
    section_attribution_accuracy,
    rubric_score,
    hallucinated_objective_count,
)

__all__ = [
    "section_attribution_accuracy",
    "rubric_score",
    "hallucinated_objective_count",
]
