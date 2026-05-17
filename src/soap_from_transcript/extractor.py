"""The extractor: transcript -> SoapNote via Anthropic tool-use.

Design choices worth flagging:

* Tool-use rather than JSON mode. Tool-use forces the schema at the API layer
  (the provider rejects calls that don't conform to ``input_schema``), while
  JSON mode is best-effort -- the model is encouraged to emit JSON, not
  required to emit JSON matching a specific shape. For a clinical pipeline
  the difference matters.
* Exactly-one retry on validation failure. Retrying forever turns a transient
  schema drift into an unbounded bill; raising on the first failure throws
  away a usually-recoverable response. One retry, then a typed exception.
* The provider client is injected. Tests pass a fake; production passes a
  real ``anthropic.Anthropic``. No environment variables read inside the
  extractor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Protocol

from pydantic import ValidationError

from soap_from_transcript.prompts import get_system_prompt
from soap_from_transcript.schema import SoapNote, SoapValidationError


TOOL_NAME = "record_soap_note"


def _fact_item_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Paraphrased or quoted statement of the clinical fact.",
            },
            "kind": {
                "type": "string",
                "enum": [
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
                    "mrp",
                    "recommendation",
                    "follow_up",
                    "education",
                    "escalation",
                    "other",
                ],
            },
            "source_span": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer", "minimum": 0},
                    "end": {"type": "integer", "minimum": 1},
                    "quote": {"type": "string", "minLength": 1},
                },
                "required": ["start", "end", "quote"],
            },
        },
        "required": ["text", "kind", "source_span"],
    }


def build_tool_schema() -> Dict[str, Any]:
    """The Anthropic tool spec for record_soap_note.

    Kept as a free function so tests can assert its shape without spinning up
    the extractor.
    """
    fact_array = {
        "type": "array",
        "items": _fact_item_schema(),
    }
    return {
        "name": TOOL_NAME,
        "description": (
            "Record the four-section SOAP note extracted from the transcript. "
            "Every fact must include a source_span pointing back to the transcript."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subjective": fact_array,
                "objective": fact_array,
                "assessment": fact_array,
                "plan": fact_array,
            },
            "required": ["subjective", "objective", "assessment", "plan"],
        },
    }


class AnthropicLike(Protocol):
    """Subset of the anthropic SDK the extractor actually needs."""

    @property
    def messages(self) -> Any:  # pragma: no cover - structural typing
        ...


@dataclass
class ExtractorConfig:
    model: str = "claude-3-5-sonnet-20241022"
    max_tokens: int = 4096
    prompt_variant: str = "baseline"


class SoapExtractor:
    """Calls the model, parses the tool-use response, validates with Pydantic."""

    def __init__(self, client: AnthropicLike, config: ExtractorConfig | None = None) -> None:
        self.client = client
        self.config = config or ExtractorConfig()
        self._tool = build_tool_schema()

    # ----- public API -----------------------------------------------------

    def extract(self, transcript: str) -> SoapNote:
        if not transcript.strip():
            raise SoapValidationError("transcript is empty")

        system = get_system_prompt(self.config.prompt_variant)

        first_payload = self._call_model(system, transcript)
        try:
            return self._parse_tool_call(first_payload)
        except SoapValidationError as first_err:
            # Single retry with the validator's error message appended so the
            # model can self-correct. After that we re-raise.
            retry_payload = self._call_model(
                system,
                transcript,
                retry_hint=str(first_err),
            )
            return self._parse_tool_call(retry_payload)

    # ----- internals ------------------------------------------------------

    def _call_model(
        self,
        system: str,
        transcript: str,
        retry_hint: str | None = None,
    ) -> Any:
        user_content = f"Transcript:\n\n{transcript}"
        if retry_hint:
            user_content += (
                "\n\nYour previous call failed validation: "
                f"{retry_hint}\nPlease call the tool again with a valid payload."
            )
        return self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system,
            tools=[self._tool],
            tool_choice={"type": "tool", "name": TOOL_NAME},
            messages=[{"role": "user", "content": user_content}],
        )

    def _parse_tool_call(self, response: Any) -> SoapNote:
        tool_input = _extract_tool_input(response)
        if tool_input is None:
            raise SoapValidationError(
                f"response contained no tool_use block for {TOOL_NAME}"
            )
        try:
            return SoapNote.model_validate(tool_input)
        except ValidationError as e:
            raise SoapValidationError(f"pydantic validation failed: {e}") from e


def _extract_tool_input(response: Any) -> Dict[str, Any] | None:
    """Find the record_soap_note tool_use block in an Anthropic response.

    Accepts both the SDK object form (``block.type``, ``block.input``) and the
    raw-dict form that tests use so we don't have to instantiate the SDK
    types in unit tests.
    """
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content")
    if not content:
        return None
    for block in content:
        block_type = _get(block, "type")
        if block_type != "tool_use":
            continue
        if _get(block, "name") != TOOL_NAME:
            continue
        payload = _get(block, "input")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return None
        if isinstance(payload, dict):
            return payload
    return None


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)
