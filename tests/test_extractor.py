"""Extractor behavior: tool schema, happy path, retry-once-then-raise."""

from __future__ import annotations

import pytest

from soap_from_transcript.extractor import (
    ExtractorConfig,
    SoapExtractor,
    build_tool_schema,
)
from soap_from_transcript.schema import SoapValidationError


def _valid_payload() -> dict:
    span = {"start": 0, "end": 5, "quote": "hello"}
    fact = {"text": "patient said hello", "kind": "symptom", "source_span": span}
    return {
        "subjective": [fact],
        "objective": [],
        "assessment": [],
        "plan": [],
    }


def test_build_tool_schema_shape():
    schema = build_tool_schema()
    assert schema["name"] == "record_soap_note"
    props = schema["input_schema"]["properties"]
    assert set(props.keys()) == {"subjective", "objective", "assessment", "plan"}
    fact_schema = props["subjective"]["items"]
    assert set(fact_schema["required"]) == {"text", "kind", "source_span"}
    span_schema = fact_schema["properties"]["source_span"]
    assert set(span_schema["required"]) == {"start", "end", "quote"}


def test_happy_path(fake_client, make_response):
    fake_client.messages.responses.append(make_response(_valid_payload()))
    extractor = SoapExtractor(fake_client)
    note = extractor.extract("hello world transcript")
    assert len(note.subjective) == 1
    assert note.subjective[0].text == "patient said hello"
    assert len(fake_client.messages.calls) == 1


def test_retry_on_malformed_then_success(fake_client, make_response):
    # First response is missing the "plan" section -> validation fails ->
    # extractor retries once and accepts the second response.
    bad = _valid_payload()
    del bad["plan"]
    fake_client.messages.responses.append(make_response(bad))
    fake_client.messages.responses.append(make_response(_valid_payload()))

    extractor = SoapExtractor(fake_client)
    note = extractor.extract("hello world transcript")
    assert len(note.subjective) == 1
    assert len(fake_client.messages.calls) == 2
    # Second call must include the retry hint.
    second_user = fake_client.messages.calls[1]["messages"][0]["content"]
    assert "previous call failed validation" in second_user


def test_retry_exhausted_raises(fake_client, make_response):
    bad = _valid_payload()
    del bad["plan"]
    fake_client.messages.responses.append(make_response(bad))
    fake_client.messages.responses.append(make_response(bad))
    extractor = SoapExtractor(fake_client)
    with pytest.raises(SoapValidationError):
        extractor.extract("hello world transcript")
    assert len(fake_client.messages.calls) == 2


def test_empty_transcript_raises(fake_client):
    extractor = SoapExtractor(fake_client)
    with pytest.raises(SoapValidationError):
        extractor.extract("   \n   ")


def test_no_tool_use_block_raises(fake_client):
    fake_client.messages.responses.append({"content": [{"type": "text", "text": "hi"}]})
    fake_client.messages.responses.append({"content": [{"type": "text", "text": "hi"}]})
    extractor = SoapExtractor(fake_client)
    with pytest.raises(SoapValidationError):
        extractor.extract("anything")


def test_prompt_variant_propagates(fake_client, make_response):
    fake_client.messages.responses.append(make_response(_valid_payload()))
    extractor = SoapExtractor(
        fake_client,
        ExtractorConfig(prompt_variant="skeptical"),
    )
    extractor.extract("hello world transcript")
    system_arg = fake_client.messages.calls[0]["system"]
    assert "skeptical" in system_arg.lower()
