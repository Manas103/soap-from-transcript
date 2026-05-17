"""SOAP-note extractor over synthetic clinical call transcripts."""

from soap_from_transcript.schema import (
    SoapNote,
    SoapFact,
    SourceSpan,
    SoapValidationError,
)
from soap_from_transcript.extractor import SoapExtractor, build_tool_schema
from soap_from_transcript.faithfulness import verify_source_spans

__all__ = [
    "SoapNote",
    "SoapFact",
    "SourceSpan",
    "SoapValidationError",
    "SoapExtractor",
    "build_tool_schema",
    "verify_source_spans",
]

__version__ = "0.1.0"
