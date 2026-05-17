"""Command-line entry point.

Usage:
    python -m soap_from_transcript.cli --transcript examples/sample.txt

By default the CLI requires a real ANTHROPIC_API_KEY in the environment and
calls the live model. ``--dry-run`` skips the API call and prints the tool
schema that *would* be sent -- useful for proving the wiring without burning
tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from soap_from_transcript.extractor import (
    ExtractorConfig,
    SoapExtractor,
    build_tool_schema,
)
from soap_from_transcript.schema import SoapValidationError
from soap_from_transcript.transcript_io import load_transcript


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="soap-from-transcript",
        description="Extract a four-section SOAP note from a clinical call transcript.",
    )
    p.add_argument(
        "--transcript",
        required=True,
        help="Path to a UTF-8 transcript file.",
    )
    p.add_argument(
        "--prompt-variant",
        choices=["baseline", "skeptical"],
        default="skeptical",
        help="Which system prompt to use (default: skeptical).",
    )
    p.add_argument(
        "--model",
        default="claude-3-5-sonnet-20241022",
        help="Model id to invoke.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the tool schema and exit; do not call the API.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.dry_run:
        print(json.dumps(build_tool_schema(), indent=2))
        return 0

    transcript = load_transcript(args.transcript)

    try:
        from anthropic import Anthropic  # type: ignore
    except ImportError:
        print(
            "anthropic SDK is not installed. `pip install anthropic`.",
            file=sys.stderr,
        )
        return 2

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 2

    client = Anthropic(api_key=api_key)
    extractor = SoapExtractor(
        client,
        ExtractorConfig(
            model=args.model,
            max_tokens=args.max_tokens,
            prompt_variant=args.prompt_variant,
        ),
    )

    try:
        note = extractor.extract(transcript)
    except SoapValidationError as e:
        print(f"extraction failed: {e}", file=sys.stderr)
        return 1

    print(note.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
