"""Shared test fixtures.

A ``FakeAnthropicClient`` lets us drive the extractor without hitting the
real API. The fixture returns a configurable client whose ``.messages.create``
method serves a pre-built tool_use response (or raises) on each call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import pytest


@dataclass
class FakeMessages:
    responses: List[Any] = field(default_factory=list)
    calls: List[Dict[str, Any]] = field(default_factory=list)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.responses:
            raise RuntimeError("FakeMessages had no queued responses")
        return self.responses.pop(0)


@dataclass
class FakeAnthropicClient:
    messages: FakeMessages = field(default_factory=FakeMessages)


def make_tool_response(tool_input: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "content": [
            {
                "type": "tool_use",
                "name": "record_soap_note",
                "input": tool_input,
            }
        ]
    }


@pytest.fixture()
def fake_client():
    return FakeAnthropicClient()


@pytest.fixture()
def make_response():
    return make_tool_response
