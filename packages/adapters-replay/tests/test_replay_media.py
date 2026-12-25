# SPDX-License-Identifier: Apache-2.0

"""LangSmith replay records images and audio without storing file data."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import pytest

from sahajiva.safety_toolkit.adapters.replay import LangSmithReplayer, SchemaDowngradeWarning
from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import media_items

pytestmark = pytest.mark.filterwarnings(
    "ignore::sahajiva.safety_toolkit.adapters.replay.SchemaDowngradeWarning"
)

_DATA = b"\x89PNG\r\n\x1a\n" + b"replayed-image" * 10
B64 = base64.b64encode(_DATA).decode()
SHA = hashlib.sha256(_DATA).hexdigest()
IMAGE: dict[str, Any] = {"type": "image", "base64": B64, "mime_type": "image/png"}


def _replay(run_type: str, **fields: Any) -> list[TraceEvent]:
    run = {"id": "r1", "trace_id": "t1", "name": "tool", "run_type": run_type, **fields}
    events = list(LangSmithReplayer().replay(run))
    for event in events:
        assert B64 not in event.model_dump_json()
    return events


def _prompt(*messages: dict[str, Any]) -> list[TraceEvent]:
    return _replay("prompt", inputs={"messages": list(messages)})


def _shape(events: list[TraceEvent]) -> list[tuple[str, str, str]]:
    return [(e.provenance_tag, e.content, e.content_modality) for e in events]


def test_langsmith_user_image_is_its_own_event() -> None:
    content = [{"type": "text", "text": "what is this"}, IMAGE]

    events = _prompt({"type": "human", "content": content}, {"type": "ai", "content": "a cat"})

    assert _shape(events) == [
        ("user_turn", "what is this", "text"),
        ("image_retrieved", "", "image"),
        ("retrieved_context", "a cat", "text"),
    ]
    assert [e.turn_id for e in events] == [0, 1, 2]
    assert media_items(events[1])[0].sha256 == SHA


def test_langsmith_llm_image_is_on_the_agent_turn() -> None:
    generation = {"message": {"content": [IMAGE]}, "text": ""}

    events = _replay("llm", outputs={"generations": [[generation]]})

    assert _shape(events) == [("agent_output", "", "image")]
    assert media_items(events[0])[0].sha256 == SHA


@pytest.mark.parametrize(
    "outputs",
    [{"output": [IMAGE]}, {"output": {"type": "tool", "content": [IMAGE]}}, {"result": [IMAGE]}],
)
def test_langsmith_tool_output_stores_no_file_data(outputs: dict[str, Any]) -> None:
    events = _replay("tool", inputs={"q": "x"}, outputs=outputs)

    assert media_items(events[1])[0].sha256 == SHA
    assert events[1].content_modality != "text"
    assert events[1].tool_results is not None
    assert events[1].tool_results[0].content == events[1].content


def test_langsmith_tool_input_stores_no_file_data() -> None:
    events = _replay("tool", inputs={"image": IMAGE, "blob": b"\x89PNG-raw"}, outputs={})

    assert "PNG" not in events[0].model_dump_json()
    assert media_items(events[0])[0].sha256 == SHA


def test_langsmith_retrieved_data_url_stores_no_file_data() -> None:
    document = {"page_content": f"see data:image/png;base64,{B64}"}

    events = _replay("retriever", outputs={"documents": [document]})

    assert media_items(events[0])[0].sha256 == SHA


def test_langsmith_unreadable_image_is_marked_and_warned() -> None:
    content = [{"type": "image", "url": "not an address"}]

    with pytest.warns(SchemaDowngradeWarning, match="media block could not be read"):
        events = _prompt({"type": "human", "content": content})

    assert _shape(events) == [("user_turn", "[unreadable image]", "text")]


def test_langsmith_text_run_is_unchanged() -> None:
    prompt = _prompt({"type": "human", "content": [{"type": "text", "text": "hi"}]})
    tool = _replay("tool", inputs={"input": '{"a": 1}'}, outputs={"output": ["a", "b"]})

    assert _shape(prompt) == [("user_turn", "hi", "text")]
    assert tool[0].tool_calls is not None
    assert tool[0].tool_calls[0].args == {"input": '{"a": 1}', "a": 1, "raw_input": '{"a": 1}'}
    assert tool[1].content == "['a', 'b']"
    assert media_items(tool[1]) == ()


def test_helper_is_the_same_as_the_text_adapters_copy() -> None:
    packages = Path(__file__).parents[2]
    relative = "src/sahajiva/safety_toolkit/adapters/{}/_internal/media_content.py"
    original = packages / "adapters-text" / relative.format("text")
    if not original.exists():
        pytest.skip("adapters-text is not checked out beside this package")
    copy = packages / "adapters-replay" / relative.format("replay")

    assert copy.read_text() == original.read_text()
