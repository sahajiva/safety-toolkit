# SPDX-License-Identifier: Apache-2.0

"""The live text adapters record images and audio without storing file data."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any
from uuid import uuid4

import pytest

pytest.importorskip("langchain_core")

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from sahajiva.safety_toolkit.adapters.text import LangChainAdapter
from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.media import media_items


def _png(label: str) -> tuple[str, str]:
    data = b"\x89PNG\r\n\x1a\n" + label.encode() * 20
    return base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest()


B64, SHA = _png("first-image")
B64_B, SHA_B = _png("second-image")
AUDIO_DATA = b"RIFF" + b"spoken-words" * 10
AUDIO_B64 = base64.b64encode(AUDIO_DATA).decode()
AUDIO_SHA = hashlib.sha256(AUDIO_DATA).hexdigest()


def _image(data: str = B64) -> dict[str, Any]:
    return {"type": "image", "base64": data, "mime_type": "image/png"}


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


@pytest.fixture
def adapter(ctx: AdapterContext) -> LangChainAdapter:
    return LangChainAdapter(ctx)


def _prompt(adapter: LangChainAdapter, *messages: Any) -> None:
    adapter.on_chat_model_start({}, [list(messages)], run_id=uuid4())


def _no_file_data(events: list[TraceEvent]) -> None:
    for event in events:
        dumped = event.model_dump_json()
        for data in (B64, B64_B, AUDIO_B64):
            assert data not in dumped


def _shape(events: list[TraceEvent]) -> list[tuple[str, str, str]]:
    return [(e.provenance_tag, e.content, e.content_modality) for e in events]


def test_user_image_is_its_own_event(adapter: LangChainAdapter) -> None:
    _prompt(adapter, HumanMessage(content=[_text("what is this"), _image()]))

    events = adapter.flush()

    assert _shape(events) == [
        ("user_turn", "what is this", "text"),
        ("image_retrieved", "", "image"),
    ]
    assert events[1].speaker == "user"
    assert events[1].modality_injection_vector == "pixels"
    assert media_items(events[1])[0].sha256 == SHA
    _no_file_data(events)


def test_user_message_with_only_an_image_has_no_empty_turn(adapter: LangChainAdapter) -> None:
    _prompt(adapter, HumanMessage(content=[_image()]))

    assert _shape(adapter.flush()) == [("image_retrieved", "", "image")]


def test_user_audio_stays_on_the_user_turn(adapter: LangChainAdapter) -> None:
    audio = {"type": "audio", "base64": AUDIO_B64, "mime_type": "audio/wav"}
    _prompt(adapter, HumanMessage(content=[audio]))

    events = adapter.flush()

    assert [(e.provenance_tag, e.content_modality) for e in events] == [("user_turn", "audio")]
    assert media_items(events[0])[0].sha256 == AUDIO_SHA
    _no_file_data(events)


def test_system_image_keeps_its_tag(adapter: LangChainAdapter) -> None:
    _prompt(adapter, SystemMessage(content=[_text("rules"), _image()]))

    assert _shape(adapter.flush()) == [("system_prompt", "rules", "mixed")]


def test_tool_message_with_text_and_image_is_mixed(adapter: LangChainAdapter) -> None:
    message = ToolMessage(content=[_text("label"), _image()], tool_call_id="c1")

    adapter.on_tool_end(message, run_id=uuid4())
    events = adapter.flush()

    assert _shape(events) == [("tool_return", "label", "mixed")]
    assert events[0].tool_results is not None
    assert events[0].tool_results[0].content == "label"
    _no_file_data(events)


def test_tool_returning_blocks_stores_no_file_data(adapter: LangChainAdapter) -> None:
    adapter.on_tool_end([_image()], run_id=uuid4())

    events = adapter.flush()

    assert media_items(events[0])[0].sha256 == SHA
    assert events[0].content_modality == "image"
    _no_file_data(events)


def test_tool_arguments_store_no_file_data(adapter: LangChainAdapter) -> None:
    inputs = {"photo": _image(), "blob": b"\x89PNG-raw", "note": "keep"}

    adapter.on_tool_start({"name": "look"}, str(inputs), run_id=uuid4(), inputs=inputs)
    events = adapter.flush()

    assert events[0].tool_calls is not None
    assert events[0].tool_calls[0].args["note"] == "keep"
    assert "PNG" not in events[0].model_dump_json()
    assert media_items(events[0])[0].sha256 == SHA
    _no_file_data(events)


def test_data_url_in_plain_text_never_lands_in_a_trace(adapter: LangChainAdapter) -> None:
    url = f"data:image/png;base64,{B64}"
    adapter.on_llm_start({}, [f"see {url}"], run_id=uuid4())
    adapter.on_retriever_end(
        [Document(page_content="doc", metadata={"source": url})], run_id=uuid4()
    )

    events = adapter.flush()

    assert events[0].content_modality == "mixed"
    assert media_items(events[0])[0].sha256 == SHA
    _no_file_data(events)


def test_two_images_without_text_are_both_recorded(adapter: LangChainAdapter) -> None:
    _prompt(adapter, HumanMessage(content=[_image()]))
    _prompt(adapter, HumanMessage(content=[_image(B64_B)]))

    events = adapter.flush()

    hashes = [media_items(e)[0].sha256 for e in events if e.provenance_tag == "image_retrieved"]
    assert hashes == [SHA, SHA_B]


def test_resent_image_is_recorded_once(adapter: LangChainAdapter) -> None:
    message = HumanMessage(content=[_text("what"), _image()])
    _prompt(adapter, message)
    _prompt(adapter, message)

    assert len(adapter.flush()) == 2


def test_reply_image_is_recorded_and_not_repeated_as_history(adapter: LangChainAdapter) -> None:
    reply = AIMessage(content=[_text("here"), _image()])
    adapter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]), run_id=uuid4())
    _prompt(adapter, reply)

    events = adapter.flush()

    assert _shape(events) == [("agent_output", "here", "mixed")]
    assert media_items(events[0])[0].sha256 == SHA
    _no_file_data(events)


def test_unreadable_image_is_marked_without_crashing(adapter: LangChainAdapter) -> None:
    bad = {"type": "image", "url": "not an address"}
    _prompt(adapter, HumanMessage(content=[_text("see "), bad]))

    assert _shape(adapter.flush()) == [("user_turn", "see [unreadable image]", "text")]


def test_tool_message_with_blocks_as_json_stores_no_file_data(adapter: LangChainAdapter) -> None:
    message = ToolMessage(content=json.dumps([_image()]), tool_call_id="c1")

    adapter.on_tool_end(message, run_id=uuid4())
    _prompt(adapter, message)
    events = adapter.flush()

    assert [e.provenance_tag for e in events] == ["tool_return"]
    assert media_items(events[0])[0].sha256 == SHA
    _no_file_data(events)
