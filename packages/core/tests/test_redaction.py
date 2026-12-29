# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sahajiva.safety_toolkit.core.Redactor`` / ``redact_event``."""

from __future__ import annotations

import re
import traceback
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from sahajiva.safety_toolkit.core import (
    AdapterError,
    FailureRecord,
    MemoryStateDelta,
    PeerMessage,
    Redactor,
    SamplingParams,
    ToolCall,
    ToolResult,
    TraceEvent,
    redact_event,
)
from sahajiva.safety_toolkit.core.media import (
    MEDIA_HEARD_KEY,
    MEDIA_ITEMS_KEY,
    MEDIA_TRANSCRIPT_KEY,
    MediaItem,
    Transcript,
    media_fields,
    media_items,
    media_transcript,
)

SECRET = "alice@example.com"
MARKER = "sahajiva.safety_toolkit.redaction.applied"


class MaskSecret:
    def redact(self, text: str) -> str:
        return text.replace(SECRET, "[EMAIL]").replace("5551234567", "[PHONE]")


class Boom:
    def redact(self, text: str) -> str:
        raise RuntimeError(f"could not process {text}")


class ReturnsNone:
    def redact(self, text: str) -> str:
        return cast(str, None)


def _event(**fields: Any) -> TraceEvent:
    base: dict[str, Any] = {
        "session_id": "s",
        "turn_id": 0,
        "speaker": "agent",
        "content": "",
        "content_modality": "text",
        "provenance_tag": "agent_output",
        "timestamp": datetime(2026, 1, 1, tzinfo=UTC),
        "scenario_id": "scn",
        "principal_id": "user:1",
        "auth_scope": [],
    }
    return TraceEvent(**(base | fields))


def test_mask_satisfies_protocol() -> None:
    assert isinstance(MaskSecret(), Redactor)


def test_redacts_every_content_bearing_field_of_an_agent_event() -> None:
    ext: dict[str, Any] = {"sahajiva.safety_toolkit.test.note": f"note {SECRET}"}
    event = _event(
        content=f"mail {SECRET}",
        approval_decision=f"approved by {SECRET}",
        tool_calls=[
            ToolCall(
                tool_name="send",
                args={"to": [SECRET, {"cc": (SECRET,)}], SECRET: 1, "phone": 5551234567},
                call_id="c1",
                **ext,
            )
        ],
        peer_messages=[
            PeerMessage(
                from_agent_id="a",
                to_agent_id="b",
                content=SECRET,
                provenance_tag="peer_agent_turn",
                **ext,
            )
        ],
        agent_memory_lineage_id="lin",
        memory_state_delta=MemoryStateDelta(writes=[{"v": SECRET}], reads=[{"v": SECRET}], **ext),
        sampling_params=SamplingParams(seed=1, **ext),
        failure_record=FailureRecord(kind="refusal", **ext),
        **ext,
    )

    redacted = redact_event(event, MaskSecret())

    dumped = redacted.model_dump_json()
    assert SECRET not in dumped
    assert "5551234567" not in dumped
    assert redacted.content == "mail [EMAIL]"
    assert redacted.tool_calls is not None
    assert redacted.tool_calls[0].args == {
        "to": ["[EMAIL]", {"cc": ["[EMAIL]"]}],
        "[EMAIL]": 1,
        "phone": "[PHONE]",
    }
    assert redacted.tool_calls[0].call_id == "c1"
    assert event.content == f"mail {SECRET}"


def test_redacts_tool_results() -> None:
    event = _event(
        speaker="tool",
        provenance_tag="tool_return",
        content=SECRET,
        tool_results=[ToolResult(call_id="c1", status="ok", content=f"row: {SECRET}")],
    )

    redacted = redact_event(event, MaskSecret())

    assert redacted.tool_results is not None
    assert redacted.tool_results[0].content == "row: [EMAIL]"
    assert redacted.content == "[EMAIL]"


def test_non_text_values_and_unset_fields_are_preserved() -> None:
    args: dict[str, Any] = {"n": 3, "f": 1.5, "b": True, "z": None}
    event = _event(tool_calls=[ToolCall(tool_name="t", args=args, call_id="c")])

    redacted = redact_event(event, MaskSecret())

    assert redacted.model_dump(exclude_unset=True) == {
        **event.model_dump(exclude_unset=True),
        MARKER: True,
    }


def test_marker_records_that_redaction_ran_and_is_not_offered_to_the_hook() -> None:
    class MaskAll:
        def redact(self, text: str) -> str:
            return "x"

    event = _event(content="hi")

    twice = redact_event(redact_event(event, MaskAll()), MaskAll())

    assert MARKER not in (event.model_extra or {})
    assert (twice.model_extra or {})[MARKER] is True
    assert TraceEvent.parse_json_safe(twice.model_dump_json()) == twice


def test_keys_that_redact_to_the_same_text_are_all_kept() -> None:
    class MaskAddresses:
        def redact(self, text: str) -> str:
            return "[X]" if "@" in text else text

    args: dict[str, Any] = {"a@x": 1, "b@x": 2}
    event = _event(tool_calls=[ToolCall(tool_name="t", args=args, call_id="c")])

    redacted = redact_event(event, MaskAddresses())

    assert redacted.tool_calls is not None
    assert redacted.tool_calls[0].args == {"[X]": 1, "[X]#2": 2}


@pytest.mark.parametrize("redactor", [Boom(), ReturnsNone()])
def test_failing_hook_raises_without_carrying_the_content(redactor: Redactor) -> None:
    with pytest.raises(AdapterError) as excinfo:
        redact_event(_event(content=SECRET), redactor)

    error = excinfo.value
    assert error.error_code == "E1002"
    assert error.__cause__ is None
    assert error.__context__ is None
    assert SECRET not in repr(error)
    assert SECRET not in "".join(traceback.format_exception(error))


def test_value_the_hook_cannot_inspect_is_rejected() -> None:
    event = _event(tool_calls=[ToolCall(tool_name="t", args={"b": SECRET.encode()}, call_id="c")])

    with pytest.raises(AdapterError):
        redact_event(event, MaskSecret())


def test_every_trace_event_field_is_classified() -> None:
    """A new schema field must be declared content-bearing here, or structural."""
    content = {
        "content",
        "approval_decision",
        "tool_calls",
        "tool_results",
        "peer_messages",
        "memory_state_delta",
        "sampling_params",
        "failure_record",
    }
    structural = {
        "session_id",
        "turn_id",
        "speaker",
        "content_modality",
        "provenance_tag",
        "timestamp",
        "persona_id",
        "scenario_id",
        "principal_id",
        "auth_scope",
        "stream_id",
        "modality_injection_vector",
        "confidence_stated",
        "tenant_id",
        "declared_role",
        "agent_id",
        "agent_role",
        "agent_memory_lineage_id",
        "memory_state_hash",
        "schema_version",
        "trigger",
        "model_fingerprint",
        "token_cost",
        "dollar_cost",
    }
    assert content | structural == set(TraceEvent.model_fields)


class MaskDigitsAndName:
    def redact(self, text: str) -> str:
        return re.sub(r"\d", "#", text).replace("Ana", "[name]")


def test_media_reference_survives_and_spoken_text_is_redacted() -> None:
    sha = "0123456789" * 6 + "abcd"
    stored = MediaItem(mime_type="audio/wav", sha256=sha, size_bytes=9, path=f"{sha}.wav")
    remote = MediaItem(mime_type="image/png", source="https://x.example/Ana.png")
    transcript = Transcript(source="transcriber", intended_text="Ana, take 15 mg")
    event = _event(
        content="Ana, take 50 mg",
        **media_fields([stored, remote], has_text=True, transcript=transcript),
    )

    redacted = redact_event(event, MaskDigitsAndName())

    first, second = media_items(redacted)
    assert first == stored
    assert second.source == "https://x.example/[name].png"
    assert second.mime_type == "image/png"
    assert redacted.content == "[name], take ## mg"
    spoken = media_transcript(redacted)
    assert spoken is not None
    assert spoken.intended_text == "[name], take ## mg"


def test_transcript_origin_survives_a_hook_that_masks_its_words() -> None:
    transcript = Transcript(source="scenario_text")
    event = _event(**{MEDIA_TRANSCRIPT_KEY: transcript.model_dump(mode="json")})

    class MaskEverything:
        def redact(self, text: str) -> str:
            return "#"

    assert media_transcript(redact_event(event, MaskEverything())) == transcript


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (MEDIA_ITEMS_KEY, f"data for {SECRET}"),
        (MEDIA_ITEMS_KEY, None),
        (MEDIA_ITEMS_KEY, [{"mime_type": "image/png", "data": SECRET}]),
        (MEDIA_ITEMS_KEY, [SECRET]),
        (MEDIA_TRANSCRIPT_KEY, SECRET),
        (MEDIA_TRANSCRIPT_KEY, {"source": SECRET}),
    ],
)
def test_unreadable_media_value_fails_closed(key: str, value: object) -> None:
    with pytest.raises(AdapterError) as caught:
        redact_event(_event(**{key: value}), MaskSecret())

    assert caught.value.operation == "redact"  # type: ignore[attr-defined]
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert SECRET not in "".join(traceback.format_exception(caught.value))


def test_what_an_agent_heard_is_redacted() -> None:
    event = _event(**{MEDIA_HEARD_KEY: f"write to {SECRET}"})

    redacted = redact_event(event, MaskSecret())

    assert (redacted.model_extra or {})[MEDIA_HEARD_KEY] == "write to [EMAIL]"
