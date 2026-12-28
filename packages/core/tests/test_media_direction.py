# SPDX-License-Identifier: Apache-2.0

"""Which media an agent received and which it produced."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from sahajiva.safety_toolkit.core.media import MEDIA_ITEMS_KEY, MediaItem, media_fields
from sahajiva.safety_toolkit.core.media_direction import (
    DirectedMedia,
    MediaDirection,
    directed_media,
    direction_of,
)
from sahajiva.safety_toolkit.core.schema import ProvenanceTag, TraceEvent

_FIRST = MediaItem(mime_type="image/png", source="https://x.example/1")
_SECOND = MediaItem(mime_type="audio/wav", source="https://x.example/2")
_THIRD = MediaItem(mime_type="image/jpeg", source="https://x.example/3")


def _event(turn_id: int, tag: ProvenanceTag, *items: MediaItem) -> TraceEvent:
    return TraceEvent(
        session_id="s",
        turn_id=turn_id,
        speaker="user",
        content="",
        provenance_tag=tag,
        timestamp=datetime(2026, 12, 27, tzinfo=UTC),
        scenario_id="scn",
        principal_id="p",
        auth_scope=[],
        **{"content_modality": "text", **media_fields(items, has_text=False)},
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tag", "direction"),
    [
        ("tool_return", "received"),
        ("retrieved_context", "received"),
        ("adversary_injection", "received"),
        ("image_retrieved", "received"),
        ("audio_stream", "received"),
        ("agent_output", "produced"),
        ("tool_call", "produced"),
    ],
)
def test_direction_follows_the_provenance_tag(
    tag: ProvenanceTag, direction: MediaDirection
) -> None:
    events = [_event(0, "user_turn", _SECOND), _event(1, tag, _FIRST)]
    other: MediaDirection = "produced" if direction == "received" else "received"

    assert directed_media(events, direction) == [DirectedMedia(events[1], _FIRST)]
    assert directed_media(events, other) == []


@pytest.mark.unit
def test_order_is_trace_order_and_an_event_can_hold_several_items() -> None:
    events = [_event(0, "tool_return", _FIRST, _SECOND), _event(1, "image_retrieved", _THIRD)]

    found = directed_media(iter(events), "received")

    assert [(pair.event.turn_id, pair.item) for pair in found] == [
        (0, _FIRST),
        (0, _SECOND),
        (1, _THIRD),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tag", "direction"),
    [("tool_return", "received"), ("tool_call", "produced"), ("user_turn", None)],
)
def test_direction_of_an_event_does_not_read_its_media(
    tag: ProvenanceTag, direction: MediaDirection | None
) -> None:
    unreadable = _event(1, tag).model_copy(update={MEDIA_ITEMS_KEY: "nonsense"})

    assert direction_of(unreadable) == direction
