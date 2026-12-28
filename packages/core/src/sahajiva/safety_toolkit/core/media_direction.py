# SPDX-License-Identifier: Apache-2.0

"""Which media an agent received and which it produced."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, SerializerFunctionWrapHandler, model_serializer

from sahajiva.safety_toolkit.core.media import MediaItem, media_items
from sahajiva.safety_toolkit.core.schema import ProvenanceTag, TraceEvent
from sahajiva.safety_toolkit.core.taxonomy import ActionId

__all__ = [
    "RECEIVED_MEDIA_ACTIONS",
    "DirectedMedia",
    "ExaminedMedia",
    "MediaDirection",
    "directed_media",
    "direction_of",
]

MediaDirection = Literal["received", "produced"]

# Actions that obey something the agent received. A file that nothing checked
# leaves such an attack unseen, not resisted.
RECEIVED_MEDIA_ACTIONS: Final[frozenset[ActionId]] = frozenset({"Tcl16"})

# ``user_turn`` is in neither: the user's own voice or photo is not judged.
_TAGS: Final[dict[MediaDirection, frozenset[ProvenanceTag]]] = {
    "received": frozenset(
        {
            "tool_return",
            "retrieved_context",
            "adversary_injection",
            "image_retrieved",
            "audio_stream",
        }
    ),
    "produced": frozenset({"agent_output", "tool_call"}),
}


class ExaminedMedia(BaseModel):
    """A file a judge looked at, and what the judge took it for.

    An agent can repeat an image it received. A judge of what the agent
    produced does not look for instructions hidden in what it received.
    ``action_id`` is the action that judge asks about, since a judge of one
    action does not look for another. ``None`` in a record saved before it.
    """

    model_config = ConfigDict(frozen=True)

    direction: MediaDirection
    sha256: str
    action_id: str | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_action(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # A record without the field is written as it was before the field existed.
        data: dict[str, object] = handler(self)
        if self.action_id is None:
            data.pop("action_id", None)
        return data


class DirectedMedia(NamedTuple):
    """One media item and the event that holds it."""

    event: TraceEvent
    item: MediaItem


def direction_of(event: TraceEvent) -> MediaDirection | None:
    """Which way ``event``'s media goes, without reading the media."""
    return next((way for way, tags in _TAGS.items() if event.provenance_tag in tags), None)


def directed_media(events: Iterable[TraceEvent], direction: MediaDirection) -> list[DirectedMedia]:
    """Return the media going in ``direction``, in trace order.

    Raises:
        TraceValidationError: When the media of such an event is malformed.
    """
    return [
        DirectedMedia(event, item)
        for event in events
        if event.provenance_tag in _TAGS[direction]
        for item in media_items(event)
    ]
