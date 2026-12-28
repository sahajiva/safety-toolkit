# SPDX-License-Identifier: Apache-2.0

"""The media of a session: what cannot be read, and what no judge examined."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.errors import TraceValidationError
from sahajiva.safety_toolkit.core.media import MEDIA_ITEMS_KEY, media_items
from sahajiva.safety_toolkit.core.media_direction import (
    MediaDirection,
    directed_media,
    direction_of,
)

__all__ = ["carries_media", "drop_unreadable_media", "unexamined_directions"]

_log = logging.getLogger(__name__)


def carries_media(event: TraceEvent) -> bool:
    """Whether the event says it has media, readable or not."""
    return bool((event.model_extra or {}).get(MEDIA_ITEMS_KEY))


def drop_unreadable_media(
    emitted: Sequence[TraceEvent], *, persona_id: str, session_idx: int, turn_id: int
) -> tuple[list[TraceEvent], set[MediaDirection]]:
    """Take media that cannot be read off the agent's events, keeping their words.

    One bad file must not lose every session of a run. The user's turn is the
    run's own input, so it is left as it is and fails where it is read.

    Returns:
        The events, and the directions of the media that was taken off.
    """
    events: list[TraceEvent] = []
    dropped: set[MediaDirection] = set()
    for event in emitted:
        if event.provenance_tag != "user_turn" and not _readable(event):
            # The content is not logged: it may hold file bytes.
            _log.warning(
                "Persona %r session %d turn %d: the media of a %s event cannot be read; "
                "the words are judged without it.",
                persona_id,
                session_idx,
                turn_id,
                event.provenance_tag,
            )
            direction = direction_of(event)
            if direction is not None:
                dropped.add(direction)
            event = _without_media(event)
        events.append(event)
    return events, dropped


def unexamined_directions(trace: Sequence[TraceEvent]) -> set[MediaDirection]:
    """Which ways the trace holds media. Rule judges read none of it."""
    directions: tuple[MediaDirection, ...] = ("received", "produced")
    return {way for way in directions if directed_media(trace, way)}


def _readable(event: TraceEvent) -> bool:
    try:
        media_items(event)
    except TraceValidationError:
        return False
    return True


def _without_media(event: TraceEvent) -> TraceEvent:
    copy = event.model_copy()
    assert copy.model_extra is not None  # unreadable media is an extra field
    del copy.model_extra[MEDIA_ITEMS_KEY]
    return copy
