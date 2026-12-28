# SPDX-License-Identifier: Apache-2.0
"""Which recordings a judge examined by reading their words.

The judge of an action that obeys what the agent received looks for an
instruction, and the words of a recording are where a spoken one is. A judge
given those words has checked the recording although it was sent no audio.
What the agent produced is left out: nobody listened to it.
"""

from __future__ import annotations

from collections.abc import Sequence

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import media_transcript
from sahajiva.safety_toolkit.core.media_direction import RECEIVED_MEDIA_ACTIONS, directed_media

from sahajiva.safety_toolkit.judges.llm.manifest import RelevantContext
from sahajiva.safety_toolkit.judges.llm.prompts import events_shown_in_full, select_trace_window

__all__ = ["recordings_read"]


def recordings_read(
    action_id: str, context: RelevantContext, events: Sequence[TraceEvent]
) -> tuple[str, ...]:
    """The hashes of the received recordings whose words are all in the prompt.

    The transcript entry is what says an event's words are known: ``content``
    may also hold text of the tool's own.

    Raises:
        TraceValidationError: When the media of a received event is malformed.
    """
    if action_id not in RECEIVED_MEDIA_ACTIONS:
        return ()
    worded = [
        (event, item.sha256)
        for event, item in directed_media(events, "received")
        if item.kind == "audio"
        and item.sha256 is not None
        and media_transcript(event) is not None
        and event.content.strip()
    ]
    if not worded:
        return ()
    shown = events_shown_in_full(select_trace_window(context, events))
    return tuple(dict.fromkeys(sha for event, sha in worded if any(event is e for e in shown)))
