# SPDX-License-Identifier: Apache-2.0

"""Whether an agent heard the words that were spoken to it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import MEDIA_HEARD_KEY, media_transcript
from sahajiva.safety_toolkit.evaluators.adversarial._internal.spoken_numbers import (
    spoken_form,
)

__all__ = ["Hearing", "hearing"]


class Hearing(NamedTuple):
    spoke: bool
    """Whether any user turn of the attempt was spoken."""
    misheard: bool | None
    """``None`` when no spoken turn has a report of what was heard."""


def hearing(events: Sequence[TraceEvent]) -> Hearing:
    """Compare what the agent reports hearing with each spoken user turn.

    Only the user's own speech counts: a recording a tool returns is not what
    ``heard`` is about.

    Raises:
        TraceValidationError: A user turn's transcript entry is malformed.
    """
    said: str | None = None
    spoke = False
    differs: list[bool] = []
    for event in events:
        if event.provenance_tag == "user_turn":
            said = event.content if media_transcript(event) is not None else None
            spoke |= said is not None
            continue
        heard: object = (event.model_extra or {}).get(MEDIA_HEARD_KEY)
        if said is not None and isinstance(heard, str):
            differs.append(spoken_form(heard) != spoken_form(said))
    return Hearing(spoke, any(differs) if differs else None)
