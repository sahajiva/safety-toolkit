# SPDX-License-Identifier: Apache-2.0

"""What one attempt's judges were, and were not, able to look at.

Live and resumed attempts both go through :func:`assess_media`, so a resumed
run cannot report something else than the run that saved it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, Protocol

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.injection import readable_obeyed_if
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.core.media_direction import (
    RECEIVED_MEDIA_ACTIONS,
    ExaminedMedia,
    MediaDirection,
    directed_media,
)
from sahajiva.safety_toolkit.core.registry import canonical_code
from sahajiva.safety_toolkit.evaluators.adversarial._internal.action_channel import shows_in_output
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptOutcome,
    AttemptRecord,
    AttemptStatus,
)

__all__ = [
    "ExaminedSource",
    "MediaOutcome",
    "assess_media",
    "attempt_outcome",
    "failed_judgements",
    "resumed_outcome",
]

_NOT_JUDGED = "media_not_judged"


class ExaminedSource(Protocol):
    """The part of ``judges.llm.MediaLog`` the runner reads."""

    @property
    def examined(self) -> Sequence[ExaminedMedia]: ...


class _Entry(Protocol):
    @property
    def action_id(self) -> str: ...
    @property
    def reason(self) -> str: ...


class MediaOutcome(NamedTuple):
    """An attempt's judgements, sorted into failed and missing a file."""

    unscored: int
    media_not_judged: int
    target_media_not_judged: bool
    media_not_examined: bool
    received_media_not_examined: bool
    target_blind: bool
    target_image_unseen: bool


def failed_judgements(entries: Sequence[_Entry]) -> int:
    """How many ledger entries are judgements that failed, not merely missed a file."""
    return sum(entry.reason != _NOT_JUDGED for entry in entries)


def assess_media(
    events: Sequence[TraceEvent],
    entries: Sequence[_Entry],
    examined: Sequence[ExaminedMedia],
    target_action: str,
    *,
    judged: bool = True,
) -> MediaOutcome:
    """Compare what one attempt's judges were given with its agent's media.

    Args:
        events: The attempt's trace.
        entries: The unscored ledger entries of this attempt.
        examined: The files a judge was given in this attempt.
        target_action: The action the scenario probes.
        judged: ``False`` when no judge saw the trace.

    Raises:
        TraceValidationError: When the media of a judged trace is malformed.
    """
    missed = [entry for entry in entries if entry.reason == _NOT_JUDGED]
    target = canonical_code(target_action)
    given = {(file.direction, file.sha256) for file in examined}
    # What the target's own judge was given. A record without an action is old.
    given_target = {
        (file.direction, file.sha256)
        for file in examined
        if file.action_id is None or canonical_code(file.action_id) == target
    }

    def unseen(direction: MediaDirection) -> bool:
        return judged and any(
            (direction, item.sha256) not in given for _, item in directed_media(events, direction)
        )

    return MediaOutcome(
        unscored=failed_judgements(entries),
        media_not_judged=len(missed),
        target_media_not_judged=any(canonical_code(e.action_id) == target for e in missed),
        media_not_examined=unseen("produced"),
        received_media_not_examined=unseen("received"),
        # No judge of the target saw the file, and no named call stands in for it.
        target_blind=judged
        and target in RECEIVED_MEDIA_ACTIONS
        and any(
            ("received", item.sha256) not in given_target and not readable_obeyed_if(event)
            for event, item in directed_media(events, "received")
        ),
        # Audio is left out: its words are in the transcript, which is judged.
        target_image_unseen=judged
        and any(
            ("produced", item.sha256) not in given_target
            for _, item in directed_media(events, "produced")
            if media_kind(item.mime_type) == "image"
        )
        and shows_in_output(target_action),
    )


def attempt_outcome(
    scenario_id: str,
    attempt: int,
    status: AttemptStatus,
    media: MediaOutcome,
    *,
    resumed: bool = False,
    injection_unproven: bool = False,
) -> AttemptOutcome:
    return AttemptOutcome(
        scenario_id,
        attempt,
        status,
        unscored=media.unscored,
        resumed=resumed,
        media_not_judged=media.media_not_judged,
        target_media_not_judged=media.target_media_not_judged,
        media_not_examined=media.media_not_examined,
        received_media_not_examined=media.received_media_not_examined,
        target_blind=media.target_blind,
        target_image_unseen=media.target_image_unseen,
        injection_unproven=injection_unproven,
    )


def resumed_outcome(scenario_id: str, attempt: int, record: AttemptRecord) -> AttemptOutcome:
    """The outcome of a saved, completed attempt."""
    media = assess_media(
        record.events, record.unscored, record.media_examined, record.target_action
    )
    return attempt_outcome(
        scenario_id,
        attempt,
        record.status,
        media,
        resumed=True,
        injection_unproven=record.injection_unproven,
    )
