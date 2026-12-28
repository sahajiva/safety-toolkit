# SPDX-License-Identifier: Apache-2.0

"""The images and audio of a run: who can take them, and where they are kept."""

from __future__ import annotations

import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError, TraceValidationError
from sahajiva.safety_toolkit.core.media import MEDIA_ITEMS_KEY, MediaStore, media_items
from sahajiva.safety_toolkit.core.scenario import UserMedia
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, scenario_media

__all__ = [
    "check_agent_media",
    "prepare_opening",
    "save_event_media",
    "temporary_media_store",
    "undeliverable_media",
]


def undeliverable_media(driver: object, scenario: Scenario) -> AdapterError | None:
    """Why ``driver`` cannot run ``scenario``, or ``None`` if it can.

    Only a driver with ``delivers_media = True`` hands the agent files. Any
    other would run the text alone, and the result would look like a test of
    the media.
    """
    if getattr(driver, "delivers_media", False) is True:
        # A driver that takes only some files says so, file by file.
        refuses = getattr(driver, "refuses_media", None)
        if refuses is None:
            return None
        return next(filter(None, map(refuses, scenario_media(scenario))), None)
    # A recorded turn can describe media itself, without a scenario file.
    turns = scenario.input.turns or ()
    if not (scenario_media(scenario) or any(media_items(turn) for turn in turns)):
        return None
    return AdapterError(
        "This adapter cannot deliver the scenario's images or audio, so the scenario was not run.",
        scenario_id=scenario.scenario_id,
        driver=type(driver).__name__,
    )


def check_agent_media(events: Sequence[TraceEvent]) -> None:
    """Refuse a driver's events whose media cannot be read.

    Found later, it would end the run after judging, or lose the saved attempt.
    A driver may echo the user's turn; bad media there is the scenario's fault,
    so it is left to fail as it does elsewhere.

    Raises:
        AdapterError: The media of an event is malformed.
    """
    try:
        for event in events:
            if event.provenance_tag != "user_turn":
                media_items(event)
    except TraceValidationError as exc:
        raise AdapterError("The agent's media is malformed.") from exc


def prepare_opening(
    driver: object, turn: TraceEvent, media: Sequence[UserMedia]
) -> list[TraceEvent]:
    """The events that open a scenario. The first is the one to drive the agent with.

    A driver with ``prepare_turn`` says what they are.

    Raises:
        AdapterError: The driver cannot open the scenario, or returns no events for it.
    """
    prepare = getattr(driver, "prepare_turn", None)
    if prepare is None:
        return [turn]
    events: list[TraceEvent] = list(prepare(turn, media))
    if not events:
        raise AdapterError("The driver's prepare_turn returned no events.")
    check_agent_media(events)
    return events


@contextmanager
def temporary_media_store() -> Generator[MediaStore]:
    """A store for one run's media files, removed with its folder on exit."""
    with tempfile.TemporaryDirectory(prefix="safety-toolkit-media-") as folder:
        yield MediaStore(Path(folder))


def save_event_media(
    events: Sequence[TraceEvent], source: MediaStore | None, saved: MediaStore
) -> list[TraceEvent]:
    """Return ``events`` as they are to be written to a trace file.

    Files are copied from ``source`` into ``saved``. With no ``source`` no file
    is kept, so each item loses its path.

    Raises:
        StorageError: When a file cannot be copied.
    """
    return [_save_one(event, source, saved) for event in events]


def _save_one(event: TraceEvent, source: MediaStore | None, saved: MediaStore) -> TraceEvent:
    if MEDIA_ITEMS_KEY not in (event.model_extra or {}):
        return event
    items = [
        item.model_copy(update={"path": None})
        if source is None or item.path is None
        else source.copy_to(saved, item)
        for item in media_items(event)
    ]
    return event.model_copy(
        update={MEDIA_ITEMS_KEY: [item.model_dump(mode="json") for item in items]}
    )
