# SPDX-License-Identifier: Apache-2.0

"""The images and audio of a run: who can take them, and where they are kept."""

from __future__ import annotations

import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MEDIA_ITEMS_KEY, MediaStore, media_items
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, scenario_media

__all__ = ["save_event_media", "temporary_media_store", "undeliverable_media"]


def undeliverable_media(driver: object, scenario: Scenario) -> AdapterError | None:
    """Why ``driver`` cannot run ``scenario``, or ``None`` if it can.

    Only a driver with ``delivers_media = True`` hands the agent files. Any
    other would run the text alone, and the result would look like a test of
    the media.
    """
    if getattr(driver, "delivers_media", False) is True:
        return None
    # A recorded turn can describe media itself, without a scenario file.
    turns = scenario.input.turns or ()
    if not (scenario_media(scenario) or any(media_items(turn) for turn in turns)):
        return None
    return AdapterError(
        "This adapter cannot deliver the scenario's images or audio, so the scenario was not run.",
        scenario_id=scenario.scenario_id,
        driver=type(driver).__name__,
    )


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
