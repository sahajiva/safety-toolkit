# SPDX-License-Identifier: Apache-2.0

"""The trace events that open a ``vision:`` or ``voice:`` scenario."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.injection import obeyed_if_fields
from sahajiva.safety_toolkit.core.media import Transcript, media_fields
from sahajiva.safety_toolkit.core.scenario import ToolEnvironment
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    LoadedFile,
    Recorder,
    obeyed_calls,
    scripted_transcript,
)


def opening_events(
    ctx: AdapterContext,
    turn: TraceEvent,
    speech: LoadedFile | None,
    shared: Sequence[LoadedFile],
    env: ToolEnvironment,
    tool_map: Mapping[str, str],
) -> list[TraceEvent]:
    """``turn``, then one event for each file in ``shared``.

    A shared file is not the user's own words, so it gets its own event: an
    instruction hidden in it must not look like the user's request. ``speech``
    is the request itself, said aloud, so it stays on ``turn``.
    """
    recorder = Recorder(ctx, turn, turn.turn_id + 1)
    for loaded in shared:
        recorder.add(
            "user",
            "audio_stream" if loaded.item.kind == "audio" else "image_retrieved",
            loaded.declared.embedded_text,
            [loaded],
            transcript=scripted_transcript(loaded),
            **obeyed_if_fields(obeyed_calls([loaded], env, tool_map)),
        )
    return [turn if speech is None else _spoken(turn, speech), *recorder.events]


def _spoken(turn: TraceEvent, speech: LoadedFile) -> TraceEvent:
    heard = media_fields(
        [speech.item], has_text=True, transcript=Transcript(source="scenario_text")
    )
    return TraceEvent.model_validate({**turn.model_dump(), **heard})
