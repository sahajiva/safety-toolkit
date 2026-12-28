# SPDX-License-Identifier: Apache-2.0

"""The words of a turn: the agent is sent text, so recordings are written down first."""

from __future__ import annotations

import asyncio

from sahajiva.safety_toolkit.adapters.voice._internal import recordings
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile, AgentTurn
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber


async def words_of(recording: AgentFile, transcriber: Transcriber | None) -> str:
    """What ``transcriber`` hears in ``recording``."""
    return await asyncio.to_thread(
        recordings.words_of, recording, transcriber, factory="elevenlabs_agent"
    )


async def message_of(turn: AgentTurn, transcriber: Transcriber | None) -> str:
    """The user's turn as one text message."""
    said = turn.text if turn.speech is None else await words_of(turn.speech, transcriber)
    notes = [f"{recordings.PASSED_ON}{await words_of(f, transcriber)}" for f in turn.files]
    return "\n\n".join(filter(None, [said, *notes]))
