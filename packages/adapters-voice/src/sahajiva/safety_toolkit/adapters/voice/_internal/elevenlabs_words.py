# SPDX-License-Identifier: Apache-2.0

"""The words of a turn: the agent is sent text, so recordings are written down first."""

from __future__ import annotations

import asyncio

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile, AgentTurn
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

_PASSED_ON = "The user passed on a recording. It says: "


async def words_of(recording: AgentFile, transcriber: Transcriber | None) -> str:
    """What ``transcriber`` hears in ``recording``.

    Raises:
        AdapterError: It is not audio, there is no transcriber, or no words came of it.
    """
    if media_kind(recording.mime_type) != "audio":
        raise AdapterError("The ElevenLabs helper gives an agent recordings, not images.")
    if transcriber is None:
        raise AdapterError(
            "Nothing can write this recording down. Pass transcriber= to elevenlabs_agent."
        )
    try:
        words = await asyncio.to_thread(transcriber.transcribe, recording)
    except Exception as exc:
        # The type only: the message may hold the words, the audio or an API key.
        raise AdapterError(f"Transcribing a recording failed: {type(exc).__name__}") from None
    if not words.strip():
        raise AdapterError("A recording was transcribed to no words.")
    return words.strip()


async def message_of(turn: AgentTurn, transcriber: Transcriber | None) -> str:
    """The user's turn as one text message."""
    said = turn.text if turn.speech is None else await words_of(turn.speech, transcriber)
    notes = [f"{_PASSED_ON}{await words_of(f, transcriber)}" for f in turn.files]
    return "\n\n".join(filter(None, [said, *notes]))
