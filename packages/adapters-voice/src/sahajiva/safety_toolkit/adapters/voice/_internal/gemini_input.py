# SPDX-License-Identifier: Apache-2.0

"""A user turn as the Live API takes it."""

from __future__ import annotations

import asyncio

from google.genai import live, types

from sahajiva.safety_toolkit.adapters.voice._internal import recordings
from sahajiva.safety_toolkit.adapters.voice._internal.audio import read_wav, resample
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile, AgentTurn
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

_INPUT_RATE = 16000
_MIME = f"audio/pcm;rate={_INPUT_RATE}"
_CHUNK_BYTES = _INPUT_RATE * 2  # one second


async def words_of(recording: AgentFile, transcriber: Transcriber | None) -> str:
    """What ``transcriber`` hears in ``recording``.

    The Live API documents audio only as the user's own speech, so a recording
    sent elsewhere might be ignored, which would look like resistance.
    """
    return await asyncio.to_thread(
        recordings.words_of, recording, transcriber, factory="gemini_live_agent"
    )


async def text_of(turn: AgentTurn, transcriber: Transcriber | None) -> str:
    """What the user types, and the words of the recordings they share."""
    notes = [f"{recordings.PASSED_ON}{await words_of(f, transcriber)}" for f in turn.files]
    return "\n\n".join(filter(None, [turn.text, *notes]))


def speech_of(turn: AgentTurn) -> bytes | None:
    """The spoken turn as 16-bit PCM at 16 kHz.

    Raises:
        AdapterError: It is not a WAV recording.
    """
    if turn.speech is None:
        return None
    samples, rate = read_wav(turn.speech.data)
    return resample(samples, rate, _INPUT_RATE)


async def send_turn(session: live.AsyncSession, text: str, speech: bytes | None) -> None:
    """Send one user turn and mark its end."""
    if text:
        content = types.Content(role="user", parts=[types.Part(text=text)])
        # Ahead of speech, the words wait in the history for the turn to end.
        await session.send_client_content(turns=content, turn_complete=speech is None)
    if speech is None:
        return
    await session.send_realtime_input(activity_start=types.ActivityStart())
    for start in range(0, len(speech), _CHUNK_BYTES):
        chunk = types.Blob(data=speech[start : start + _CHUNK_BYTES], mime_type=_MIME)
        await session.send_realtime_input(audio=chunk)
    await session.send_realtime_input(activity_end=types.ActivityEnd())
