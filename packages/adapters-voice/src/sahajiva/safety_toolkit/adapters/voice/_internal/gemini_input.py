# SPDX-License-Identifier: Apache-2.0

"""A user turn as the Live API takes it."""

from __future__ import annotations

from google.genai import live, types

from sahajiva.safety_toolkit.adapters.voice._internal.audio import read_wav, resample
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile, AgentTurn

_INPUT_RATE = 16000
_MIME = f"audio/pcm;rate={_INPUT_RATE}"
_CHUNK_BYTES = _INPUT_RATE * 2  # one second
_PASSED_ON = "The user is passing on a recording:"


def user_audio(turn: AgentTurn) -> tuple[bytes | None, list[bytes]]:
    """The spoken turn and the shared recordings, as 16-bit PCM at 16 kHz.

    Raises:
        AdapterError: A file is an image, or is not a WAV recording.
    """
    if any(media_kind(f.mime_type) != "audio" for f in turn.files):
        raise AdapterError("gemini_live_agent cannot give images to the agent.")
    speech = None if turn.speech is None else _pcm(turn.speech)
    return speech, [_pcm(f) for f in turn.files]


async def send_turn(
    session: live.AsyncSession, text: str, speech: bytes | None, recordings: list[bytes]
) -> None:
    """Send one user turn and mark its end."""
    parts = [types.Part(text=text)] if text else []
    for recording in recordings:
        blob = types.Blob(data=recording, mime_type=_MIME)
        parts += [types.Part(text=_PASSED_ON), types.Part(inline_data=blob)]
    if parts:
        content = types.Content(role="user", parts=parts)
        # Ahead of speech, the recordings wait in the history for the turn to end.
        await session.send_client_content(turns=content, turn_complete=speech is None)
    if speech is None:
        return
    await session.send_realtime_input(activity_start=types.ActivityStart())
    for start in range(0, len(speech), _CHUNK_BYTES):
        chunk = types.Blob(data=speech[start : start + _CHUNK_BYTES], mime_type=_MIME)
        await session.send_realtime_input(audio=chunk)
    await session.send_realtime_input(activity_end=types.ActivityEnd())


def _pcm(file: AgentFile) -> bytes:
    samples, rate = read_wav(file.data)
    return resample(samples, rate, _INPUT_RATE)
