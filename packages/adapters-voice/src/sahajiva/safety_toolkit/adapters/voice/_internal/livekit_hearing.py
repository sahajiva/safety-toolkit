# SPDX-License-Identifier: Apache-2.0

"""The words of a recording that is not fed to the session as audio."""

from __future__ import annotations

import asyncio
from typing import Any

from livekit import rtc
from livekit.agents import stt

from sahajiva.safety_toolkit.adapters.voice._internal.livekit_audio import RATE, pcm_of
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber


async def words_of(
    recording: AgentFile, transcriber: Transcriber | None, ears: stt.STT[Any] | None
) -> str:
    """What ``transcriber``, or else the agent's ``ears``, hears in ``recording``.

    Raises:
        AdapterError: It is not audio, nothing can read it, reading it failed,
            or no words came of it.
    """
    if media_kind(recording.mime_type) != "audio":
        raise AdapterError("The LiveKit helper gives an agent recordings, not images.")
    if transcriber is None and (ears is None or not ears.capabilities.offline_recognize):
        raise AdapterError(
            "Nothing can write this recording down. Pass transcriber= to livekit_agent, or "
            "stt= (or set stt on the agent): a streaming one hears spoken turns, and one that "
            "recognizes whole files also reads recordings."
        )
    try:
        if transcriber is not None:
            words = await asyncio.to_thread(transcriber.transcribe, recording)
        else:
            assert ears is not None
            words = await _recognized(ears, recording)
    except AdapterError:
        raise
    except Exception as exc:
        # The type only: the message may hold the words, the audio or an API key.
        raise AdapterError(f"Transcribing a recording failed: {type(exc).__name__}") from None
    if not words.strip():
        raise AdapterError("A recording was transcribed to no words.")
    return words.strip()


async def _recognized(ears: stt.STT[Any], recording: AgentFile) -> str:
    pcm = pcm_of(recording)
    frame = rtc.AudioFrame(pcm, RATE, 1, len(pcm) // 2)
    heard = await ears.recognize([frame])
    return heard.alternatives[0].text if heard.alternatives else ""
