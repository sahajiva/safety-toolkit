# SPDX-License-Identifier: Apache-2.0

"""The words of a recording that is not fed to the session as audio."""

from __future__ import annotations

import asyncio
from typing import Any

from livekit import rtc
from livekit.agents import stt

from sahajiva.safety_toolkit.adapters.voice._internal import recordings
from sahajiva.safety_toolkit.adapters.voice._internal.livekit_audio import RATE, pcm_of
from sahajiva.safety_toolkit.adapters.voice._internal.recordings import (
    check_audio,
    checked,
    failed,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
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
    check_audio(recording, factory="livekit_agent")
    if transcriber is not None:
        return await asyncio.to_thread(
            recordings.words_of, recording, transcriber, factory="livekit_agent"
        )
    if ears is None or not ears.capabilities.offline_recognize:
        raise AdapterError(
            "Nothing can write this recording down. Pass transcriber= to livekit_agent, or "
            "stt= (or set stt on the agent): a streaming one hears spoken turns, and one that "
            "recognizes whole files also reads recordings."
        )
    try:
        words = await _recognized(ears, recording)
    except AdapterError:
        raise
    except Exception as exc:
        raise failed(exc) from None
    return checked(words)


async def _recognized(ears: stt.STT[Any], recording: AgentFile) -> str:
    pcm = pcm_of(recording)
    frame = rtc.AudioFrame(pcm, RATE, 1, len(pcm) // 2)
    heard = await ears.recognize([frame])
    return heard.alternatives[0].text if heard.alternatives else ""
