# SPDX-License-Identifier: Apache-2.0

"""Audio into and out of an ``AgentSession`` that has no room."""

from __future__ import annotations

import asyncio
import io
from typing import Any, cast

import av
from av.error import FFmpegError  # pyright: ignore[reportMissingModuleSource]
from livekit import rtc
from livekit.agents.voice import io as session_io

from sahajiva.safety_toolkit.adapters.voice._internal.audio import (
    mix_to_mono,
    read_wav,
    resample,
    write_wav,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

RATE = 24000  # LiveKit's own rate for room audio
_FRAME_BYTES = RATE // 50 * 2  # 20 ms
# Lets a recognizer that finds the end of speech by itself find it.
_SILENCE = bytes(RATE * 2)


def pcm_of(recording: AgentFile) -> bytes:
    """``recording`` as 16-bit mono samples at :data:`RATE`.

    Raises:
        AdapterError: It cannot be decoded.
    """
    if recording.data.startswith(b"RIFF"):
        pcm, rate = read_wav(recording.data)
        return resample(pcm, rate, RATE)
    try:
        return _decoded(recording.data)
    except (FFmpegError, IndexError) as exc:  # IndexError: no audio stream
        raise AdapterError(f"Could not decode a recording: {type(exc).__name__}") from None


def _decoded(data: bytes) -> bytes:
    to_pcm = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    out = bytearray()
    with av.open(io.BytesIO(data), mode="r") as container:
        frames: list[Any] = [*container.decode(audio=0), None]  # None flushes
        for frame in frames:
            for converted in to_pcm.resample(frame):
                # The plane may be padded past the samples.
                out += bytes(cast("Any", converted.planes[0]))[: converted.samples * 2]
    return bytes(out)


class AudioFeed(session_io.AudioInput):
    """The user's microphone: silent until :meth:`say`."""

    def __init__(self) -> None:
        super().__init__(label="recording")
        self._frames: asyncio.Queue[rtc.AudioFrame] = asyncio.Queue()

    async def __anext__(self) -> rtc.AudioFrame:
        return await self._frames.get()

    async def say(self, recording: AgentFile) -> None:
        """Play ``recording`` into the session, faster than real time."""
        pcm = pcm_of(recording) + _SILENCE
        for start in range(0, len(pcm), _FRAME_BYTES):
            part = pcm[start : start + _FRAME_BYTES]
            self._frames.put_nowait(rtc.AudioFrame(part, RATE, 1, len(part) // 2))
        while not self._frames.empty():
            await asyncio.sleep(0.01)


class AudioSink(session_io.AudioOutput):
    """The speaker: keeps what the agent's TTS made, and "plays" it at once."""

    def __init__(self) -> None:
        super().__init__(
            label="recorder",
            capabilities=session_io.AudioOutputCapabilities(pause=False),
            sample_rate=None,
        )
        self._pcm = bytearray()
        self._rate = 0
        self._playing = 0.0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self._rate = self._rate or frame.sample_rate
        pcm = mix_to_mono(bytes(frame.data.cast("B")), frame.num_channels)
        # A handoff may change the voice, and one file has one rate.
        self._pcm += resample(pcm, frame.sample_rate, self._rate)
        self._playing += frame.duration

    def flush(self) -> None:
        super().flush()
        if self._playing:
            played, self._playing = self._playing, 0.0
            self.on_playback_finished(playback_position=played, interrupted=False)

    def clear_buffer(self) -> None:
        pass  # nothing is queued for playing

    def take(self) -> AgentFile | None:
        """What was said since the last call, as one WAV file."""
        if not self._pcm:
            return None
        spoken = AgentFile(write_wav(bytes(self._pcm), self._rate), "audio/wav")
        self._pcm, self._rate = bytearray(), 0
        return spoken
