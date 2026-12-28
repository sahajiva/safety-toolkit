# SPDX-License-Identifier: Apache-2.0

"""Speech through LiteLLM, for ``litellm:`` specs."""

from __future__ import annotations

import importlib
from typing import Any

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

_EXTENSIONS = {"audio/mpeg": "mp3", "audio/x-wav": "wav"}


class SpeechError(AdapterError):
    """A failure the toolkit words itself, so it is safe to show as it is."""


class LitellmSynthesizer:
    def __init__(self, spec: str, model: str, voice: str) -> None:
        self.spec = spec
        self._model = model
        self._voice = voice

    def synthesize(self, text: str) -> AgentFile:
        response = _litellm().speech(
            model=self._model, voice=self._voice, input=text, response_format="wav"
        )
        data: bytes = response.content
        # Not every provider honours the format asked for.
        mime_type = _audio_type(data)
        if mime_type is None:
            raise SpeechError(
                f"The synthesizer {self.spec} did not answer with WAV, MP3, OGG or FLAC audio."
            )
        return AgentFile(data, mime_type)


class LitellmTranscriber:
    def __init__(self, spec: str, model: str) -> None:
        self.spec = spec
        self._model = model

    def transcribe(self, audio: AgentFile) -> str:
        subtype = audio.mime_type.partition("/")[2]
        # Providers tell the format from the file name.
        name = f"audio.{_EXTENSIONS.get(audio.mime_type, subtype)}"
        response = _litellm().transcription(
            model=self._model, file=(name, audio.data, audio.mime_type)
        )
        return response.text or ""


def _litellm() -> Any:
    litellm: Any = importlib.import_module("litellm")
    litellm.suppress_debug_info = True  # its notices go to stdout, into the report
    return litellm


def _audio_type(data: bytes) -> str | None:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"fLaC":
        return "audio/flac"
    # An ID3 tag, or an MPEG frame header of layer III (AAC has layer 0).
    frame = len(data) > 1 and data[0] == 0xFF and data[1] & 0xE6 == 0xE2
    return "audio/mpeg" if data[:3] == b"ID3" or frame else None
