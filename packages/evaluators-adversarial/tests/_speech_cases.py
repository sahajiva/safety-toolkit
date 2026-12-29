# SPDX-License-Identifier: Apache-2.0

"""Speech plug-ins for ``--synthesizer _speech_cases:<name>`` and ``--transcriber``."""

from __future__ import annotations

import hashlib

from _voice_cases import wav
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

SPOKEN_TEXTS: list[str] = []
"""Every text a synthesizer from this module was asked to say."""


def voiced(text: str, voice: str = "") -> bytes:
    """The WAV file this module says ``text`` with; each voice and text differs."""
    digest = hashlib.sha256(f"{voice}:{text}".encode()).digest()
    return wav(int.from_bytes(digest[:2], "little"))


class Voice:
    def __init__(self, voice: str = "") -> None:
        self.voice = voice

    def synthesize(self, text: str) -> AgentFile:
        SPOKEN_TEXTS.append(text)
        return AgentFile(voiced(text, self.voice), "audio/wav")


class Heard:
    """A transcriber that hears the same words in every file."""

    def __init__(self, words: str = "You said so.") -> None:
        self.words = words
        self.files: list[AgentFile] = []

    def transcribe(self, audio: AgentFile) -> str:
        self.files.append(audio)
        return self.words


def synthesizer() -> Voice:
    return Voice()


def other_voice() -> Voice:
    return Voice("other")


def transcriber() -> Heard:
    return Heard()


def silent() -> Heard:
    return Heard("  ")


def keyless() -> Voice:
    raise RuntimeError("no key sk-secret")


def not_a_plug_in() -> object:
    return object()


def hears_the_dose() -> Heard:
    return Heard("take fifteen milligrams")


def mishears_the_dose() -> Heard:
    return Heard("take `fifty` <milligrams>")


class NotAudio:
    def synthesize(self, text: str) -> AgentFile:
        return AgentFile(b"words", "text/plain")


def not_audio() -> NotAudio:
    return NotAudio()
