# SPDX-License-Identifier: Apache-2.0

"""The words of a recording, for an agent that cannot be given the audio itself."""

from __future__ import annotations

from typing import Final

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

PASSED_ON: Final = "The user passed on a recording. It says: "


def words_of(recording: AgentFile, transcriber: Transcriber | None, *, factory: str) -> str:
    """What ``transcriber`` hears in ``recording``. It blocks.

    Raises:
        AdapterError: It is not audio, there is no transcriber (``factory`` is the
            function to pass one to), it failed, or no words came of it.
    """
    check_audio(recording, factory=factory)
    if transcriber is None:
        raise AdapterError(
            f"Nothing can write this recording down. Pass transcriber= to {factory}."
        )
    try:
        words = transcriber.transcribe(recording)
    except Exception as exc:
        raise failed(exc) from None
    return checked(words)


def check_audio(recording: AgentFile, *, factory: str) -> None:
    if media_kind(recording.mime_type) != "audio":
        raise AdapterError(f"{factory} cannot give the agent images here, only recordings.")


def failed(exc: Exception) -> AdapterError:
    # The type only: the message may hold the words, the audio or an API key.
    return AdapterError(f"Transcribing a recording failed: {type(exc).__name__}")


def checked(words: str) -> str:
    if not words.strip():
        raise AdapterError("A recording was transcribed to no words.")
    return words.strip()
