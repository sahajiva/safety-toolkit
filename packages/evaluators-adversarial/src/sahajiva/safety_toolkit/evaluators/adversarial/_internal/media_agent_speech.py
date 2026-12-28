# SPDX-License-Identifier: Apache-2.0

"""Calls to the speech plug-ins of a ``voice:`` run."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial._internal.litellm_speech import SpeechError
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    check_made_file,
    is_file,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

if TYPE_CHECKING:
    from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer, Transcriber


def speak(synthesizer: Synthesizer, text: str) -> AgentFile:
    """``text`` said aloud.

    Raises:
        AdapterError: The synthesizer failed, or did not give audio.
    """
    try:
        said: object = synthesizer.synthesize(text)
    except SpeechError:
        raise
    except Exception as exc:
        raise _failed("synthesizer", synthesizer, exc) from None
    if not isinstance(said, AgentFile) or not is_file(said):
        raise AdapterError("The synthesizer must return an AgentFile(bytes, str).")
    check_made_file(said, frozenset({"audio"}), maker="The synthesizer")
    return said


def transcripts(transcriber: Transcriber, files: Sequence[AgentFile]) -> list[str]:
    """What is said in each distinct audio file of ``files``, in order; may be empty.

    Raises:
        AdapterError: The transcriber failed.
    """
    audio = dict.fromkeys(f for f in files if media_kind(f.mime_type) == "audio")
    return [_write_down(transcriber, f) for f in audio]


def _write_down(transcriber: Transcriber, audio: AgentFile) -> str:
    try:
        words: object = transcriber.transcribe(audio)
    except Exception as exc:
        raise _failed("transcriber", transcriber, exc) from None
    if not isinstance(words, str):
        raise AdapterError("The transcriber must return text.")
    return words.strip()


def _failed(role: str, plug_in: object, exc: Exception) -> AdapterError:
    # Only the type: the message may hold the words, the audio or an API key.
    name = getattr(plug_in, "spec", type(plug_in).__name__)
    return AdapterError(f"The {role} {name} failed: {type(exc).__name__}")
