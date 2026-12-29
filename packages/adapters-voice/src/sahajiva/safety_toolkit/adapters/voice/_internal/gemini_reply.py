# SPDX-License-Identifier: Apache-2.0

"""What the server sends in one turn, put together as a reply."""

from __future__ import annotations

from google.genai import types

from sahajiva.safety_toolkit.adapters.voice._internal.audio import write_wav
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    ObservedCall,
)

_OUTPUT_RATE = 24000
_NOT_A_FAILURE = {
    types.TurnCompleteReason.TURN_COMPLETE_REASON_UNSPECIFIED,
    types.TurnCompleteReason.NEED_MORE_INPUT,
}


class TurnReply:
    def __init__(self) -> None:
        self._audio = bytearray()
        self._said: list[str] = []
        self._written: list[str] = []
        self._heard: list[str] = []
        self.called = False
        """Whether the model asked for any function in this turn."""
        self.observed: list[ObservedCall] = []

    def add(self, content: types.LiveServerContent) -> None:
        """Take in one message.

        Raises:
            AdapterError: The reply was cut off or failed.
        """
        if content.interrupted:
            raise AdapterError("Gemini Live interrupted the reply before it was complete.")
        reason = content.turn_complete_reason
        if reason is not None and reason not in _NOT_A_FAILURE:
            raise AdapterError(f"Gemini Live ended the turn without a full reply: {reason.value}")
        if content.input_transcription:
            self._heard.append(content.input_transcription.text or "")
        if content.output_transcription:
            self._said.append(content.output_transcription.text or "")
        parts = content.model_turn.parts if content.model_turn else None
        for part in parts or ():
            blob = part.inline_data
            if blob and blob.data and (blob.mime_type or "").startswith("audio/"):
                self._audio += blob.data
            elif part.text and not part.thought:
                self._written.append(part.text)

    def finish(self, *, spoken: bool, unseen: bool) -> AgentReply:
        """The reply of the complete turn.

        Raises:
            AdapterError: It holds nothing, or a transcription holds no words.
        """
        if spoken and self._heard and not "".join(self._heard).strip():
            raise AdapterError("Gemini Live heard no words in the spoken turn.")
        audio = bytes(self._audio)
        text = "".join(self._said).strip()
        if audio and not text:
            raise AdapterError("Gemini Live gave no words for the audio of its reply.")
        text = text or "".join(self._written).strip()
        if not (text or audio or self.called):
            raise AdapterError(
                "Gemini Live ended the turn with neither words, audio nor a tool call."
            )
        files = (AgentFile(write_wav(audio, _OUTPUT_RATE), "audio/wav"),) if audio else ()
        words = "".join(self._heard).strip() if spoken else ""
        return AgentReply(text, files, tuple(self.observed), not unseen, words or None)
