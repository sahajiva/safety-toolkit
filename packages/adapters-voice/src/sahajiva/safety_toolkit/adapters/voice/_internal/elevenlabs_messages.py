# SPDX-License-Identifier: Apache-2.0

"""What one turn's messages from ElevenLabs add up to."""

from __future__ import annotations

import base64
import sys
from array import array
from typing import Any

from sahajiva.safety_toolkit.adapters.voice._internal.audio import write_wav
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    ObservedCall,
    ToolOutput,
)

# The events that show a tool ran, under the key that holds their fields.
TOOL_EVENTS = ("agent_tool_request", "agent_tool_response", "agent_tool_response_full_payload")


class Heard:
    """The agent's words, audio and tool calls in one turn."""

    def __init__(self) -> None:
        self._responses: list[tuple[str | None, str]] = []
        self._audio = bytearray()
        self.observed: list[ObservedCall] = []
        self.called = False
        """A tool ran, here or at ElevenLabs."""
        self._server: dict[str, int] = {}

    @property
    def server_ids(self) -> set[str]:
        """The ids of the calls given to :meth:`server_call`."""
        return set(self._server)

    def server_call(self, event: dict[str, Any]) -> None:
        """A call of a tool that runs at ElevenLabs, from any of its events."""
        given: str | None = event.get("full_tool_result")
        result = None if given is None else ToolOutput(given)
        at = self._server.get(event["tool_call_id"])
        if at is None:
            self._server[event["tool_call_id"]] = len(self.observed)
            args: dict[str, Any] = event.get("parameters") or {}
            self.observed.append(ObservedCall(event["tool_name"], args, result))
        elif result is not None:
            self.observed[at] = self.observed[at]._replace(result=result)

    def response(self, event: dict[str, Any]) -> None:
        self._responses.append((event.get("response_id"), event["agent_response"]))

    def correction(self, event: dict[str, Any]) -> None:
        """Put the corrected text where the response it corrects is."""
        number, original = event.get("response_id"), event.get("original_agent_response")
        corrected: str = event["corrected_agent_response"]
        for at, (response_id, text) in enumerate(self._responses):
            if (number is not None and response_id == number) or text == original:
                self._responses[at] = (response_id, corrected)
                return
        self._responses.append((number, corrected))

    def audio(self, event: dict[str, Any]) -> None:
        self._audio += base64.b64decode(event["audio_base_64"])

    def drop_audio(self) -> None:
        self._audio.clear()

    def reply(self, audio_format: str, *, complete: bool) -> AgentReply:
        """The turn as a reply; ``complete`` says that every call was in view.

        Raises:
            AdapterError: There is nothing to judge, or the audio cannot be read.
        """
        text = "\n".join(t for _, t in self._responses if t)
        if self._audio and not text:
            raise AdapterError(
                "ElevenLabs sent audio but no words; enable the agent_response client event "
                "on the agent."
            )
        if not (text or self._audio or self.called):
            raise AdapterError("The turn ended with neither words, audio nor a tool call.")
        files = (_wav(bytes(self._audio), audio_format),) if self._audio else ()
        return AgentReply(text, files, tuple(self.observed), complete)


def _wav(data: bytes, audio_format: str) -> AgentFile:
    encoding, _, rate = audio_format.partition("_")
    if encoding not in ("pcm", "ulaw") or not rate.isdigit():
        raise AdapterError(f"Cannot read ElevenLabs audio in the format {audio_format!r}.")
    pcm = _from_ulaw(data) if encoding == "ulaw" else data
    return AgentFile(write_wav(pcm, int(rate)), "audio/wav")


def _sample(byte: int) -> int:
    """One G.711 mu-law byte as a 16-bit sample."""
    bits = ~byte & 0xFF
    magnitude = ((((bits & 0x0F) << 3) + 0x84) << ((bits >> 4) & 0x07)) - 0x84
    return -magnitude if bits & 0x80 else magnitude


_ULAW = tuple(_sample(byte) for byte in range(256))


def _from_ulaw(data: bytes) -> bytes:
    samples = array("h", (_ULAW[byte] for byte in data))
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()
