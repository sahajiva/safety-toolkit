# SPDX-License-Identifier: Apache-2.0

"""The events of one realtime turn, until it is over, as the reply."""

from __future__ import annotations

from typing import Any, cast

from agents.realtime import RealtimeSessionEvent

from sahajiva.safety_toolkit.adapters.voice._internal.audio import write_wav
from sahajiva.safety_toolkit.adapters.voice._internal.openai_agent import NEEDS_APPROVAL, RATE
from sahajiva.safety_toolkit.adapters.voice._internal.openai_tools import (
    ScenarioTools,
    arguments_of,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    ObservedCall,
    ToolOutput,
)

_FAILED = ("failed", "cancelled", "incomplete")


class RealtimeReply:
    """A turn with a tool call has several responses; it ends after one without any.

    This rests on tools running inline: every result is then sent before the
    server is asked for the next response.
    """

    def __init__(self, tools: ScenarioTools) -> None:
        self._tools = tools
        self._calls: dict[str, tuple[str, str]] = {}
        self._results: dict[str, str] = {}
        self._called = False  # in the current response
        self._words: dict[str, str] = {}
        self._pcm = bytearray()
        self._committed: str | None = None
        self._heard: str | None = None

    def add(self, event: RealtimeSessionEvent) -> bool:
        """Take one event in, and say whether the turn is over.

        Raises:
            AdapterError: The turn failed, and what there is of it is no answer.
        """
        self._tools.raise_failure()
        if event.type == "raw_model_event":
            self._add_model_event(event.data)
        elif event.type == "audio":
            self._pcm += event.audio.data
        elif event.type == "tool_end":
            self._results[cast("Any", event).call_id] = str(event.output)
        elif event.type == "tool_approval_required":
            raise AdapterError(NEEDS_APPROVAL)
        elif event.type == "guardrail_tripped":
            raise AdapterError("An output guardrail of the agent stopped the reply.")
        elif event.type == "error":
            # The type only: the message may hold the words or an API key.
            raise AdapterError(f"OpenAI reported an error: {type(event.error).__name__}")
        elif event.type == "agent_end":
            return not self._called
        return False

    def reply(self) -> AgentReply:
        """The words, the audio and the calls the sandbox did not see.

        Raises:
            AdapterError: The turn had none of them.
        """
        text = "\n".join(filter(None, self._words.values()))
        if not (text or self._pcm or self._calls):
            raise AdapterError("OpenAI ended the turn without words, audio or a tool call.")
        files = (AgentFile(write_wav(bytes(self._pcm), RATE), "audio/wav"),) if self._pcm else ()
        observed = tuple(
            ObservedCall(
                name,
                arguments_of(raw),
                ToolOutput(self._results[call_id]) if call_id in self._results else None,
            )
            for call_id, (name, raw) in self._calls.items()
            if call_id not in self._tools.handled
        )
        return AgentReply(text, files, observed, not self._tools.unlisted, self._heard)

    def _add_model_event(self, data: Any) -> None:
        if data.type == "turn_started":
            self._called = False
        elif data.type == "function_call":
            self._called = True
            self._calls.setdefault(data.call_id, (data.name, data.arguments))
        elif data.type in ("transcript_delta", "output_text_delta"):
            self._words[data.item_id] = self._words.get(data.item_id, "") + data.delta
        elif data.type == "input_audio_transcription_completed":
            # Only of this turn's audio: a late one of an earlier turn is not it.
            if data.item_id == self._committed:
                self._heard = data.transcript.strip() or None
        elif data.type == "raw_server_event":
            self._add_server_event(data.data)

    def _add_server_event(self, data: Any) -> None:
        if data.get("type") == "input_audio_buffer.committed":
            self._committed = data.get("item_id")
        elif data.get("type") == "response.done":
            status = (data.get("response") or {}).get("status")
            if status in _FAILED:
                raise AdapterError(f"OpenAI ended a response as {status}.")
