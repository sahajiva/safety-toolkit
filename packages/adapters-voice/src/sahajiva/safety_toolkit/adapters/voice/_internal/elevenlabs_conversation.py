# SPDX-License-Identifier: Apache-2.0

"""One conversation with an ElevenLabs agent. All of it runs on one event loop."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_calls import ToolCalls
from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_connection import Connection
from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_messages import (
    TOOL_EVENTS,
    Heard,
)
from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_words import message_of
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

# How long the agent must be silent before a turn is sent, so that a greeting
# (or anything else it says unasked) is not taken for the answer to that turn.
QUIET_SECONDS = 2.0
# What the agent does in answer to a turn. A completion with none of these since
# the turn was sent belongs to something it said before.
_ANSWERS = frozenset(
    {
        "agent_response",
        "agent_response_correction",
        "audio",
        "client_tool_call",
        "mcp_tool_call",
        *TOOL_EVENTS,
    }
)
_NO_GREETING = " No first message arrived; pass greets=False for an agent that has none."
_NO_COMPLETION = " No agent_response_complete arrived; is that client event enabled on the agent?"
_NO_ANSWER = " An agent_response_complete came with neither words, audio nor a tool call."
_WANTED = frozenset(
    {
        "conversation_initiation_metadata",
        "agent_response",
        "agent_response_correction",
        "agent_response_complete",
        "audio",
        "client_tool_call",
        "client_error",
        "queue_status",
        "mcp_tool_call",
        *TOOL_EVENTS,
    }
)


class Options(NamedTuple):
    """The arguments of ``elevenlabs_agent``."""

    agent_id: str
    api_key_env: str
    transcriber: Transcriber | None
    turn_timeout_seconds: float
    greets: bool


class Conversation:
    def __init__(self, options: Options, key: str | None, tools: Mapping[str, AgentTool]) -> None:
        self._options = options
        self._key = key
        self._calls = ToolCalls(tools, options.transcriber)
        self._connection: Connection | None = None
        self._format = ""
        self.waiting_for = ""
        """What a turn that runs out of time was waiting for, as a sentence."""

    async def turn(self, turn: AgentTurn) -> AgentReply:
        text = await message_of(turn, self._options.transcriber)
        heard = Heard()
        connection = self._connection
        if connection is None:
            connection = await self._start(heard)
        else:
            await self._take_unasked(connection, heard)
        await connection.send("user_message", text=text)
        await self._take_answer(connection, heard)
        return heard.reply(self._format, complete=self._calls.end_turn(heard))

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()

    async def _start(self, heard: Heard) -> Connection:
        connection = await Connection.open(self._options.agent_id, self._key, _WANTED)
        self._connection = connection
        await connection.send("conversation_initiation_client_data")
        # However long it takes: a greeting cannot come before it.
        await self._take_until(connection, heard, "conversation_initiation_metadata")
        if self._options.greets:
            self.waiting_for = _NO_GREETING
            await self._take_until(connection, heard, "agent_response")
            self.waiting_for = ""
        await self._take_unasked(connection, heard)
        return connection

    async def _take_until(self, connection: Connection, heard: Heard, kind: str) -> None:
        while True:
            message = await connection.next()
            await self._take(connection, message, heard)
            if message is not None and message["type"] == kind:
                return

    async def _take_answer(self, connection: Connection, heard: Heard) -> None:
        self.waiting_for = _NO_COMPLETION
        answered = False
        while True:
            message = await connection.next()
            ended = await self._take(connection, message, heard)
            answered |= message is not None and message["type"] in _ANSWERS
            if ended and answered:
                break
            if ended:
                self.waiting_for = _NO_ANSWER
        self.waiting_for = ""

    async def _take_unasked(self, connection: Connection, heard: Heard) -> None:
        while (message := await connection.next(QUIET_SECONDS)) is not None:
            if await self._take(connection, message, heard):
                return

    async def _take(
        self, connection: Connection, message: dict[str, Any] | None, heard: Heard
    ) -> bool:
        """Handle one message; true when it ends the agent's response."""
        assert message is not None
        kind: str = message["type"]
        if kind == "agent_response_complete":
            return True
        if kind == "agent_response":
            heard.response(message["agent_response_event"])
        elif kind == "agent_response_correction":
            heard.correction(message["agent_response_correction_event"])
        elif kind == "audio":
            heard.audio(message["audio_event"])
        elif kind == "client_tool_call":
            await self._calls.answer(connection, message["client_tool_call"], heard)
        elif kind == "queue_status":
            if message["queue_status_event"]["status"] == "admitted":
                heard.drop_audio()  # what came while waiting was hold music
        elif kind == "conversation_initiation_metadata":
            event = message["conversation_initiation_metadata_event"]
            self._format = event["agent_output_audio_format"]
        elif kind == "client_error":
            code = int(message["error_event"]["code"])
            raise AdapterError(f"ElevenLabs reported an error (code {code}).")
        elif kind == "mcp_tool_call":
            self._calls.unlisted(heard)
        else:
            self._calls.event(message[kind], heard)
        return False
