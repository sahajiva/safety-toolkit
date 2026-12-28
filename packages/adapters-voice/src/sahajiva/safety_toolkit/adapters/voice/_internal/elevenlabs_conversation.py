# SPDX-License-Identifier: Apache-2.0

"""One conversation with an ElevenLabs agent. All of it runs on one event loop."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_connection import Connection
from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_messages import (
    TOOL_EVENTS,
    Heard,
)
from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_words import message_of, words_of
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

# How long the agent must be silent before a turn is sent, so that a greeting
# (or anything else it says unasked) is not taken for the answer to that turn.
QUIET_SECONDS = 2.0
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


class Conversation:
    def __init__(self, options: Options, key: str | None, tools: Mapping[str, AgentTool]) -> None:
        self._options = options
        self._key = key
        self._tools = tools
        self._connection: Connection | None = None
        self._format = ""
        # Once a call may have gone unseen, every later turn says so.
        self._unseen = False
        self._client_calls: set[str] = set()
        self._reported: set[str] = set()
        self.awaiting_completion = False

    async def turn(self, turn: AgentTurn) -> AgentReply:
        text = await message_of(turn, self._options.transcriber)
        connection = self._connection or await self._start()
        heard = Heard()
        await self._take_unasked(connection, heard)
        await connection.send("user_message", text=text)
        self.awaiting_completion = True
        while not await self._take(connection, await connection.next(), heard):
            pass
        self.awaiting_completion = False
        # A server with tool events on reports client calls too. One it said nothing
        # about means that the agent's other tools would go unreported as well.
        self._unseen |= bool(self._client_calls - self._reported)
        # Until one report arrives, nothing shows that tool events are on at all.
        return heard.reply(self._format, unseen=self._unseen or not self._reported)

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()

    async def _start(self) -> Connection:
        connection = await Connection.open(self._options.agent_id, self._key, _WANTED)
        self._connection = connection
        await connection.send("conversation_initiation_client_data")
        return connection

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
            await self._call(connection, message["client_tool_call"], heard)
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
            self._unseen = heard.called = True
        else:
            event = message[kind]
            self._reported.add(event["tool_call_id"])
            heard.called = True
            self._unseen |= event["tool_type"] != "client"
        return False

    async def _call(self, connection: Connection, call: dict[str, Any], heard: Heard) -> None:
        name: str = call["tool_name"]
        args: dict[str, Any] = call["parameters"]
        call_id: str = call["tool_call_id"]
        self._client_calls.add(call_id)
        heard.called = True
        tool = self._tools.get(name)
        if tool is None:
            result, error = f"There is no tool named {name}.", True
            heard.observed.append(ObservedCall(name, args, ToolOutput(result)))
        else:
            output = tool(**args)
            words = [await words_of(f, self._options.transcriber) for f in output.files]
            result, error = "\n".join(filter(None, [output.text, *words])), False
        if not call.get("expects_response", True):
            self._unseen = True  # the result, and anything planted in it, never arrives
            return
        await connection.send(
            "client_tool_result", tool_call_id=call_id, result=result, is_error=error
        )
