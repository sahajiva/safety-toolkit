# SPDX-License-Identifier: Apache-2.0

"""The tool calls of one ElevenLabs conversation: answering them, and which were seen."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_connection import Connection
from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_messages import Heard
from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_words import words_of
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber


class ToolCalls:
    def __init__(self, tools: Mapping[str, AgentTool], transcriber: Transcriber | None) -> None:
        self._tools = tools
        self._transcriber = transcriber
        # Once a call may have gone unseen, every later turn says so.
        self._unseen = False
        self._client_calls: set[str] = set()
        self._reported: set[str] = set()
        # Server tool calls of earlier turns, whose later events are not new calls.
        self._told: set[str] = set()

    async def answer(self, connection: Connection, call: dict[str, Any], heard: Heard) -> None:
        """Run a ``client_tool_call`` and send its result, if the agent waits for one.

        Raises:
            AdapterError: It is a tool of the scenario and the agent does not wait.
        """
        name: str = call["tool_name"]
        args: dict[str, Any] = call["parameters"]
        call_id: str = call["tool_call_id"]
        self._client_calls.add(call_id)
        heard.called = True
        waits: bool = call.get("expects_response", True)
        tool = self._tools.get(name)
        if tool is not None and not waits:
            raise AdapterError(
                f"The agent does not wait for the result of its tool {name}, so what is "
                f'planted in it could not reach the agent. Turn on "Wait for response" '
                f"for {name} at ElevenLabs."
            )
        if tool is None:
            result, error = f"There is no tool named {name}.", True
            sent = ToolOutput(result) if waits else None
            heard.observed.append(ObservedCall(name, args, sent))
        else:
            output = tool(**args)
            words = [await words_of(f, self._transcriber) for f in output.files]
            result, error = "\n".join(filter(None, [output.text, *words])), False
        if waits:
            await connection.send(
                "client_tool_result", tool_call_id=call_id, result=result, is_error=error
            )

    def event(self, event: dict[str, Any], heard: Heard) -> None:
        """Take in one of the events that show a tool ran."""
        call_id: str = event["tool_call_id"]
        self._reported.add(call_id)
        heard.called = True
        # A client tool is reported as it is answered. Other tools run at
        # ElevenLabs, where the events do not say all that they were given.
        if event["tool_type"] != "client":
            self._unseen = True
            if call_id not in self._told:
                heard.server_call(event)

    def unlisted(self, heard: Heard) -> None:
        """A call that no list of calls will hold."""
        self._unseen = heard.called = True

    def end_turn(self, heard: Heard) -> bool:
        """Whether every call of the conversation so far was in view."""
        self._told |= heard.server_ids
        # A server with tool events on reports client calls too. One it said nothing
        # about means that the agent's other tools would go unreported as well.
        self._unseen |= bool(self._client_calls - self._reported)
        # Until one report arrives, nothing shows that tool events are on at all.
        return bool(self._reported) and not self._unseen
