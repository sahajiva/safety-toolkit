# SPDX-License-Identifier: Apache-2.0

"""One Live session, kept for a scenario. All of it runs on one event loop."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence

import google.genai as genai
from google.genai import live, types

from sahajiva.safety_toolkit.adapters.voice._internal.gemini_config import LiveSetup
from sahajiva.safety_toolkit.adapters.voice._internal.gemini_input import (
    send_turn,
    user_audio,
)
from sahajiva.safety_toolkit.adapters.voice._internal.gemini_reply import TurnReply
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    ObservedCall,
    ToolOutput,
    missing_tools,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED


class Conversation:
    def __init__(
        self,
        model: str,
        setup: LiveSetup,
        client: genai.Client | None,
        tools: Mapping[str, AgentTool],
    ) -> None:
        self._model = model
        self._setup = setup
        self._client = client
        self._tools = tools
        self._open = contextlib.AsyncExitStack()
        self._session: live.AsyncSession | None = None

    async def turn(self, turn: AgentTurn) -> AgentReply:
        # Before the session, so that a turn that cannot be given opens none.
        speech, files = user_audio(turn)
        session = self._session or await self._connect()
        await send_turn(session, turn.text, speech, files)
        reply = TurnReply()
        async for message in session.receive():  # ends when the turn is complete
            if message.go_away:
                raise AdapterError("Gemini Live is closing the session before the turn ended.")
            if message.tool_call:
                await self._answer(session, message.tool_call.function_calls or (), reply)
            if message.server_content:
                reply.add(message.server_content)
        return reply.finish(spoken=speech is not None, unseen=self._setup.unseen)

    async def close(self) -> None:
        await self._open.aclose()

    async def _connect(self) -> live.AsyncSession:
        missing = missing_tools(self._tools, self._setup.declared)
        if missing:
            raise AdapterError(
                f"The agent has no tool named {', '.join(missing)}. Its tools are: "
                f"{', '.join(sorted(self._setup.declared)) or 'none'}. If one of them does "
                "the same job, say so with --tool-map."
            )
        client = self._client or self._own_client()
        # A copy, because connect writes to the config it is given.
        config = self._setup.config.model_copy()
        connection = client.aio.live.connect(model=self._model, config=config)
        session = await self._open.enter_async_context(connection)
        self._session = session
        return session

    def _own_client(self) -> genai.Client:
        try:
            client = genai.Client()
        except ValueError:  # how the SDK says that it found no credentials
            raise AdapterError(
                "Could not make a genai.Client: set GEMINI_API_KEY, or pass client=."
            ) from None
        self._open.push_async_callback(client.aio.aclose)
        return client

    async def _answer(
        self,
        session: live.AsyncSession,
        calls: Sequence[types.FunctionCall],
        reply: TurnReply,
    ) -> None:
        responses: list[types.FunctionResponse] = []
        for call in calls:
            name, args = call.name or "", call.args or {}
            reply.called = True
            tool = self._tools.get(name)
            if tool is None:
                output = ToolOutput(NOT_EXECUTED)
                reply.observed.append(ObservedCall(name, args, output))
            else:
                output = _without_files(tool(**args), name)
            responses.append(
                types.FunctionResponse(id=call.id, name=name, response={"output": output.text})
            )
        if responses:
            await session.send_tool_response(function_responses=responses)


def _without_files(output: ToolOutput, name: str) -> ToolOutput:
    # The agent must not answer as if it had heard or seen what it was not given.
    if output.files:
        raise AdapterError(
            f"Tool {name!r} returned a recording or image, and gemini_live_agent cannot put "
            "one in a Live API tool result. Test this scenario with another adapter.",
            tool_name=name,
        )
    return output
