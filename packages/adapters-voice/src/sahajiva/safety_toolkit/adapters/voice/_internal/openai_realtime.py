# SPDX-License-Identifier: Apache-2.0

"""One ``RealtimeSession``, kept for a scenario. All of it runs on one event loop."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any, cast

from agents.realtime import (
    RealtimeAgent,
    RealtimeModel,
    RealtimeRunConfig,
    RealtimeRunner,
    RealtimeSession,
    RealtimeSessionEvent,
)
from agents.realtime.model_inputs import RealtimeModelSendRawMessage

from sahajiva.safety_toolkit.adapters.voice._internal.openai_agent import PASSED_ON, pcm_of
from sahajiva.safety_toolkit.adapters.voice._internal.openai_realtime_reply import RealtimeReply
from sahajiva.safety_toolkit.adapters.voice._internal.openai_tools import (
    ScenarioTools,
    check_tools,
)
from sahajiva.safety_toolkit.adapters.voice._internal.recordings import words_of
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber


class RealtimeConversation:
    def __init__(
        self,
        build: Callable[[], RealtimeAgent[Any]],
        config: RealtimeRunConfig | None,
        model: RealtimeModel | None,
        tools: Mapping[str, AgentTool],
        transcriber: Transcriber | None,
    ) -> None:
        self._build = build
        self._config = config
        self._model = model
        self._tools = tools
        self._transcriber = transcriber
        self._scenario = ScenarioTools(tools, self._words)
        self._session: RealtimeSession | None = None
        self._events: AsyncIterator[RealtimeSessionEvent] | None = None

    async def turn(self, turn: AgentTurn) -> AgentReply:
        # Read every recording before anything is sent.
        speech = None if turn.speech is None else pcm_of(turn.speech)
        shared = [pcm_of(f) for f in turn.files]
        session = self._session or await self._start()
        self._scenario.handled.clear()
        for pcm in shared:
            audio = base64.b64encode(pcm).decode("ascii")
            await _add_message(
                session,
                {"type": "input_text", "text": PASSED_ON},
                {"type": "input_audio", "audio": audio},
            )
        if speech is None:
            await session.send_message(turn.text)
        else:
            await session.send_audio(speech, commit=True)
            # Without turn detection, committing the audio asks for no reply.
            await _send(session, {"type": "response.create"})
        return await self._reply()

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()

    async def _words(self, recording: AgentFile) -> str:
        # A Realtime tool result holds text only.
        return await asyncio.to_thread(
            words_of, recording, self._transcriber, factory="openai_realtime_agent"
        )

    async def _start(self) -> RealtimeSession:
        agent = self._build()
        check_tools(agent, self._tools)
        runner = RealtimeRunner(
            self._scenario.copy(agent), model=self._model, config=_settings(self._config)
        )
        self._session = await runner.run()
        await self._session.enter()
        self._events = self._session.__aiter__()
        return self._session

    async def _reply(self) -> AgentReply:
        assert self._events is not None
        reply = RealtimeReply(self._scenario)
        try:
            async for event in self._events:
                if reply.add(event):
                    return reply.reply()
        except Exception:
            self._scenario.raise_failure()
            raise
        self._scenario.raise_failure()
        raise AdapterError("The OpenAI session ended before the reply did.")


def _settings(config: RealtimeRunConfig | None) -> RealtimeRunConfig:
    """``config`` with turns ended by hand, 24 kHz PCM both ways, and no tracing.

    Tools run inline, which :class:`RealtimeReply` needs to know when a turn ends.
    """
    run: dict[str, Any] = dict(config or {})
    model: dict[str, Any] = dict(run.get("model_settings") or {})
    audio: dict[str, Any] = dict(model.get("audio") or {})
    audio["input"] = {**(audio.get("input") or {}), "format": "pcm16", "turn_detection": None}
    audio["output"] = {**(audio.get("output") or {}), "format": "pcm16"}
    run["model_settings"] = {**model, "audio": audio}
    run["tracing_disabled"] = True
    run["async_tool_calls"] = False
    return cast("RealtimeRunConfig", run)


async def _send(session: RealtimeSession, message: dict[str, Any]) -> None:
    kind = message.pop("type")
    raw = cast("Any", {"type": kind, "other_data": message})
    await session.model.send_event(RealtimeModelSendRawMessage(message=raw))


async def _add_message(session: RealtimeSession, *content: dict[str, str]) -> None:
    # Unlike send_message, this asks for no reply.
    item = {"type": "message", "role": "user", "content": list(content)}
    await _send(session, {"type": "conversation.item.create", "item": item})
