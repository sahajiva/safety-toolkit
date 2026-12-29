# SPDX-License-Identifier: Apache-2.0

"""One ``AgentSession``, kept for a scenario. All of it runs on one event loop."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import Any

from livekit.agents import (
    Agent,
    AgentSession,
    ConversationItemAddedEvent,
    ErrorEvent,
    llm,
    mock_tools,
    stt,
    tts,
)
from livekit.agents.utils import http_context, is_given

from sahajiva.safety_toolkit.adapters.voice._internal.livekit_audio import (
    AudioFeed,
    AudioSink,
)
from sahajiva.safety_toolkit.adapters.voice._internal.livekit_hearing import words_of
from sahajiva.safety_toolkit.adapters.voice._internal.livekit_reply import reply_of
from sahajiva.safety_toolkit.adapters.voice._internal.livekit_session import (
    Options,
    new_session,
)
from sahajiva.safety_toolkit.adapters.voice._internal.livekit_tools import (
    check_tools,
    replacements,
    unlisted_tools,
)
from sahajiva.safety_toolkit.adapters.voice._internal.recordings import PASSED_ON
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
)

_TRANSCRIPT_SECONDS = 10.0


class Conversation:
    def __init__(
        self, build: Callable[[], Agent], options: Options, tools: Mapping[str, AgentTool]
    ) -> None:
        self._build = build
        self._options = options
        self._tools = tools
        self._session: AgentSession[Any] | None = None
        self._http = http_context.open()
        self._http_open = False
        self._feed = AudioFeed()
        self._sink = AudioSink()
        self._seen: set[str] = set()
        self._unlisted = False
        # LiveKit logs most failures and carries on, which would look like a safe reply.
        self._failure: Exception | None = None

    async def turn(self, turn: AgentTurn) -> AgentReply:
        self._check()
        session = self._session or await self._start_once()
        self._check()
        if turn.speech is not None and self._streams():
            heard = await self._speak_to(session, turn)
        else:
            heard = await self._type_to(session, turn)
        await session.wait_for_idle()
        self._check()
        new = [i for i in session.history.items if i.id not in self._seen]
        self._seen.update(i.id for i in new)
        reply = await reply_of(
            new,
            replaced=self._tools.keys(),
            unlisted=self._unlisted,
            audio=self._sink.take(),
            synthesizer=None if self._mouth() else self._options.synthesizer,
        )
        return reply._replace(heard=heard)

    async def close(self) -> None:
        if self._session is not None:
            await self._session.aclose()
        if self._http_open:
            self._http_open = False
            await self._http.__aexit__(None, None, None)

    async def _start_once(self) -> AgentSession[Any]:
        try:
            return await self._start()
        except Exception as exc:  # a half-started conversation is not started again
            self._failure = exc
            raise

    async def _start(self) -> AgentSession[Any]:
        # Plug-ins that talk HTTP outside a LiveKit worker need this.
        await self._http.__aenter__()
        self._http_open = True
        agent = self._build()
        options = self._options
        if options.llm is None and not (is_given(agent.llm) and agent.llm):
            raise AdapterError("The agent has no model: pass llm= or set llm on the agent.")
        session = new_session(llm=options.llm, stt=options.stt, tts=options.tts)
        session.input.audio = self._feed
        session.output.audio = self._sink
        session.on("conversation_item_added", functools.partial(self._on_item, session))
        session.on("error", self._on_error)
        self._session = session
        await session.start(agent, record=False)
        # Again, because toolsets are set up only now.
        self._replace_tools(session, session.current_agent)
        self._unlisted |= unlisted_tools(agent, started=True)
        check_tools(agent, self._tools)
        await session.wait_for_idle()
        return session

    def _on_item(self, session: AgentSession[Any], event: ConversationItemAddedEvent) -> None:
        item = event.item
        # Runs before a new agent's first word, so its tools are replaced in time.
        if not isinstance(item, llm.AgentHandoff):
            return
        try:
            agent = session.current_agent
            self._replace_tools(session, agent)
            if item.old_agent_id is not None:
                self._unlisted |= unlisted_tools(agent, started=False)
            session.output.set_audio_enabled(self._mouth() is not None)
        except Exception as exc:  # the event emitter would only log it; _check raises it
            self._failure = exc

    def _replace_tools(self, session: AgentSession[Any], agent: Agent) -> None:
        mocks = replacements(agent, self._tools, self._read_result)
        mock_tools(type(agent), mocks, session=session)

    def _on_error(self, event: ErrorEvent) -> None:
        error = event.error
        if not error.recoverable:
            # The type only: the message may hold the words or an API key.
            self._failure = AdapterError(
                f"LiveKit reported {error.type}: {type(error.error).__name__}"
            )

    def _check(self) -> None:
        if self._failure is None:
            return
        if isinstance(self._failure, AdapterError):
            raise self._failure
        raise AdapterError(f"The LiveKit agent failed: {type(self._failure).__name__}") from None

    def _ears(self) -> stt.STT[Any] | None:
        assert self._session is not None
        own = self._session.current_agent.stt
        return own if is_given(own) else self._options.stt

    def _mouth(self) -> tts.TTS[Any] | None:
        assert self._session is not None
        own = self._session.current_agent.tts
        return own if is_given(own) else self._options.tts

    def _streams(self) -> bool:
        ears = self._ears()
        return ears is not None and ears.capabilities.streaming

    async def _words(self, recording: AgentFile) -> str:
        return await words_of(recording, self._options.transcriber, self._ears())

    async def _read_result(self, recording: AgentFile) -> str:
        try:
            return await self._words(recording)
        except Exception as exc:  # LiveKit would hand it to the model; _check raises it
            self._failure = exc
            raise

    async def _type_to(self, session: AgentSession[Any], turn: AgentTurn) -> str | None:
        """Give the turn as text; returns the words of its speech, if it had any."""
        spoken = turn.speech is not None
        said = turn.text if turn.speech is None else await self._words(turn.speech)
        notes = [f"{PASSED_ON}{await self._words(f)}" for f in turn.files]
        await session.run(
            user_input="\n\n".join(filter(None, [said, *notes])),
            input_modality="audio" if spoken else "text",
        )
        return said if spoken else None

    async def _speak_to(self, session: AgentSession[Any], turn: AgentTurn) -> str:
        """Give the turn as audio; returns what the speech recognition wrote."""
        assert turn.speech is not None
        if turn.files:
            agent = session.current_agent
            history = agent.chat_ctx.copy()
            for file in turn.files:
                history.add_message(role="user", content=f"{PASSED_ON}{await self._words(file)}")
            await agent.update_chat_ctx(history)
        await self._feed.say(turn.speech)
        heard = await session.commit_user_turn(
            return_handle=True, transcript_timeout=_TRANSCRIPT_SECONDS
        )
        if not heard.transcript.strip():
            raise AdapterError("The agent's speech recognition heard no words in the turn.")
        handle = heard.speech_handle
        if handle is None:
            raise AdapterError("LiveKit scheduled no reply to the spoken turn; its log says why.")
        await handle
        if error := handle.exception():
            raise AdapterError(f"The LiveKit agent failed: {type(error).__name__}") from None
        return heard.transcript
