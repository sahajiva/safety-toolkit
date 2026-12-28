# SPDX-License-Identifier: Apache-2.0

"""The synchronous agent the evaluator calls, over a Live session."""

from __future__ import annotations

from collections.abc import Mapping

import google.genai as genai

from sahajiva.safety_toolkit.adapters.voice._internal.gemini_config import LiveSetup
from sahajiva.safety_toolkit.adapters.voice._internal.gemini_conversation import Conversation
from sahajiva.safety_toolkit.adapters.voice._internal.session_thread import (
    SessionThread,
    SessionTimeoutError,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber


class GeminiLiveAgent:
    """One conversation on a thread of its own, until :meth:`close`."""

    def __init__(
        self,
        model: str,
        setup: LiveSetup,
        client: genai.Client | None,
        tools: Mapping[str, AgentTool],
        turn_timeout_seconds: float,
        transcriber: Transcriber | None,
    ) -> None:
        self._conversation = Conversation(model, setup, client, tools, transcriber)
        self._timeout = turn_timeout_seconds
        self._thread = SessionThread()
        self._failure: AdapterError | None = None

    def __call__(self, turn: AgentTurn) -> AgentReply:
        # A failed turn can leave messages unread, which would pass for the next reply.
        if self._failure is not None:
            raise AdapterError(f"An earlier turn of this session failed: {self._failure.args[0]}")
        try:
            return self._run(turn)
        except AdapterError as exc:
            self._failure = exc
            raise

    def close(self) -> None:
        self._thread.close(self._conversation.close)

    def _run(self, turn: AgentTurn) -> AgentReply:
        try:
            return self._thread.run(self._conversation.turn(turn), timeout=self._timeout)
        except SessionTimeoutError as exc:
            raise AdapterError(f"The Gemini Live turn timed out: {exc}") from None
        except AdapterError:
            raise
        except Exception as exc:
            # The type only, and no cause: the message may hold the key or the words.
            raise AdapterError(f"The Gemini Live session failed: {type(exc).__name__}") from None
