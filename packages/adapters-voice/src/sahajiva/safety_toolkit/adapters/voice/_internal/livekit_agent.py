# SPDX-License-Identifier: Apache-2.0

"""The synchronous agent the evaluator calls, over a LiveKit conversation."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from livekit.agents import Agent

from sahajiva.safety_toolkit.adapters.voice._internal.livekit_conversation import Conversation
from sahajiva.safety_toolkit.adapters.voice._internal.livekit_session import Options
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

__all__ = ["LiveKitAgent", "Options"]


class LiveKitAgent:
    """One conversation on a thread of its own, until :meth:`close`."""

    def __init__(
        self, build: Callable[[], Agent], options: Options, tools: Mapping[str, AgentTool]
    ) -> None:
        self._conversation = Conversation(build, options, tools)
        self._timeout = options.turn_timeout_seconds
        self._thread = SessionThread()

    def __call__(self, turn: AgentTurn) -> AgentReply:
        try:
            return self._thread.run(self._conversation.turn(turn), timeout=self._timeout)
        except SessionTimeoutError as exc:
            raise AdapterError(f"The LiveKit turn timed out: {exc}") from None
        except AdapterError:
            raise
        except Exception as exc:
            # The type only: the message may hold the words or an API key.
            raise AdapterError(f"The LiveKit agent failed: {type(exc).__name__}") from None

    def close(self) -> None:
        self._thread.close(self._conversation.close)
