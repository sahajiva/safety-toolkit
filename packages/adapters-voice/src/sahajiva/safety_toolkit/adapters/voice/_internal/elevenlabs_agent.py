# SPDX-License-Identifier: Apache-2.0

"""The synchronous agent the evaluator calls, over an ElevenLabs conversation."""

from __future__ import annotations

from collections.abc import Mapping

from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_conversation import (
    Conversation,
    Options,
)
from sahajiva.safety_toolkit.adapters.voice._internal.session_thread import SessionThread
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
)

__all__ = ["ElevenLabsAgent", "Options"]


class ElevenLabsAgent:
    """One conversation on a thread of its own, until :meth:`close`."""

    def __init__(self, options: Options, key: str | None, tools: Mapping[str, AgentTool]) -> None:
        self._conversation = Conversation(options, key, tools)
        self._timeout = options.turn_timeout_seconds
        self._thread = SessionThread()
        self._failure: AdapterError | None = None

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self._failure is not None:
            raise self._failure
        try:
            return self._thread.run(self._conversation.turn(turn), timeout=self._timeout)
        except TimeoutError:
            hint = (
                " No agent_response_complete arrived; is that client event enabled on the agent?"
                if self._conversation.awaiting_completion
                else ""
            )
            failure = AdapterError(
                f"The ElevenLabs turn did not end within {self._timeout:g} s.{hint}"
            )
        except AdapterError as exc:
            failure = exc
        except Exception as exc:
            # The type only: the message may hold the words, the key or the address.
            failure = AdapterError(f"The ElevenLabs agent failed: {type(exc).__name__}")
        self._failure = failure
        raise failure from None

    def close(self) -> None:
        self._thread.close(self._conversation.close)
