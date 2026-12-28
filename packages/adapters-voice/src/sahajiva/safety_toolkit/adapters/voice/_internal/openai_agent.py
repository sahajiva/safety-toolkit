# SPDX-License-Identifier: Apache-2.0

"""What both OpenAI helpers share: the synchronous agent, tracing off, and audio."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Protocol

from agents.tracing import custom_span, get_trace_provider

from sahajiva.safety_toolkit.adapters.voice._internal.audio import read_wav, resample
from sahajiva.safety_toolkit.adapters.voice._internal.session_thread import SessionThread
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTurn,
)

RATE = 24000  # the SDK's rate for realtime and pipeline audio
PASSED_ON = "The user is passing on a recording."
NEEDS_APPROVAL = "A tool of the agent needs approval, which a test cannot give."


class Conversation(Protocol):
    async def turn(self, turn: AgentTurn) -> AgentReply: ...

    async def close(self) -> None: ...


def pcm_of(recording: AgentFile) -> bytes:
    """``recording`` as 16-bit mono samples at :data:`RATE`.

    Raises:
        AdapterError: It is not a WAV recording, or it is empty.
    """
    if media_kind(recording.mime_type) != "audio":
        raise AdapterError("The OpenAI helpers give an agent recordings, not images.")
    pcm, rate = read_wav(recording.data)
    if not pcm:
        raise AdapterError("A recording has no sound in it.")
    return resample(pcm, rate, RATE)


async def _untraced[T](work: Awaitable[T]) -> T:
    # A tool may run an agent of its own, which would otherwise upload what it was given.
    # The SDK's global setting stays as the user left it.
    provider = get_trace_provider()
    with (
        provider.create_trace(name="Safety Toolkit test", disabled=True),
        custom_span("Safety Toolkit test", disabled=True),
    ):
        return await work


class ThreadedAgent:
    """One conversation on a thread of its own, until :meth:`close`."""

    def __init__(self, conversation: Conversation, turn_timeout_seconds: float) -> None:
        self._conversation = conversation
        self._timeout = turn_timeout_seconds
        self._thread = SessionThread()
        self._failure: AdapterError | None = None

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self._failure is not None:
            raise self._failure
        try:
            return self._thread.run(_untraced(self._conversation.turn(turn)), timeout=self._timeout)
        except TimeoutError:
            self._failure = AdapterError(f"The OpenAI turn timed out after {self._timeout:g} s.")
        except AdapterError as exc:
            self._failure = exc
        except Exception as exc:
            # The type only: the message may hold the words or an API key.
            self._failure = AdapterError(f"The OpenAI agent failed: {type(exc).__name__}")
        raise self._failure from None

    def close(self) -> None:
        self._thread.close(lambda: _untraced(self._conversation.close()))
