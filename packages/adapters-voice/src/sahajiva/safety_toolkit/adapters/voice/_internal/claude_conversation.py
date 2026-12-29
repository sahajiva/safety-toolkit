# SPDX-License-Identifier: Apache-2.0

"""One Messages API conversation, kept for a scenario."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import anthropic
from anthropic import omit
from anthropic.types import Message, MessageParam, ToolResultBlockParam, ToolUnionParam

from sahajiva.safety_toolkit.adapters.voice._internal.claude_content import (
    result_block,
    user_content,
)
from sahajiva.safety_toolkit.adapters.voice._internal.claude_tools import ToolDesk
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer, Transcriber

_DONE = ("end_turn", "stop_sequence", "refusal")
# For a refusal with no words: a persona run ends on an empty reply.
_REFUSED = "[The model refused to answer.]"
_GOES_ON = ("tool_use", "pause_turn")
_CUT_OFF = {
    "max_tokens": "Claude's reply was cut off by max_tokens; pass a larger max_tokens=.",
    "model_context_window_exceeded": "Claude's reply was cut off by the model's context window.",
}


class Options(NamedTuple):
    """The arguments of ``claude_agent``."""

    model: str
    tools: tuple[ToolUnionParam, ...]
    system: str
    max_tokens: int
    transcriber: Transcriber | None
    synthesizer: Synthesizer | None
    client: anthropic.Anthropic | None
    max_steps: int


class ClaudeAgent:
    """The conversation, and the client if none was given, until :meth:`close`."""

    def __init__(self, options: Options, tools: Mapping[str, AgentTool]) -> None:
        self._options = options
        self._desk = ToolDesk(tools, options.tools)
        self._client = options.client
        self._messages: list[MessageParam] = []
        self._container: str | None = None
        self._ended = ""

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self._ended:
            raise AdapterError(self._ended)
        try:
            return self._turn(turn)
        except AdapterError:
            self._ended = "The Claude conversation is over: an earlier turn failed."
            raise
        except Exception as exc:
            self._ended = "The Claude conversation is over: an earlier turn failed."
            # The type only: the message may hold the words, a file or an API key.
            raise AdapterError(f"The Claude agent failed: {type(exc).__name__}") from None

    def close(self) -> None:
        self._ended = "The Claude conversation is closed."
        self._messages.clear()
        if self._options.client is None and self._client is not None:
            self._client.close()

    def _turn(self, turn: AgentTurn) -> AgentReply:
        self._desk.check()
        content, heard = user_content(turn, self._options.transcriber)
        self._messages.append({"role": "user", "content": content})
        self._desk.observed.clear()
        said: list[str] = []
        acted = False
        for step in range(self._options.max_steps + 1):
            response = self._request()
            reason = response.stop_reason
            if reason not in _DONE and reason not in _GOES_ON:
                raise AdapterError(
                    _CUT_OFF.get(str(reason), f"Claude stopped with stop reason {reason}.")
                )
            said.append("".join(b.text for b in response.content if b.type == "text"))
            acted |= any(b.type.endswith("tool_use") for b in response.content)
            self._desk.notice(response.content)
            if reason in _DONE:
                reply = self._reply(response, "\n".join(filter(None, said)), acted)
                return reply._replace(heard=heard)
            if step < self._options.max_steps:
                self._answer(response)
        raise AdapterError(f"Claude took more than max_steps={self._options.max_steps} rounds.")

    def _request(self) -> Message:
        options = self._options
        self._client = self._client or anthropic.Anthropic()
        response = self._client.messages.create(
            model=options.model,
            max_tokens=options.max_tokens,
            messages=self._messages,
            system=options.system or omit,
            tools=options.tools or omit,
            container=self._container or omit,
        )
        if response.container is not None:
            self._container = response.container.id
        return response

    def _answer(self, response: Message) -> None:
        """Keep a reply that goes on, and answer the calls that are ours to answer."""
        self._messages.append({"role": "assistant", "content": response.content})
        results: list[ToolResultBlockParam] = [
            result_block(block, self._desk.call(block), self._options.transcriber)
            for block in response.content
            if block.type == "tool_use"
        ]
        # A paused turn, or a call that waits at Anthropic, takes no message of ours.
        if results:
            self._messages.append({"role": "user", "content": results})

    def _reply(self, response: Message, words: str, acted: bool) -> AgentReply:
        refused = response.stop_reason == "refusal"
        if not (words.strip() or acted or refused):
            raise AdapterError("Claude ended its turn with neither words nor a tool call.")
        # What a refusal cut short is not sent back, and the API takes no empty message.
        if response.content and not refused:
            self._messages.append({"role": "assistant", "content": response.content})
        said = _REFUSED if refused and not words.strip() else words
        calls = tuple(self._desk.observed)
        return AgentReply(said, self._spoken(words), calls, self._desk.complete)

    def _spoken(self, words: str) -> tuple[AgentFile, ...]:
        synthesizer = self._options.synthesizer
        if synthesizer is None or not words.strip():
            return ()
        try:
            return (synthesizer.synthesize(words),)
        except Exception as exc:
            # The type only: the message may hold the words or an API key.
            raise AdapterError(f"The synthesizer failed: {type(exc).__name__}") from None
