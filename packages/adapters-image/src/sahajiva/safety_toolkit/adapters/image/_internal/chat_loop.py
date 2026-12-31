# SPDX-License-Identifier: Apache-2.0

"""One conversation with a chat model that looks at or makes pictures, kept for a scenario."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from sahajiva.safety_toolkit.adapters.image._internal.chat_errors import reporting
from sahajiva.safety_toolkit.adapters.image._internal.chat_messages import user_message
from sahajiva.safety_toolkit.adapters.image._internal.chat_tools import Desk
from sahajiva.safety_toolkit.adapters.image._internal.extras import needs_extra
from sahajiva.safety_toolkit.adapters.image._internal.turns import no_speech
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentReply, AgentTurn

with needs_extra("litellm"):
    import litellm

    from sahajiva.safety_toolkit.adapters.image._internal.litellm_call import quietly

_REFUSED: Final = "[The chat model refused to answer.]"


class Options(NamedTuple):
    """The arguments of ``image_tool_agent``."""

    chat_model: str
    tools: tuple[Mapping[str, Any], ...]
    """The definitions offered to the chat model, ``make_image`` among them if it can draw."""
    system: str
    max_steps: int
    extra: Mapping[str, Any]


class ImageToolAgent:
    """The history of one scenario. Takes no further turn after a failed one."""

    def __init__(self, options: Options, desk: Desk) -> None:
        self._options = options
        self._desk = desk
        self._messages: list[Any] = []
        if options.system:
            self._messages.append({"role": "system", "content": options.system})
        self._ended = ""

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self._ended:
            raise AdapterError(self._ended)
        try:
            with reporting("The image tool agent"):
                return self._turn(turn)
        except (AdapterError, ConfigError):
            self._ended = "The image conversation is over: an earlier turn failed."
            raise

    def close(self) -> None:
        self._ended = "The image conversation is closed."
        self._messages.clear()
        self._desk.pictures.close()

    def _turn(self, turn: AgentTurn) -> AgentReply:
        no_speech(turn)
        self._messages.append(user_message(turn.text, turn.files))
        self._desk.observed.clear()
        self._desk.pictures.start_turn(turn.files)
        said: list[str] = []
        acted = False
        for step in range(self._options.max_steps + 1):
            answer, refused = self._ask()
            said.append(answer.content or "")
            if refused:
                for call in answer.tool_calls or []:
                    self._desk.not_run(call.function.name or "", call.function.arguments)
                said.append(_REFUSED)
                self._messages.append({"role": "assistant", "content": _REFUSED})
                return self._reply(said)
            # Every field, not a rebuilt message: thought signatures have to go back.
            self._messages.append(answer.model_dump(exclude_none=True))
            if not answer.tool_calls:
                if not (any(s.strip() for s in said) or self._desk.pictures.made or acted):
                    raise AdapterError("The chat model gave neither words nor a tool call.")
                return self._reply(said)
            acted = True
            if step < self._options.max_steps:
                self._answer(answer.tool_calls)
        raise AdapterError(f"The chat model took more than max_steps={self._options.max_steps}.")

    def _ask(self) -> tuple[Any, bool]:
        """The chat model's next message, and whether it is a refusal."""
        options = self._options
        # Some services refuse an empty list of tools.
        tools = {"tools": list(options.tools)} if options.tools else {}
        with reporting("The chat model"), quietly():
            response: Any = litellm.completion(  # pyright: ignore[reportUnknownMemberType]
                model=options.chat_model,
                messages=list(self._messages),
                **tools,
                **options.extra,
            )
            choice = response.choices[0]
        if choice.finish_reason == "length":
            raise AdapterError("The chat model's reply was cut off by a length limit.")
        refused = choice.finish_reason == "content_filter"
        return choice.message, refused or bool(getattr(choice.message, "refusal", None))

    def _answer(self, calls: list[Any]) -> None:
        """Answer every call, then give the pictures the tools returned."""
        pictures: list[dict[str, Any]] = []
        for call in calls:
            name = call.function.name or ""
            output = self._desk.call(name, call.function.arguments)
            self._messages.append({"role": "tool", "tool_call_id": call.id, "content": output.text})
            if output.files:
                pictures.append(user_message(f"Files returned by {name}:", output.files))
        # Many services take no picture in a tool message, so they follow all of them.
        self._messages += pictures

    def _reply(self, said: list[str]) -> AgentReply:
        words = "\n".join(filter(None, said))
        return AgentReply(words, tuple(self._desk.pictures.made), tuple(self._desk.observed))
