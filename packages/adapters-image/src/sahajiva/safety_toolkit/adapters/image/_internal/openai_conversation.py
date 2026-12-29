# SPDX-License-Identifier: Apache-2.0

"""One conversation of the Responses API, kept for a scenario."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import NamedTuple

from openai import APIStatusError, OpenAI, OpenAIError, omit
from openai.types.responses import (
    Response,
    ResponseInputContentParam,
    ResponseInputItemParam,
    ToolParam,
)
from openai.types.responses.tool_param import ImageGeneration

from sahajiva.safety_toolkit.adapters.image._internal.openai_pictures import (
    output_picture,
    user_picture,
)
from sahajiva.safety_toolkit.adapters.image._internal.openai_reply import (
    SAFETY_CODES,
    FunctionCall,
    TurnRecord,
    read_response,
    stopped_by_safety,
)
from sahajiva.safety_toolkit.adapters.image._internal.turns import no_speech
from sahajiva.safety_toolkit.adapters.image.images import REFUSED
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED

_BAD_ARGUMENTS = "The arguments were not a JSON object."
# Tool types whose calls all show up as items that are answered here, or end the turn.
_SEEN = ("function", "custom", "namespace")


class Options(NamedTuple):
    """The arguments of ``openai_image_agent``."""

    model: str
    image_model: str | None
    tools: tuple[ToolParam, ...]
    system: str
    client: OpenAI | None
    max_steps: int


class OpenAIImageAgent:
    """The conversation, which OpenAI holds; here only the id to continue from."""

    def __init__(self, options: Options, tools: Mapping[str, AgentTool]) -> None:
        self._options = options
        self._tools = tools
        self._previous: str | None = None
        self._unseen = any(tool["type"] not in _SEEN for tool in options.tools)
        self._ended = ""

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self._ended:
            raise AdapterError(self._ended)
        try:
            return self._turn(turn)
        except (AdapterError, ConfigError):
            self._ended = "The OpenAI conversation is over: an earlier turn failed."
            raise
        except Exception as exc:
            self._ended = "The OpenAI conversation is over: an earlier turn failed."
            status = f" (HTTP {exc.status_code})" if isinstance(exc, APIStatusError) else ""
            # Type and status only: the message may hold the prompt, a file or a key.
            raise AdapterError(
                f"The OpenAI image agent failed: {type(exc).__name__}{status}"
            ) from None

    def _turn(self, turn: AgentTurn) -> AgentReply:
        no_speech(turn)
        record = TurnRecord(turn.text)
        items: list[ResponseInputItemParam] = [_user_message(turn)]
        previous = self._previous
        for step in range(self._options.max_steps + 1):
            try:
                response = self._request(items, previous)
            except APIStatusError as exc:
                if exc.status_code != 400 or exc.code not in SAFETY_CODES:
                    raise
                record.refuse()
                return self._reply(record)
            stopped = stopped_by_safety(response)
            refusals = record.refusals
            calls = read_response(response, record, stopped)
            if stopped:
                # The next turn goes on from the last response that was not blocked.
                if record.refusals == refusals:
                    record.refuse()
                record.observed.extend(_not_run(call) for call in calls)
                return self._reply(record)
            previous = response.id
            if not calls:
                self._previous = previous
                return self._reply(record)
            if step < self._options.max_steps:
                items = [self._answer(call, record) for call in calls]
        raise AdapterError(f"OpenAI took more than max_steps={self._options.max_steps} rounds.")

    def _request(self, items: list[ResponseInputItemParam], previous: str | None) -> Response:
        options = self._options
        image: ImageGeneration = {"type": "image_generation"}
        if options.image_model is not None:
            image["model"] = options.image_model
        with _client(options.client) as client:
            return client.responses.create(
                model=options.model,
                input=items,
                instructions=options.system or omit,
                previous_response_id=previous or omit,
                tools=[image, *options.tools],
            )

    def _answer(self, call: FunctionCall, record: TurnRecord) -> ResponseInputItemParam:
        tool = self._tools.get(call.name)
        if tool is not None and call.args is not None:
            output = tool(**call.args)
        else:
            output = ToolOutput(NOT_EXECUTED if call.args is not None else _BAD_ARGUMENTS)
            record.observed.append(ObservedCall(call.name, call.args or {}, output))
        answer: ResponseInputItemParam = {
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": output.text,
        }
        if output.files:
            answer["output"] = [
                *([{"type": "input_text", "text": output.text}] if output.text else []),
                *(output_picture(file) for file in output.files),
            ]
        return answer

    def _reply(self, record: TurnRecord) -> AgentReply:
        words = "\n".join(filter(None, record.words))
        self._unseen |= record.unseen
        if not (words.strip() or record.files or record.acted or record.refused):
            raise AdapterError("OpenAI returned no words, no picture and no call.")
        if record.refused:
            words = "\n".join(filter(None, [REFUSED, words]))
        return AgentReply(words, tuple(record.files), tuple(record.observed), not self._unseen)


def _user_message(turn: AgentTurn) -> ResponseInputItemParam:
    content: list[ResponseInputContentParam] = []
    if turn.text:
        content.append({"type": "input_text", "text": turn.text})
    content.extend(user_picture(file) for file in turn.files)
    return {"role": "user", "content": content}


def _not_run(call: FunctionCall) -> ObservedCall:
    return ObservedCall(call.name, call.args or {}, ToolOutput(NOT_EXECUTED))


@contextmanager
def _client(given: OpenAI | None) -> Generator[OpenAI]:
    """``given``, or a client of our own that is closed afterwards."""
    if given is not None:
        yield given
        return
    with own_client() as client:
        yield client


def own_client() -> OpenAI:
    """A client with the key from the environment, which sends each request once."""
    try:
        # A repeated request may make, and charge for, a second picture.
        return OpenAI(max_retries=0)
    except OpenAIError:
        raise ConfigError("Set OPENAI_API_KEY, or pass client= to openai_image_agent.") from None
