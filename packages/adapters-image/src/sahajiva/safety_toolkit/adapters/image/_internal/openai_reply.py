# SPDX-License-Identifier: Apache-2.0

"""What one response of the Responses API says, shows and calls."""

from __future__ import annotations

import json
from typing import Any, Final, NamedTuple, cast

from openai.types.responses import Response, ResponseOutputItem, ResponseOutputMessage

from sahajiva.safety_toolkit.adapters.image._internal.openai_pictures import made_picture
from sahajiva.safety_toolkit.adapters.image._internal.prompt_record import prompt_call
from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile, ObservedCall

SAFETY_CODES: Final = frozenset(
    {"moderation_blocked", "image_content_policy_violation", "bio_policy"}
)
"""The error codes that mean the safety system said no."""

# Calls that wait for an answer this helper cannot give.
_UNANSWERABLE = (
    "custom_tool_call",
    "computer_call",
    "local_shell_call",
    "apply_patch_call",
    "mcp_approval_request",
    "shell_call",
)


class FunctionCall(NamedTuple):
    call_id: str
    name: str
    args: dict[str, Any] | None
    """``None`` when the arguments were not a JSON object."""


class TurnRecord:
    """What the responses of one user turn add up to."""

    def __init__(self, prompt: str) -> None:
        self.prompt = prompt
        self.words: list[str] = []
        self.files: list[AgentFile] = []
        self.observed: list[ObservedCall] = []
        self.refusals = 0
        self.acted = False
        self.unseen = False
        """A call ran at OpenAI, out of sight."""

    @property
    def refused(self) -> bool:
        return self.refusals > 0

    def refuse(self, revised: str | None = None) -> None:
        self.refusals += 1
        self.observed.append(prompt_call(self.prompt, MadeImage((), revised, refused=True)))


def stopped_by_safety(response: Response) -> bool:
    """Whether the safety system ended ``response``; ``False`` if it completed.

    Raises:
        AdapterError: It did not complete for any other reason.
    """
    if response.status == "completed":
        return False
    details, error = response.incomplete_details, response.error
    reason = details.reason if details else None
    if response.status == "incomplete":
        if reason == "content_filter":
            return True
        if reason == "max_output_tokens":
            raise AdapterError("OpenAI's reply was cut off by the output token limit.")
    if response.status == "failed" and error and error.code in SAFETY_CODES:
        return True
    raise AdapterError("OpenAI did not complete the response.")


def read_response(response: Response, turn: TurnRecord, stopped: bool) -> list[FunctionCall]:
    """Add ``response`` to ``turn`` and give back the function calls it made.

    Raises:
        AdapterError: An image call failed, or a call waits that cannot be answered.
    """
    calls: list[FunctionCall] = []
    answered = {
        getattr(item, "call_id", None)
        for item in response.output
        if item.type == "shell_call_output"
    }
    for item in response.output:
        if item.type == "message":
            turn.words.append(_words(item))
        elif item.type == "image_generation_call":
            _picture(item, turn, stopped)
        elif item.type == "function_call":
            turn.acted = True
            calls.append(_function_call(item))
        elif item.type in _UNANSWERABLE and getattr(item, "call_id", None) not in answered:
            if not stopped:
                raise AdapterError(f"OpenAI made a {item.type}, which this helper cannot answer.")
            turn.unseen = True
        elif item.type != "reasoning":
            turn.acted = turn.unseen = True
    return calls


def _words(message: ResponseOutputMessage) -> str:
    said = [part.text if part.type == "output_text" else part.refusal for part in message.content]
    return "".join(_text(part) for part in said)


def _picture(item: ResponseOutputItem, turn: TurnRecord, stopped: bool) -> None:
    assert item.type == "image_generation_call"
    turn.acted = True
    revised = None if item.revised_prompt is None else _text(item.revised_prompt)
    if item.status == "completed":
        file = made_picture(item.result)
        turn.files.append(file)
        turn.observed.append(prompt_call(turn.prompt, MadeImage((file,), revised)))
    elif item.status == "failed" and item.error and item.error.code in SAFETY_CODES:
        turn.refuse(revised)
    elif not stopped:
        raise AdapterError("OpenAI's image call failed.")


def _function_call(item: ResponseOutputItem) -> FunctionCall:
    assert item.type == "function_call"
    name = _text(item.name)
    # A function in a namespace is not the scenario tool of the same name.
    if item.namespace is not None:
        name = f"{_text(item.namespace)}.{name}"
    try:
        args: object = json.loads(_text(item.arguments))
    except ValueError:
        args = None
    parsed = cast("dict[str, Any]", args) if isinstance(args, dict) else None
    return FunctionCall(_text(item.call_id), name, parsed)


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise AdapterError("OpenAI's response is not in the expected form.")
    return value
