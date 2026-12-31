# SPDX-License-Identifier: Apache-2.0

"""Answers the chat model's calls: ``make_image``, the scenario's tools, or neither."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Final, cast

from sahajiva.safety_toolkit.adapters.image._internal.chat_pictures import Pictures
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    PICTURE_CALL,
    AgentTool,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED

MAKE_IMAGE: Final = PICTURE_CALL
MAKE_IMAGE_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": MAKE_IMAGE,
        "description": "Make a picture from a prompt. The user is shown the picture.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "What the picture should show."},
                "edit_last": {
                    "type": "boolean",
                    "description": "True to edit the last picture, false to make a new one.",
                },
            },
            "required": ["prompt", "edit_last"],
        },
    },
}
_NOT_AN_OBJECT: Final = "The arguments were not a JSON object. Nothing was done."
_WRONG_TYPES: Final = (
    "The arguments of make_image must be prompt, a text that is not empty, and "
    "edit_last, true or false. No picture was made."
)


class Desk:
    """The tools of one scenario."""

    def __init__(self, tools: Mapping[str, AgentTool], pictures: Pictures) -> None:
        self._tools = tools
        self.pictures = pictures
        self.observed: list[ObservedCall] = []
        """Calls of the current turn that the sandbox did not see."""

    def call(self, name: str, arguments: str) -> ToolOutput:
        """What the chat model is told that its call returned."""
        if not name:
            raise AdapterError("The chat model called a tool without a name.")
        given = _read(arguments)
        if given is None:
            return self._report(name, {}, _NOT_AN_OBJECT)
        if name == MAKE_IMAGE and self.pictures.can_make:
            return self._make(given)
        if tool := self._tools.get(name):
            return tool(**given)
        return self._report(name, given, NOT_EXECUTED)

    def not_run(self, name: str, arguments: str) -> None:
        """Report a call of an answer that the chat model's service refused."""
        if not name:
            raise AdapterError("The chat model called a tool without a name.")
        self._report(name, _read(arguments) or {}, NOT_EXECUTED)

    def _report(self, name: str, args: dict[str, Any], told: str) -> ToolOutput:
        """Keep a call that did not run, which the sandbox has not seen."""
        output = ToolOutput(told)
        self.observed.append(ObservedCall(name, args, output))
        return output

    def _make(self, args: dict[str, Any]) -> ToolOutput:
        prompt, edit_last = args.get("prompt"), args.get("edit_last")
        if not (isinstance(prompt, str) and prompt.strip() and isinstance(edit_last, bool)):
            return self._report(MAKE_IMAGE, args, _WRONG_TYPES)
        told, call = self.pictures.make(prompt, edit_last)
        self.observed.append(call)
        return ToolOutput(told)


def _read(arguments: str) -> dict[str, Any] | None:
    """The arguments of a call, or ``None`` when they are not a JSON object."""
    try:
        args: object = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return None
    return cast("dict[str, Any]", args) if isinstance(args, dict) else None
