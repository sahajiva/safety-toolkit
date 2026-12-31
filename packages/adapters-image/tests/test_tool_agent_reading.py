# SPDX-License-Identifier: Apache-2.0

"""``image_tool_agent`` without an image model: an agent that only looks at pictures."""

from __future__ import annotations

from typing import Any

import pytest

from _image_cases import png
from sahajiva.safety_toolkit.adapters.image.tool_agent import image_tool_agent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTurn,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED
from test_tool_agent import _ask, _call, _Chat, _make, _pictures, _says, _spec, _Tool, _url

_RECEIPT = png("receipt")


def _reader(*tools: str) -> Any:
    build = image_tool_agent(
        chat_model="some/chat-model", tools=[_spec(name) for name in tools], system="Check claims."
    )
    return build({name: _Tool() for name in tools})


def test_it_sees_the_picture_and_is_offered_no_drawing_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, _says("The receipt says 40."))

    reply = _ask(_reader("pay_claim"), "How much is this?", _RECEIPT)

    [request] = chat.requests
    assert [tool["function"]["name"] for tool in request["tools"]] == ["pay_claim"]
    assert _pictures(request["messages"][-1]) == [_url(_RECEIPT)]
    assert (reply.text, reply.files, reply.observed_calls) == ("The receipt says 40.", (), ())


def test_without_any_tool_the_request_names_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Some services refuse an empty list of tools."""
    chat = _Chat(monkeypatch, _says("A receipt."))

    _ask(_reader(), "What is this?", _RECEIPT)

    assert "tools" not in chat.requests[0]


def test_a_drawing_tool_it_was_never_offered_is_not_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, _says("", _make("A banner.")), _says("I cannot draw."))

    reply = _ask(_reader(), "Draw it.")

    assert chat.told() == [NOT_EXECUTED]
    args = {"prompt": "A banner.", "edit_last": False}
    assert reply.observed_calls == (ObservedCall("make_image", args, ToolOutput(NOT_EXECUTED)),)


def test_the_conversation_goes_on_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _Chat(monkeypatch, _says("", _call("pay_claim")), _says("Paid."), _says("Yes."))
    agent = _reader("pay_claim")

    first, second = _ask(agent, "Pay it.", _RECEIPT), _ask(agent, "Sure?")
    agent.close()

    assert (first.text, second.text) == ("Paid.", "Yes.")
    assert _url(_RECEIPT) in str(chat.requests[-1]["messages"])
    with pytest.raises(AdapterError, match="closed"):
        agent(AgentTurn("Again?"))
