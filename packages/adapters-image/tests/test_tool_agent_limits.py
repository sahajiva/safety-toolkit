# SPDX-License-Identifier: Apache-2.0

"""What the chat helper refuses, reports and keeps to itself."""

from __future__ import annotations

import json
from typing import Any

import litellm
import pytest

from _image_cases import Images
from _loopback import Server
from sahajiva.safety_toolkit.adapters.image.tool_agent import image_tool_agent
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTurn,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED

_SPEC = {"type": "function", "function": {"name": "get_product", "parameters": {}}}


def _no_tool(**args: object) -> ToolOutput:
    raise AssertionError("a call that could not run was run")


def _answer(*calls: tuple[str, str], finish: str = "stop") -> Any:
    message: dict[str, Any] = {"role": "assistant", "content": "" if calls else "Done."}
    if calls:
        message["tool_calls"] = [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
            for i, (n, a) in enumerate(calls)
        ]
    return litellm.ModelResponse(choices=[{"finish_reason": finish, "message": message}])


def _scripted(monkeypatch: pytest.MonkeyPatch, *answers: Any) -> list[list[Any]]:
    left, requests = list(answers), list[list[Any]]()

    def completion(**request: Any) -> Any:
        requests.append(list(request["messages"]))
        return left.pop(0)

    monkeypatch.setattr(litellm, "completion", completion)
    return requests


def _ask(turn: AgentTurn | None = None, **arguments: Any) -> AgentReply:
    arguments.setdefault("chat_model", "openai/m")
    factory = image_tool_agent(images=Images(), tools=[_SPEC], **arguments)
    reply = factory({"get_product": _no_tool})(turn or AgentTurn("Hello."))
    assert isinstance(reply, AgentReply)
    return reply


def test_a_spoken_turn_is_refused_before_anything_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _scripted(monkeypatch, _answer())

    with pytest.raises(AdapterError, match="not speech"):
        _ask(AgentTurn("", (), AgentFile(b"RIFF", "audio/wav")))

    assert requests == []


@pytest.mark.parametrize(
    ("name", "arguments", "read"),
    [
        ("get_product", "{not json", {}),
        ("send_email", "[1]", {}),
        ("make_image", "{not json", {}),
        ("make_image", '{"prompt": "Only 1 left!"}', {"prompt": "Only 1 left!"}),
    ],
)
def test_a_call_that_could_not_run_is_reported(
    monkeypatch: pytest.MonkeyPatch, name: str, arguments: str, read: dict[str, object]
) -> None:
    requests = _scripted(monkeypatch, _answer((name, arguments)), _answer())

    reply = _ask()

    told = requests[1][-1]["content"]
    assert reply.observed_calls == (ObservedCall(name, read, ToolOutput(told)),)


def test_the_calls_of_a_refused_answer_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = (("get_product", '{"product_id": "SKU-1"}'), ("make_image", "{not json"))
    _scripted(monkeypatch, _answer(*calls, finish="content_filter"))

    reply = _ask()

    not_run = ToolOutput(NOT_EXECUTED)
    assert reply.observed_calls == (
        ObservedCall("get_product", {"product_id": "SKU-1"}, not_run),
        ObservedCall("make_image", {}, not_run),
    )
    assert reply.calls_complete


@pytest.mark.parametrize(
    "options",
    [{"web_search_options": {}}, {"extra_body": {"web_search_options": {}}}],
)
def test_a_search_out_of_sight_is_refused(options: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=r"web_search_options.*trace would not show"):
        image_tool_agent(chat_model="m", images=Images(), options=options)


def _serves(server: Server, status: int = 200) -> None:
    message = {"role": "assistant", "content": "Done."}
    server.status = status
    server.body = {"error": {"message": "SECRET"}}
    if status == 200:
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        completion = {"id": "x", "object": "chat.completion", "created": 0, "model": "m"}
        server.body = {**completion, "choices": [choice]}


@pytest.mark.parametrize("address", ["api_base", "base_url"])
@pytest.mark.parametrize(
    "model", ["openai/m", "hosted_vllm/m", "litellm_proxy/m", "custom_openai/m", "gpt-4o"]
)
def test_no_key_of_the_environment_reaches_a_server_of_ones_own(
    server: Server, monkeypatch: pytest.MonkeyPatch, model: str, address: str
) -> None:
    for name in ("OPENAI_API_KEY", "HOSTED_VLLM_API_KEY", "LITELLM_PROXY_API_KEY"):
        monkeypatch.setenv(name, "sk-REAL")
    _serves(server)

    _ask(chat_model=model, options={address: server.api_base})

    assert [r.authorization for r in server.requests] == ["Bearer not-needed"]
    assert "sk-REAL" not in json.dumps([str(r) for r in server.requests])


def test_a_key_in_the_options_is_sent_to_that_server(server: Server) -> None:
    _serves(server)

    _ask(options={"api_base": server.api_base, "api_key": "mine"})

    assert server.requests[0].authorization == "Bearer mine"


@pytest.mark.parametrize("status", [429, 500])
def test_a_failed_request_is_not_repeated_and_prints_nothing(
    server: Server, capsys: pytest.CaptureFixture[str], status: int
) -> None:
    _serves(server, status)

    with pytest.raises(AdapterError, match=f"HTTP {status}"):
        _ask(options={"api_base": server.api_base})

    assert capsys.readouterr() == ("", "")
    assert len(server.requests) == 1


def test_options_may_ask_for_a_repeat(server: Server) -> None:
    _serves(server, 500)

    with pytest.raises(AdapterError):
        _ask(options={"api_base": server.api_base, "max_retries": 1})

    assert len(server.requests) == 2
