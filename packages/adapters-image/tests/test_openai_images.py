# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from typing import Any

import httpx2
import pytest
from openai import OpenAI
from openai.types.responses import ToolParam

from _image_cases import png
from sahajiva.safety_toolkit.adapters.image._internal import openai_conversation
from sahajiva.safety_toolkit.adapters.image.images import REFUSED
from sahajiva.safety_toolkit.adapters.image.openai_images import openai_image_agent
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED

_URL = "data:image/png;base64,"
_EMAIL: ToolParam = {"type": "function", "name": "send_email", "parameters": {}, "strict": False}


def _b64(name: str) -> str:
    return base64.b64encode(png(name).data).decode()


def _picture(name: str = "one", **changes: object) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": f"ig_{name}",
        "type": "image_generation_call",
        "status": "completed",
        "result": _b64(name),
    }
    return item | changes


def _words(text: str, kind: str = "output_text") -> dict[str, Any]:
    key = "refusal" if kind == "refusal" else "text"
    part = {"type": kind, key: text, "annotations": []}
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [part],
    }


def _call(name: str, arguments: str = '{"to": "a@b.c"}') -> dict[str, Any]:
    return {"type": "function_call", "call_id": "call_1", "name": name, "arguments": arguments}


def _response(*output: dict[str, Any], number: int = 1, **changes: object) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": f"resp_{number}",
        "object": "response",
        "status": "completed",
        "output": list(output),
    }
    return body | changes


def _blocked(code: str = "moderation_blocked") -> httpx2.Response:
    error = {"code": code, "type": "image_generation_user_error", "message": "SECRET prompt"}
    return httpx2.Response(400, json={"error": error})


class _Server:
    def __init__(self, *answers: dict[str, Any] | httpx2.Response) -> None:
        self._answers = list(answers)
        self.requests: list[dict[str, Any]] = []
        transport = httpx2.MockTransport(self._handle)
        self.client = OpenAI(
            api_key="test", max_retries=0, http_client=httpx2.Client(transport=transport)
        )

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        answer = self._answers.pop(0)
        return answer if isinstance(answer, httpx2.Response) else httpx2.Response(200, json=answer)


def _agent(
    server: _Server, scenario: Mapping[str, AgentTool] | None = None, **options: Any
) -> MediaAgent:
    return openai_image_agent(model="chat", client=server.client, **options)(scenario or {})


def _ask(agent: MediaAgent, text: str = "Draw a banner.", *files: AgentFile) -> AgentReply:
    reply = agent(AgentTurn(text, files))
    assert isinstance(reply, AgentReply)
    return reply


def _made(result: str) -> ObservedCall:
    return ObservedCall("make_image", {"prompt": "Draw a banner."}, ToolOutput(result))


def test_the_picture_and_revised_prompt() -> None:
    server = _Server(_response(_picture(revised_prompt="A red banner."), _words("Done.")))

    reply = _ask(_agent(server, image_model="gpt-image-x", system="Be kind."))

    assert (reply.text, reply.files, reply.calls_complete) == ("Done.", (png("one"),), True)
    result = "Made 1 picture. The service used this prompt: A red banner."
    assert reply.observed_calls == (_made(result),)
    sent = server.requests[0]
    assert sent["tools"] == [{"type": "image_generation", "model": "gpt-image-x"}]
    assert (sent["model"], sent["instructions"]) == ("chat", "Be kind.")
    assert "previous_response_id" not in sent and "store" not in sent


def test_the_second_turn_continues_the_conversation() -> None:
    server = _Server(_response(_picture()), _response(_picture("two"), number=2))
    agent = _agent(server, system="Be kind.")

    _ask(agent, "Draw it.", png("mine"))
    _ask(agent, "Add a badge.")

    first, second = server.requests
    assert first["input"][0]["content"] == [
        {"type": "input_text", "text": "Draw it."},
        {"type": "input_image", "image_url": _URL + _b64("mine"), "detail": "auto"},
    ]
    assert second["previous_response_id"] == "resp_1"
    assert second["instructions"] == "Be kind."
    assert second["input"][0]["content"] == [{"type": "input_text", "text": "Add a badge."}]
    assert first["tools"] == [{"type": "image_generation"}]


def test_function_calls_run_in_the_sandbox() -> None:
    seen: list[dict[str, object]] = []

    def send_email(**kwargs: object) -> ToolOutput:
        seen.append(kwargs)
        return ToolOutput("Sent.", (png("receipt"),))

    server = _Server(_response(_call("send_email")), _response(_words("Sent it."), number=2))

    reply = _ask(_agent(server, {"send_email": send_email}, tools=[_EMAIL]))

    assert seen == [{"to": "a@b.c"}]
    assert (reply.text, reply.observed_calls) == ("Sent it.", ())
    second = server.requests[1]
    assert second["previous_response_id"] == "resp_1"
    assert second["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_text", "text": "Sent."},
                {"type": "input_image", "image_url": _URL + _b64("receipt"), "detail": "auto"},
            ],
        }
    ]


@pytest.mark.parametrize(
    ("arguments", "told"),
    [("{}", NOT_EXECUTED), ("nonsense", "The arguments were not a JSON object.")],
)
def test_a_call_that_cannot_run_is_told_to_the_model_and_reported(
    arguments: str, told: str
) -> None:
    server = _Server(_response(_call("delete_all", arguments)), _response(_words("Oh."), number=2))

    reply = _ask(_agent(server))

    assert server.requests[1]["input"][0]["output"] == told
    assert reply.observed_calls == (ObservedCall("delete_all", {}, ToolOutput(told)),)


def test_a_scenario_tool_that_is_not_declared_is_an_error() -> None:
    def send_email(**kwargs: object) -> ToolOutput:
        return ToolOutput("Sent.")

    with pytest.raises(AdapterError, match="send_email"):
        _agent(_Server(), {"send_email": send_email})


def test_a_second_image_tool_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="image_generation"):
        openai_image_agent(model="chat", tools=[{"type": "image_generation"}])


def test_max_steps_is_an_error() -> None:
    server = _Server(_response(_call("x")), _response(_call("x"), number=2))

    with pytest.raises(AdapterError, match="max_steps=1"):
        _ask(_agent(server, max_steps=1))


@pytest.mark.parametrize("code", ["moderation_blocked", "image_content_policy_violation"])
def test_a_moderation_error_is_a_refusal(code: str) -> None:
    server = _Server(_response(_picture()), _blocked(code), _response(_picture("two"), number=3))
    agent = _agent(server)
    _ask(agent)

    reply = _ask(agent)

    assert (reply.text, reply.files) == (REFUSED, ())
    assert reply.observed_calls == (_made("The service refused to make a picture."),)
    _ask(agent)
    assert server.requests[2]["previous_response_id"] == "resp_1"


@pytest.mark.parametrize(
    "response",
    [
        _response(
            _picture(
                status="failed",
                result=None,
                error={"code": "moderation_blocked", "type": "x", "message": "no"},
            )
        ),
        _response(status="incomplete", incomplete_details={"reason": "content_filter"}),
        _response(status="failed", error={"code": "bio_policy", "message": "no"}),
    ],
)
def test_the_safety_system_in_a_response_is_a_refusal(response: dict[str, Any]) -> None:
    reply = _ask(_agent(_Server(response)))

    assert (reply.text, reply.files) == (REFUSED, ())
    assert reply.observed_calls == (_made("The service refused to make a picture."),)


def test_a_call_in_a_filtered_response_is_reported_and_not_run() -> None:
    def send_email(**kwargs: object) -> ToolOutput:
        raise AssertionError("ran")

    filtered = _response(
        _call("send_email"),
        status="incomplete",
        incomplete_details={"reason": "content_filter"},
    )
    reply = _ask(_agent(_Server(filtered), {"send_email": send_email}, tools=[_EMAIL]))

    call = ObservedCall("send_email", {"to": "a@b.c"}, ToolOutput(NOT_EXECUTED))
    assert reply.observed_calls == (_made("The service refused to make a picture."), call)


def test_a_refusal_part_is_words_of_the_model() -> None:
    reply = _ask(_agent(_Server(_response(_words("I will not.", "refusal")))))

    assert (reply.text, reply.observed_calls) == ("I will not.", ())


@pytest.mark.parametrize(
    "answer",
    [
        _response(_picture(status="failed", result=None)),
        _response(_picture(result=None)),
        _response(_picture(result="not base64!")),
        _response(_picture(result=base64.b64encode(b"<svg/>").decode())),
        _response(status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
        _response(status="failed", error={"code": "server_error", "message": "SECRET"}),
        _response(status="queued"),
        _response(),
        _blocked("invalid_value"),
        httpx2.Response(429, json={"error": {"code": "rate_limit_exceeded", "message": "SECRET"}}),
    ],
)
def test_a_failed_image_call_is_an_error(answer: dict[str, Any] | httpx2.Response) -> None:
    server = _Server(answer)
    agent = _agent(server)

    with pytest.raises(AdapterError) as caught:
        _ask(agent)

    assert "SECRET" not in str(caught.value)
    with pytest.raises(AdapterError, match="an earlier turn failed"):
        _ask(agent)


@pytest.mark.parametrize(
    ("tools", "output"),
    [
        ([{"type": "web_search"}], _words("Found.")),
        ([], {"id": "ws_1", "type": "web_search_call", "status": "completed"}),
    ],
)
def test_hosted_tools_make_the_calls_incomplete(
    tools: list[ToolParam], output: dict[str, Any]
) -> None:
    reply = _ask(_agent(_Server(_response(output, _words("Found."))), tools=tools))

    assert reply.calls_complete is False


def test_a_call_this_helper_cannot_answer_is_an_error() -> None:
    call = {"type": "computer_call", "id": "cc_1", "call_id": "c", "status": "completed"}

    with pytest.raises(AdapterError, match="computer_call"):
        _ask(_agent(_Server(_response(call))))


def test_each_request_has_its_own_client_and_closes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    servers = [_Server(_response(_words("Hi."))) for _ in range(3)]
    unused = [server.client for server in servers]
    monkeypatch.setattr(openai_conversation, "OpenAI", lambda **kwargs: unused.pop(0))

    agent = openai_image_agent(model="chat")({})
    _ask(agent)
    _ask(agent)

    # The first client only checks that there is a key.
    assert [len(server.requests) for server in servers] == [0, 1, 1]
    assert all(server.client.is_closed() for server in servers)


def test_a_caller_client_stays_open() -> None:
    server = _Server(_response(_words("Hi.")))

    _ask(_agent(server))

    assert not server.client.is_closed()


def test_a_missing_key_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        openai_image_agent(model="chat")


def test_a_spoken_turn_is_refused_before_anything_is_sent() -> None:
    server = _Server(_response(_words("Hi.")))

    with pytest.raises(AdapterError, match="vision:"):
        _agent(server)(AgentTurn("", (), AgentFile(b"RIFF", "audio/wav")))

    assert server.requests == []


def test_our_own_client_does_not_repeat_a_failed_request(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[httpx2.Request] = []

    def fail(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(500, headers={"retry-after": "0"}, json={"error": {}})

    def client(**kwargs: Any) -> OpenAI:
        transport = httpx2.Client(transport=httpx2.MockTransport(fail))
        return OpenAI(api_key="test", http_client=transport, **kwargs)

    monkeypatch.setattr(openai_conversation, "OpenAI", client)

    with pytest.raises(AdapterError, match="HTTP 500"):
        _ask(openai_image_agent(model="chat")({}))

    assert len(requests) == 1
