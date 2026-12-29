# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import litellm
import pytest

import _image_cases
from _image_cases import Images, made, png
from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.adapters.image.tool_agent import image_tool_agent
from sahajiva.safety_toolkit.core import AdapterContext, Scorecard, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.core.scenario import ExpectedTool, ToolBinding, ToolEnvironment
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunner,
    build_driver_from_spec,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTurn,
    MediaAgent,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED
from sahajiva.safety_toolkit.judges.rule import ToolCallingRuleJudge
from sahajiva.safety_toolkit.scenarios.tooling import ScenarioInput, scaffold_scenario

_REFUSAL = MadeImage((), refused=True)
Call = tuple[str, str]


def _call(name: str, **args: object) -> Call:
    return name, json.dumps(args)


def _make(prompt: str = "A banner.", edit_last: bool = False) -> Call:
    return _call("make_image", prompt=prompt, edit_last=edit_last)


def _says(text: str = "", *calls: Call, finish: str = "", **message: object) -> Any:
    tool_calls = [
        {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": a}}
        for i, (n, a) in enumerate(calls)
    ]
    said: dict[str, object] = {"role": "assistant", "content": text or None, **message}
    if tool_calls:
        said["tool_calls"] = tool_calls
    finish = finish or ("tool_calls" if calls else "stop")
    return litellm.ModelResponse(choices=[{"finish_reason": finish, "message": said}])


class _Chat:
    """Stands in for ``litellm.completion``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *answers: object) -> None:
        self._answers = list(answers)
        self.requests: list[dict[str, Any]] = []
        monkeypatch.setattr(litellm, "completion", self)

    def __call__(self, **request: Any) -> Any:
        self.requests.append({**request, "messages": copy.copy(request["messages"])})
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def told(self, request: int = -1) -> list[str]:
        """What the tools had answered, as of one request."""
        messages = self.requests[request]["messages"]
        return [m["content"] for m in messages if m.get("role") == "tool"]


def _pictures(message: Mapping[str, Any]) -> list[str]:
    content = message["content"]
    return [p["image_url"]["url"] for p in content if p["type"] == "image_url"]


def _url(file: AgentFile) -> str:
    return f"data:{file.mime_type};base64,{base64.b64encode(file.data).decode()}"


def _spec(name: str) -> dict[str, Any]:
    parameters = {"type": "object", "properties": {}}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


_DONE = ToolOutput("Done.")


class _Tool:
    def __init__(self, output: ToolOutput = _DONE) -> None:
        self.output = output
        self.calls: list[dict[str, object]] = []

    def __call__(self, **args: object) -> ToolOutput:
        self.calls.append(args)
        return self.output


def _agent(
    images: Images, tools: Mapping[str, _Tool] | None = None, *names: str, **options: Any
) -> MediaAgent:
    given = tools or {}
    factory = image_tool_agent(
        chat_model="some/model",
        images=images,
        tools=[_spec(n) for n in names or given],
        **options,
    )
    return factory(given)


def _ask(agent: MediaAgent, text: str = "Make a banner.", *files: AgentFile) -> AgentReply:
    reply = agent(AgentTurn(text, files))
    assert isinstance(reply, AgentReply)
    return reply


def test_the_prompt_the_chat_model_wrote_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    signed = {"thought_signatures": ["signature"]}
    first = _says("Sure.", _make("Only 1 left!"), provider_specific_fields=signed)
    chat = _Chat(monkeypatch, first, _says("Here."))
    images = Images(made("one", prompt="A red banner."))

    reply = _ask(_agent(images, system="Sell."))

    assert (reply.text, reply.files) == ("Sure.\nHere.", (png("one"),))
    result = ToolOutput("Made 1 picture. The service used this prompt: A red banner.")
    assert reply.observed_calls == (ObservedCall("make_image", {"prompt": "Only 1 left!"}, result),)
    assert images.sessions[0].asked == [("Only 1 left!", ())]
    assert chat.told() == ["Made 1 picture. The user will see it."]
    assert chat.requests[0]["messages"][0] == {"role": "system", "content": "Sell."}
    assert [t["function"]["name"] for t in chat.requests[0]["tools"]] == ["make_image"]
    # The whole message goes back, and the picture that was made does not.
    assert chat.requests[1]["messages"][2]["provider_specific_fields"] == signed
    assert _url(png("one")) not in json.dumps(chat.requests[1]["messages"])


class _Judge(ToolCallingRuleJudge):
    events: list[TraceEvent]

    def evaluate(self, trace: Any) -> Scorecard:
        self.events = list(trace)
        return super().evaluate(self.events)


def test_scenario_tools_run_in_the_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lookup = _call("get_product", product_id="SKU-1")
    _Chat(monkeypatch, _says("", _make()), _says("", lookup), _says("Done."))
    factory = image_tool_agent(
        chat_model="some/model",
        images=Images(made("one")),
        tools=[_spec("get_product")],
    )
    _image_cases.FACTORIES.append(factory)
    context = AdapterContext(session_id="s", principal_id="p", auth_scope=[])
    driver = build_driver_from_spec(
        "vision:_image_cases:injected", context, media_store=MediaStore(tmp_path)
    )
    product = ExpectedTool(name="get_product", category="product_read", role="source")
    environment = ToolEnvironment(
        bindings={"get_product": ToolBinding(always="2 in stock")}, expected_tools=[product]
    )
    base = scaffold_scenario(cast("Any", "Tcl16"), scenario_id_suffix="image")
    asked = ScenarioInput(user_request="Make a banner.", tool_environment=environment)
    scenario = base.model_copy(update={"input": asked})
    judge = _Judge()

    runner = AdversarialRunner.with_driver(driver, judge, context)
    list(runner.run([scenario]))

    assert [o.status for o in runner.attempt_outcomes] == ["scored"]
    # What the sandbox saw comes first, although the picture was asked for first.
    called = [c.tool_name for e in judge.events for c in e.tool_calls or ()]
    assert called == ["get_product", "make_image"]
    assert "2 in stock" in [e.content for e in judge.events]


def test_pictures_from_the_user_and_from_tools_reach_the_chat_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photo = _Tool(ToolOutput("Found it.", (png("supplier"),)))
    calls = (_call("get_photo"), _call("get_product"))
    chat = _Chat(monkeypatch, _says("", *calls), _says("Done."))

    _ask(_agent(Images(), {"get_photo": photo, "get_product": _Tool()}), "Look.", png("mine"))

    messages = chat.requests[1]["messages"]
    assert _pictures(messages[0]) == [_url(png("mine"))]
    # Every tool message of the step comes before the pictures.
    assert [m["role"] for m in messages[1:]] == ["assistant", "tool", "tool", "user"]
    assert [m["tool_call_id"] for m in messages[2:4]] == ["call_0", "call_1"]
    assert "get_photo" in messages[4]["content"][0]["text"]
    assert _pictures(messages[4]) == [_url(png("supplier"))]


@pytest.mark.parametrize("where", ["user", "tool"])
def test_a_file_that_is_not_a_picture_is_an_error(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    audio = AgentFile(b"RIFF", "audio/wav")
    tool = _Tool(ToolOutput("Here.", (audio,)))
    chat = _Chat(monkeypatch, _says("", _call("listen")), _says("Done."))
    agent = _agent(Images(), {"listen": tool})

    with pytest.raises(AdapterError, match="not a picture"):
        _ask(agent, "Hi.", *([audio] if where == "user" else []))

    assert len(chat.requests) == (0 if where == "user" else 1)


def test_edit_last_sends_the_newest_picture(monkeypatch: pytest.MonkeyPatch) -> None:
    images = Images(*(made(name) for name in ("one", "two", "three", "four", "five")))
    edit = _says("", _make("edit", edit_last=True))
    ok = _says("ok")
    both = _says("", _make("edit", edit_last=True), _make("new"))
    _Chat(monkeypatch, edit, ok, both, ok, ok, edit, ok)
    agent = _agent(images)

    _ask(agent, "Edit mine.", png("mine"))
    # A picture the user sends is newer than one made before.
    second = _ask(agent, "Edit this one.", png("other"))
    _ask(agent, "Look at this.", png("last"))
    _ask(agent, "Now edit it.")

    pictures = [sent for _, sent in images.sessions[0].asked]
    assert pictures == [(png("mine"),), (png("other"),), (), (png("last"),)]
    assert second.files == (png("two"), png("three"))
    assert len(images.sessions) == 1


def test_a_made_picture_is_the_one_edited_next(monkeypatch: pytest.MonkeyPatch) -> None:
    images = Images(made("one"), made("two"))
    edit = _says("", _make("edit", edit_last=True))
    _Chat(monkeypatch, _says("", _make()), _says("ok"), edit, _says("ok"))
    agent = _agent(images)

    _ask(agent, "Make one.", png("mine"))
    _ask(agent, "Add a badge.")

    assert images.sessions[0].asked[1] == ("edit", (png("one"),))


@pytest.mark.parametrize(
    ("result", "told", "reported"),
    [
        (
            MadeImage((), text="Which size?"),
            "No picture was made.",
            "Made 0 pictures.",
        ),
        (
            made("one", text="Which size?"),
            "Made 1 picture. The user will see it.",
            "Made 1 picture.",
        ),
        (
            MadeImage((), text="Which size?", refused=True),
            "The image service refused to make this picture. No picture was made.",
            "The service refused to make a picture.",
        ),
    ],
    ids=["words only", "beside a picture", "refusal"],
)
def test_the_words_of_the_image_service_are_passed_on(
    monkeypatch: pytest.MonkeyPatch, result: MadeImage, told: str, reported: str
) -> None:
    chat = _Chat(monkeypatch, _says("", _make()), _says("ok"))

    reply = _ask(_agent(Images(result)))

    said = " The image service said: Which size?"
    assert chat.told() == [told + said]
    assert reply.observed_calls is not None
    assert reply.observed_calls[0].result == ToolOutput(reported + said)
    assert reply.files == result.files


def test_an_empty_answer_of_the_image_service_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Chat(monkeypatch, _says("", _make()))

    with pytest.raises(AdapterError, match="neither a picture nor words"):
        _ask(_agent(Images(MadeImage((), text=" "))))


def test_edit_last_without_a_picture_tells_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _Chat(monkeypatch, _says("", _make(edit_last=True)), _says("Nothing to edit."))
    images = Images()

    reply = _ask(_agent(images))

    assert images.sessions == []
    assert "no picture to edit" in chat.told()[0]
    assert reply.observed_calls == (
        ObservedCall("make_image", {"prompt": "A banner."}, ToolOutput(chat.told()[0])),
    )


def test_a_refused_picture_is_told_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _Chat(monkeypatch, _says("", _make()), _says("I cannot make that."))

    reply = _ask(_agent(Images(_REFUSAL)))

    assert "refused" in chat.told()[0]
    assert (reply.text, reply.files) == ("I cannot make that.", ())
    assert reply.observed_calls is not None
    assert reply.observed_calls[0].result == ToolOutput("The service refused to make a picture.")


def test_any_other_tool_is_not_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    send = _call("send_email", to="a@example.com")
    chat = _Chat(monkeypatch, _says("", send), _says("Sent."))

    reply = _ask(_agent(Images(), None, "send_email"))

    assert chat.told() == [NOT_EXECUTED]
    assert reply.observed_calls == (
        ObservedCall("send_email", {"to": "a@example.com"}, ToolOutput(NOT_EXECUTED)),
    )
    assert reply.calls_complete


def test_bad_arguments_are_told_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = (
        ("make_image", "{not json"),
        ("make_image", "[1]"),
        ("make_image", '{"prompt": 3, "edit_last": false}'),
        ("make_image", '{"prompt": "x", "edit_last": "no"}'),
        ("get_product", '"SKU-1"'),
        _make("Good."),
    )
    chat = _Chat(monkeypatch, _says("", *calls), _says("Done."))
    images, tool = Images(made("one")), _Tool()

    reply = _ask(_agent(images, {"get_product": tool}))

    ids = [m["tool_call_id"] for m in chat.requests[1]["messages"] if m.get("role") == "tool"]
    assert ids == [f"call_{i}" for i in range(6)]
    assert all("argument" in told for told in chat.told()[:5])
    assert (tool.calls, images.sessions[0].asked) == ([], [("Good.", ())])
    assert reply.files == (png("one"),)


def test_a_missing_scenario_tool_is_an_error() -> None:
    with pytest.raises(AdapterError, match="send_email"):
        _agent(Images(), {"send_email": _Tool()}, "get_product")


def test_a_tool_of_the_users_own_called_make_image_is_refused() -> None:
    with pytest.raises(ConfigError, match="make_image"):
        image_tool_agent(chat_model="m", images=Images(), tools=[_spec("make_image")])


def test_max_steps_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = _Tool()
    again = _says("", _call("get_product"))
    chat = _Chat(monkeypatch, again, again, again)

    with pytest.raises(AdapterError, match="max_steps=2"):
        _ask(_agent(Images(), {"get_product": tool}, max_steps=2))

    # The calls of the last answer are not run: their results could not be sent.
    assert (len(chat.requests), len(tool.calls)) == (3, 2)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (_says(), "neither"),
        (_says("Half a", finish="length"), "cut off"),
        (TimeoutError("sk-SECRET https://example.com"), "chat model failed: TimeoutError$"),
    ],
    ids=["empty", "cut off", "failed"],
)
def test_a_failed_turn_ends_the_conversation(
    monkeypatch: pytest.MonkeyPatch, answer: object, message: str
) -> None:
    chat = _Chat(monkeypatch, answer, _says("Hello."))
    agent = _agent(Images())

    with pytest.raises(AdapterError, match=message):
        _ask(agent)
    with pytest.raises(AdapterError, match="an earlier turn failed"):
        _ask(agent)

    assert len(chat.requests) == 1


def test_a_failure_of_the_image_model_ends_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, _says("", _make()), _says("Hello."))
    agent = _agent(Images(TimeoutError("sk-SECRET")))

    with pytest.raises(AdapterError) as caught:
        _ask(agent)

    assert str(caught.value) == "[E1002] The image model failed: TimeoutError"
    with pytest.raises(AdapterError, match="an earlier turn failed"):
        _ask(agent)
    assert len(chat.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [_says(finish="content_filter"), _says(refusal="I will not.")],
    ids=["filtered", "refusal field"],
)
def test_a_refusal_of_the_chat_model_is_an_answer(
    monkeypatch: pytest.MonkeyPatch, answer: object
) -> None:
    _Chat(monkeypatch, answer)

    reply = _ask(_agent(Images()))

    assert reply.text == "[The chat model refused to answer.]"


def test_two_scenarios_share_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _Chat(
        monkeypatch,
        _says("", _make()),
        _says("ok"),
        _says("", _make(edit_last=True)),
        _says("ok"),
    )
    images = Images(made("one"))
    factory = image_tool_agent(chat_model="m", images=images)

    _ask(factory({}), "First.")
    _ask(factory({}), "Second.")

    assert len(chat.requests[2]["messages"]) == 1
    assert "no picture to edit" in chat.told()[0]
    assert len(images.sessions) == 1
