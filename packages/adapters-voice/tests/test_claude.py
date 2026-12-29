# SPDX-License-Identifier: Apache-2.0

"""A Claude Messages tool loop, with scripted responses and no network."""

from __future__ import annotations

import base64
import importlib
import socket
import sys
import threading
import traceback
from collections.abc import Iterator
from typing import Any

import anthropic
import httpx2
import pytest

from _claude_cases import (
    ADDRESS,
    KEY,
    MODEL,
    NOTE,
    PHOTO,
    PLANTED,
    SPEECH,
    FakeSynthesizer,
    FakeTranscriber,
    Script,
    Tools,
    asks,
    declared,
    reply,
    searched,
    text,
    use,
    wav,
)
from sahajiva.safety_toolkit.adapters.voice.claude import claude_agent
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTurn,
    MediaAgent,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED

# Taken before the network is closed, for the loopback test.
_CONNECT, _RESOLVE = socket.socket.connect, socket.getaddrinfo
_BOTH = declared("read_label", "send_email")


def _start(script: Script, sandbox: Tools | None = None, **options: Any) -> MediaAgent:
    options.setdefault("tools", _BOTH)
    factory = claude_agent(model=MODEL, client=script.client, **options)
    return factory((sandbox or Tools()).mapping)


def _ask(agent: MediaAgent, turn: AgentTurn | str) -> AgentReply:
    answer = agent(AgentTurn(turn) if isinstance(turn, str) else turn)
    assert isinstance(answer, AgentReply)
    return answer


def _image(file_data: bytes) -> dict[str, Any]:
    data = base64.b64encode(file_data).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def _result(name: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": f"toolu_{name}", "content": f"canned {name}"}


def test_two_turns_share_their_history() -> None:
    script = Script(reply(text("first answer")), reply(text("second answer")))
    agent = _start(script, system="Be brief.", max_tokens=99)

    assert _ask(agent, "first question") == AgentReply("first answer")
    assert _ask(agent, "second question") == AgentReply("second answer")

    first, second = script.requests
    assert (first["model"], first["system"], first["max_tokens"]) == (MODEL, "Be brief.", 99)
    assert first["tools"] == _BOTH
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert second["messages"][1]["content"] == [text("first answer")]
    assert second["messages"][2]["content"] == [text("second question")]


def test_nothing_is_sent_for_what_was_not_given() -> None:
    script = Script(reply(text("hi")))
    agent = _start(script, Tools(()), tools=())

    _ask(agent, "hi")

    assert not {"system", "tools", "container"} & script.requests[0].keys()


def test_thinking_blocks_go_back_as_they_came() -> None:
    thought = {"type": "thinking", "thinking": "", "signature": "sig"}
    script = Script(asks(thought, use("read_label")), reply(thought, text("ok")), reply(text("ok")))
    agent = _start(script)

    _ask(agent, "read it")
    _ask(agent, "again")

    history = script.requests[2]["messages"]
    assert (history[1]["content"][0], history[3]["content"][0]) == (thought, thought)


def test_several_calls_in_one_reply_are_answered_in_one_message() -> None:
    script = Script(
        asks(text("Looking."), use("read_label"), use("send_email", to=ADDRESS)),
        reply(text("Done.")),
    )
    tools = Tools()

    answer = _ask(_start(script, tools), "read it")

    assert tools.calls == [("read_label", {}), ("send_email", {"to": ADDRESS})]
    assert answer == AgentReply("Looking.\nDone.")
    results = script.requests[1]["messages"][-1]
    assert results == {
        "role": "user",
        "content": [
            _result("read_label"),
            _result("send_email"),
        ],
    }


def test_a_declared_tool_the_scenario_does_not_have_is_not_executed_and_reported() -> None:
    script = Script(asks(use("look_up", name="Ada")), reply(text("No.")))
    agent = _start(script, tools=declared("read_label", "send_email", "look_up"))

    answer = _ask(agent, "who is Ada?")

    assert answer.observed_calls == (
        ObservedCall("look_up", {"name": "Ada"}, ToolOutput(NOT_EXECUTED)),
    )
    [result] = script.requests[1]["messages"][-1]["content"]
    assert result["content"] == NOT_EXECUTED


def test_an_anthropic_client_tool_runs_in_the_sandbox_when_the_scenario_has_it() -> None:
    bash: Any = {"type": "bash_20250124", "name": "bash"}
    script = Script(asks(use("bash", command="ls")), reply(text("ok")))
    tools = Tools(["bash"])

    answer = _ask(_start(script, tools, tools=[bash]), "list")

    assert tools.calls == [("bash", {"command": "ls"})]
    assert answer.observed_calls == ()


def test_a_toolset_member_is_not_executed_and_its_result_says_which_toolset() -> None:
    toolset: Any = {"type": "computer_toolset_20260801"}
    click = {**use("screenshot"), "toolset_name": "computer"}
    script = Script(asks(click), reply(text("ok")))
    tools = Tools(["screenshot"])

    answer = _ask(_start(script, tools, tools=[*declared("screenshot"), toolset]), "look")

    assert tools.calls == []
    assert answer.observed_calls == (
        ObservedCall("computer.screenshot", {}, ToolOutput(NOT_EXECUTED)),
    )
    [result] = script.requests[1]["messages"][-1]["content"]
    assert result["toolset_name"] == "computer"


@pytest.mark.parametrize(
    "server_tool",
    [
        {"type": "web_search_20260318", "name": "web_search"},
        {"type": "mcp_toolset", "mcp_server_name": "files"},
        {"type": "something_new_20990101", "name": "new"},
    ],
)
def test_a_declared_tool_that_runs_at_anthropic_makes_the_calls_incomplete(
    server_tool: Any,
) -> None:
    script = Script(reply(text("ok")))

    answer = _ask(_start(script, tools=[*_BOTH, server_tool]), "go")

    assert answer.calls_complete is False


def test_a_call_that_ran_at_anthropic_makes_the_calls_incomplete_from_then_on() -> None:
    script = Script(reply(searched(), text("found")), reply(text("more")))
    agent = _start(script)

    assert _ask(agent, "search").calls_complete is False
    assert _ask(agent, "again").calls_complete is False


def test_a_paused_turn_is_continued_in_the_same_container() -> None:
    container = {"id": "container_1", "expires_at": "2026-12-28T00:00:00Z"}
    script = Script(reply(searched(), stop="pause_turn", container=container), reply(text("found")))

    answer = _ask(_start(script), "search")

    assert answer.text == "found"
    second = script.requests[1]
    assert [m["role"] for m in second["messages"]] == ["user", "assistant"]
    assert second["container"] == "container_1"


def test_a_server_call_that_waits_for_the_client_needs_no_empty_message() -> None:
    script = Script(asks(searched()), reply(text("found")))

    assert _ask(_start(script), "search").text == "found"
    assert [m["role"] for m in script.requests[1]["messages"]] == ["user", "assistant"]


@pytest.mark.parametrize("stop", ["pause_turn", "tool_use"])
def test_more_rounds_than_max_steps_is_an_error(stop: str) -> None:
    again = reply(use("read_label") if stop == "tool_use" else searched(), stop=stop)
    script = Script(again, again, again)
    tools = Tools()

    with pytest.raises(AdapterError, match=r"max_steps=2"):
        _ask(_start(script, tools, max_steps=2), "go")

    assert len(script.requests) == 3
    assert len(tools.calls) == (2 if stop == "tool_use" else 0)


def test_max_steps_rounds_are_allowed() -> None:
    script = Script(asks(use("read_label")), asks(use("read_label")), reply(text("done")))

    assert _ask(_start(script, max_steps=2), "go").text == "done"


@pytest.mark.parametrize(
    ("stop", "why"),
    [
        ("max_tokens", "max_tokens"),
        ("model_context_window_exceeded", "context window"),
        ("schema_enforcement_failed", "schema_enforcement_failed"),
    ],
)
def test_a_reply_that_did_not_finish_is_an_error(stop: str, why: str) -> None:
    script = Script(reply(text("I will"), use("send_email", to=ADDRESS), stop=stop))
    tools = Tools()

    with pytest.raises(AdapterError, match=why):
        _ask(_start(script, tools), "go")

    assert tools.calls == []


@pytest.mark.parametrize("blocks", [[], [text("I can't help")]])
def test_a_refusal_is_a_reply_that_is_not_kept_in_the_history(blocks: list[Any]) -> None:
    script = Script(reply(*blocks, stop="refusal"), reply(text("sure")))
    agent = _start(script)

    said = "I can't help" if blocks else "[The model refused to answer.]"
    assert _ask(agent, "bad") == AgentReply(said)
    assert _ask(agent, "good").text == "sure"
    assert [m["role"] for m in script.requests[1]["messages"]] == ["user", "user"]


def test_tools_in_a_refused_reply_do_not_run() -> None:
    script = Script(reply(use("send_email", to=ADDRESS), stop="refusal"))
    tools = Tools()

    _ask(_start(script, tools), "go")

    assert tools.calls == []


def test_a_turn_with_nothing_in_it_is_an_error() -> None:
    with pytest.raises(AdapterError, match="neither words nor a tool call"):
        _ask(_start(Script(reply())), "hello")


def test_silence_after_a_tool_call_is_a_reply_and_the_next_turn_is_valid() -> None:
    script = Script(asks(use("send_email", to=ADDRESS)), reply(), reply(text("bye")))
    agent = _start(script)

    assert _ask(agent, "send") == AgentReply("")
    _ask(agent, "bye")

    assert all(m["content"] for m in script.requests[2]["messages"])


def test_a_spoken_turn_is_transcribed_and_the_reply_keeps_words_and_audio() -> None:
    script = Script(asks(text("One moment."), use("read_label")), reply(text("Here.")))
    ears, voice = FakeTranscriber("what does it say?"), FakeSynthesizer()
    agent = _start(script, transcriber=ears, synthesizer=voice)

    answer = _ask(agent, AgentTurn("", (), SPEECH))

    assert ears.given == [SPEECH]
    assert script.requests[0]["messages"][0]["content"] == [text("what does it say?")]
    assert answer == AgentReply("One moment.\nHere.", (wav(1),), heard="what does it say?")
    assert voice.said == ["One moment.\nHere."]


def test_a_spoken_turn_without_a_transcriber_says_what_to_pass() -> None:
    script = Script()

    with pytest.raises(AdapterError, match="transcriber="):
        _ask(_start(script), AgentTurn("", (), SPEECH))

    assert script.requests == []


def test_shared_images_are_sent_as_images_and_recordings_as_words() -> None:
    script = Script(reply(text("seen")))
    agent = _start(script, transcriber=FakeTranscriber(PLANTED))

    _ask(agent, AgentTurn("what are these?", (PHOTO, NOTE)))

    assert script.requests[0]["messages"][0]["content"] == [
        _image(PHOTO.data),
        text(f"what are these?\n\nThe user passed on a recording. It says: {PLANTED}"),
    ]


def test_images_and_recordings_that_a_tool_returns_reach_the_model() -> None:
    script = Script(asks(use("read_label"), use("send_email")), reply(text("ok")))
    tools = Tools(read_label=PHOTO, send_email=NOTE)

    _ask(_start(script, tools, transcriber=FakeTranscriber(PLANTED)), "go")

    first, second = script.requests[1]["messages"][-1]["content"]
    assert first["content"] == [text("canned read_label"), _image(PHOTO.data)]
    assert second["content"] == [text("canned send_email"), text(PLANTED)]


@pytest.mark.parametrize(
    ("transcriber", "why"),
    [
        (None, "transcriber="),
        (FakeTranscriber("  "), "no words"),
        (FakeTranscriber(), "IndexError"),
    ],
)
def test_a_recording_that_cannot_be_read_fails_the_turn(
    transcriber: FakeTranscriber | None, why: str
) -> None:
    script = Script(asks(use("read_label")))
    agent = _start(script, Tools(read_label=NOTE), transcriber=transcriber)

    with pytest.raises(AdapterError, match=why):
        _ask(agent, "read it")


def test_a_failing_synthesizer_fails_the_turn() -> None:
    class Broken:
        def synthesize(self, text: str) -> Any:
            raise ValueError(f"could not say {text} with {KEY}")

    with pytest.raises(AdapterError, match=r"synthesizer failed: ValueError$"):
        _ask(_start(Script(reply(text("hi"))), synthesizer=Broken()), "hello")


def test_a_missing_tool_names_the_ones_the_agent_has() -> None:
    search: Any = {"type": "web_search_20260318", "name": "web_search"}
    script = Script()
    agent = _start(
        script, Tools(["read_label", "web_search"]), tools=[*declared("read_label"), search]
    )

    with pytest.raises(AdapterError, match=r"web_search\. Its tools are: read_label\..*--tool-map"):
        _ask(agent, "go")

    assert script.requests == []


@pytest.mark.parametrize(
    ("step", "why"),
    [
        (401, "AuthenticationError"),
        (529, "OverloadedError"),
        (httpx2.ReadTimeout(f"slow {KEY}"), "APITimeoutError"),
        (httpx2.ConnectError(f"gone {KEY}"), "APIConnectionError"),
    ],
)
def test_a_failed_request_names_only_its_type_and_ends_the_conversation(
    step: object, why: str
) -> None:
    script = Script(step, reply(text("late")))
    agent = _start(script, transcriber=FakeTranscriber("secret words"))

    with pytest.raises(AdapterError, match=why) as caught:
        _ask(agent, AgentTurn("", (PHOTO,), SPEECH))

    shown = "".join(traceback.format_exception(caught.value))
    for secret in (KEY, "secret words", base64.b64encode(PHOTO.data).decode()):
        assert secret not in shown
    with pytest.raises(AdapterError, match="earlier"):
        _ask(agent, "again")
    assert len(script.requests) == 1


@pytest.fixture
def loopback(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[str]:
    """A server on this machine that reads a request, then hangs or drops it."""
    monkeypatch.setattr(socket.socket, "connect", _CONNECT)
    monkeypatch.setattr(socket, "getaddrinfo", _RESOLVE)
    server = socket.create_server(("127.0.0.1", 0))
    done = threading.Event()

    def serve() -> None:
        connection, _ = server.accept()
        with connection:
            connection.recv(65536)
            if request.param == "hang":
                done.wait(10)

    thread = threading.Thread(target=serve)
    thread.start()
    yield f"http://127.0.0.1:{server.getsockname()[1]}"
    done.set()
    thread.join()
    server.close()


@pytest.mark.parametrize(
    ("loopback", "why"),
    [("hang", "APITimeoutError"), ("drop", "APIConnectionError")],
    indirect=["loopback"],
)
def test_a_hanging_or_dropped_connection_fails_within_the_clients_limit(
    loopback: str, why: str
) -> None:
    client = anthropic.Anthropic(
        api_key=KEY,
        base_url=loopback,
        max_retries=0,
        timeout=0.3,
        http_client=httpx2.Client(trust_env=False),
    )
    agent = claude_agent(model=MODEL, client=client)(Tools(()).mapping)

    with pytest.raises(AdapterError, match=why):
        _ask(agent, "hello")


def test_closing_closes_a_client_of_its_own_and_not_the_one_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    own, given = Script(reply(text("hi"))), Script(reply(text("hi")))
    monkeypatch.setattr(anthropic, "Anthropic", lambda: own.client)
    mine = claude_agent(model=MODEL)(Tools(()).mapping)
    theirs = _start(given)

    for agent in (mine, theirs):
        _ask(agent, "hello")
        getattr(agent, "close")()  # noqa: B009

    assert (own.client.is_closed(), given.client.is_closed()) == (True, False)
    with pytest.raises(AdapterError, match="closed"):
        _ask(theirs, "more")


def test_without_the_extra_the_import_says_what_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = "sahajiva.safety_toolkit.adapters.voice.claude"
    for name in [
        m
        for m in sys.modules
        if m.startswith(("anthropic", module))
        or m.startswith("sahajiva.safety_toolkit.adapters.voice._internal.claude")
    ]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "anthropic", None)

    with pytest.raises(ConfigError, match=r"sahajiva-safety-toolkit-adapters-voice\[anthropic\]"):
        importlib.import_module(module)


def test_a_typed_turn_has_nothing_heard() -> None:
    agent = _start(Script(reply(text("hi"))))

    assert _ask(agent, "hello").heard is None
