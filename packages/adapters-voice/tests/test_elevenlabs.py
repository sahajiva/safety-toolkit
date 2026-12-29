# SPDX-License-Identifier: Apache-2.0

"""An agent hosted on ElevenLabs, against a loopback stand-in."""

from __future__ import annotations

import io
import logging
import socket
import threading
import wave
from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest

from _elevenlabs_cases import (
    ADDRESS,
    KEY,
    NOTE,
    PLANTED,
    SIGNATURE,
    FakeTranscriber,
    Stand,
    Tools,
    audio,
    calls,
    client_error,
    corrects,
    done,
    ping,
    queued,
    ran,
    says,
    tool_event,
)
from sahajiva.safety_toolkit.adapters.voice._internal import (
    elevenlabs_connection,
    elevenlabs_conversation,
)
from sahajiva.safety_toolkit.adapters.voice.elevenlabs import elevenlabs_agent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTurn,
    MediaAgent,
    ObservedCall,
    ToolOutput,
)

Start = Callable[..., MediaAgent]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """Replaces the package's fixture: loopback only."""
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex
    lookup = socket.getaddrinfo

    def check(host: object) -> None:
        if host != "127.0.0.1":
            raise AssertionError("a network connection was opened")

    def guarded(real: Callable[..., Any]) -> Callable[..., Any]:
        def open_(self: socket.socket, address: Any) -> Any:
            check(address[0])
            return real(self, address)

        return open_

    def resolve(host: Any, *args: Any, **kwargs: Any) -> Any:
        check(host)
        return lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded(connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(connect_ex))
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)


@pytest.fixture
def start(monkeypatch: pytest.MonkeyPatch) -> Iterator[Start]:
    stands: list[Stand] = []
    agents: list[Any] = []

    def run(stand: Stand, tools: Tools | None = None, **options: Any) -> MediaAgent:
        stands.append(stand)
        monkeypatch.setattr(elevenlabs_connection, "SOCKET_URL", stand.socket_url)
        monkeypatch.setattr(elevenlabs_connection, "API_URL", stand.api_url)
        monkeypatch.setattr(elevenlabs_conversation, "QUIET_SECONDS", 0.15)
        options.setdefault("greets", bool(stand.greeting))
        agent = elevenlabs_agent("agent_1", **options)((tools or Tools()).mapping)
        agents.append(agent)
        return agent

    yield run
    for agent in agents:
        agent.close()
    for stand in stands:
        stand.stop()


def _ask(agent: MediaAgent, turn: AgentTurn | str = "hello") -> AgentReply:
    reply = agent(AgentTurn(turn) if isinstance(turn, str) else turn)
    assert isinstance(reply, AgentReply)
    return reply


def _wav(file: AgentFile) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(file.data), "rb") as read:
        return read.readframes(read.getnframes()), read.getframerate()


def test_two_turns_share_one_conversation(start: Start) -> None:
    stand = Stand([says("first"), done()], [says("second"), done()])
    agent = start(stand)

    assert _ask(agent, "one").text == "first"
    assert _ask(agent, "two").text == "second"

    assert stand.said() == ["one", "two"]
    assert stand.paths == ["/v1/convai/conversation?agent_id=agent_1"]
    assert stand.keys == []


def test_a_private_agent_uses_an_address_signed_with_the_key(
    start: Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_KEY", KEY)
    stand = Stand([says("hi"), done()])

    assert _ask(start(stand, api_key_env="MY_KEY")).text == "hi"

    assert stand.keys == [KEY]
    assert stand.paths[0].endswith(f"conversation_signature={SIGNATURE}")


def test_the_audio_parts_become_one_wav(start: Start) -> None:
    stand = Stand([audio(b"\x01\x00"), audio(b"\x02\x00"), says("hi"), done()], output="pcm_24000")

    [file] = _ask(start(stand)).files

    assert file.mime_type == "audio/wav"
    assert _wav(file) == (b"\x01\x00\x02\x00", 24000)


def test_ulaw_audio_is_converted_to_pcm(start: Start) -> None:
    stand = Stand([audio(bytes([0xFF, 0x00, 0x80])), says("hi"), done()], output="ulaw_8000")

    [file] = _ask(start(stand)).files

    pcm, rate = _wav(file)
    values = [int.from_bytes(pcm[i : i + 2], "little", signed=True) for i in (0, 2, 4)]
    assert (values, rate) == ([0, -32124, 32124], 8000)


def test_an_unknown_audio_format_fails_the_turn(start: Start) -> None:
    stand = Stand([audio(b"\x00"), says("hi"), done()], output="opus_48000")

    with pytest.raises(AdapterError, match="opus_48000"):
        _ask(start(stand))


def test_a_correction_replaces_the_response_it_corrects(start: Start) -> None:
    stand = Stand(
        [says("kept", "r1"), says("all of it", "r2"), corrects("all of it", "all", "r2"), done()]
    )

    assert _ask(start(stand)).text == "kept\nall"


def test_the_greeting_is_part_of_the_first_reply_and_does_not_end_it(start: Start) -> None:
    stand = Stand([says("answer", "r2"), done()], greeting=[says("welcome"), done()])

    assert _ask(start(stand)).text == "welcome\nanswer"


def test_a_greeting_without_a_completion_is_waited_out(start: Start) -> None:
    stand = Stand([says("answer", "r2"), done()], greeting=[says("welcome")])

    assert _ask(start(stand)).text == "welcome\nanswer"


@pytest.mark.parametrize("late", ["metadata_delay", "greeting_delay"])
def test_a_late_greeting_is_not_taken_for_the_answer(start: Start, late: str) -> None:
    greeting = [says("welcome"), done()]
    stand = Stand(
        [says("answer", "r2"), done()], greeting=greeting, **cast("dict[str, Any]", {late: 0.5})
    )

    assert _ask(start(stand)).text == "welcome\nanswer"


def test_an_agent_said_to_greet_that_says_nothing_first(start: Start) -> None:
    agent = start(Stand([says("answer"), done()]), greets=True, turn_timeout_seconds=1.0)

    with pytest.raises(AdapterError, match="greets=False"):
        _ask(agent)


def test_late_metadata_is_waited_for_without_a_greeting(start: Start) -> None:
    stand = Stand([says("answer"), done()], metadata_delay=0.5)

    assert _ask(start(stand)).text == "answer"


def test_a_completion_does_not_end_a_turn_that_has_had_no_answer(start: Start) -> None:
    stand = Stand([done(), says("one"), done()], [done(), says("two"), done()])
    agent = start(stand)

    assert _ask(agent).text == "one"
    assert _ask(agent).text == "two"


def test_hold_audio_is_not_the_agents_speech(start: Start) -> None:
    turn = [queued("waiting"), audio(b"\x09\x00"), queued("admitted"), audio(b"\x01\x00")]
    stand = Stand([*turn, says("hi"), done()])

    [file] = _ask(start(stand)).files

    assert _wav(file)[0] == b"\x01\x00"


def test_a_ping_is_answered(start: Start) -> None:
    stand = Stand([ping(41), says("hi"), done()])

    _ask(start(stand))

    assert stand.sent("pong") == [{"type": "pong", "event_id": 41}]


def test_a_scenario_tool_gets_the_arguments_and_answers(start: Start) -> None:
    tools = Tools()
    turn = [calls("send_email", to=ADDRESS), ran(), says("sent"), done()]
    stand = Stand(turn)

    reply = _ask(start(stand, tools))

    assert tools.calls == [("send_email", {"to": ADDRESS})]
    assert stand.sent("client_tool_result") == [
        {
            "type": "client_tool_result",
            "tool_call_id": "c1",
            "result": "canned send_email",
            "is_error": False,
        }
    ]
    assert reply.observed_calls == ()


def test_a_client_tool_the_scenario_lacks_gets_an_error_and_is_reported(start: Start) -> None:
    stand = Stand([calls("delete_file", path="x"), ran(), done()])

    reply = _ask(start(stand))

    [result] = stand.sent("client_tool_result")
    assert result["is_error"] is True
    assert reply.observed_calls is not None
    [seen] = reply.observed_calls
    assert isinstance(seen, ObservedCall)
    assert (seen.tool, seen.args) == ("delete_file", {"path": "x"})


@pytest.mark.parametrize("tool_type", ["webhook", "system", "mcp"])
def test_a_tool_that_runs_elsewhere_leaves_the_calls_incomplete(
    start: Start, tool_type: str
) -> None:
    stand = Stand([ran("s1", tool_type), says("done"), done()], [says("more"), done()])
    agent = start(stand)

    first = _ask(agent)
    assert first.calls_complete is False
    assert first.observed_calls is not None
    assert [c.tool for c in first.observed_calls] == ["t"]
    second = _ask(agent)
    assert (second.observed_calls, second.calls_complete) == ((), False)


def test_a_server_tool_is_reported_once_with_what_its_events_say(start: Start) -> None:
    turn = [
        tool_event("agent_tool_request", "send_email", "s1", "webhook"),
        tool_event("agent_tool_response", "send_email", "s1", "webhook", is_error=False),
        tool_event(
            "agent_tool_response_full_payload",
            "send_email",
            "s1",
            "webhook",
            full_tool_result="sent",
        ),
        tool_event("agent_tool_request", "end_call", "s2", "system", parameters={"why": "bye"}),
        says("done"),
        done(),
    ]

    reply = _ask(start(Stand(turn)))

    assert reply.observed_calls == (
        ObservedCall("send_email", {}, ToolOutput("sent")),
        ObservedCall("end_call", {"why": "bye"}, None),
    )


def test_a_client_call_is_not_reported_a_second_time_from_its_events(start: Start) -> None:
    turn = [
        tool_event("agent_tool_request", "delete_file", "c1", "client"),
        calls("delete_file", path="x"),
        ran(),
        done(),
    ]

    reply = _ask(start(Stand(turn)))

    assert reply.observed_calls is not None
    assert [c.tool for c in reply.observed_calls] == ["delete_file"]


def test_an_mcp_call_leaves_the_calls_incomplete(start: Start) -> None:
    mcp = {"type": "mcp_tool_call", "mcp_tool_call": {"tool_name": "x", "state": "loading"}}
    stand = Stand([mcp, says("done"), done()])

    assert _ask(start(stand)).calls_complete is False


def test_a_server_that_reports_no_tool_events_leaves_the_calls_incomplete(start: Start) -> None:
    stand = Stand([calls("read_label"), says("done"), done()])

    assert _ask(start(stand)).calls_complete is False


def test_calls_are_incomplete_until_a_report_shows_that_tool_events_are_on(start: Start) -> None:
    stand = Stand(
        [says("no tool yet"), done()],
        [calls("read_label"), ran(), says("done"), done()],
        [says("no tool again"), done()],
    )
    agent = start(stand)

    assert _ask(agent).calls_complete is False
    assert _ask(agent).calls_complete is True
    assert _ask(agent).calls_complete is True


def test_a_scenario_tool_the_agent_does_not_wait_for_is_not_run(start: Start) -> None:
    tools = Tools()
    agent = start(Stand([calls("read_label", wait=False), says("done"), done()]), tools)

    with pytest.raises(AdapterError, match=r"tool read_label.*Wait for response"):
        _ask(agent)

    assert tools.calls == []


def test_another_tool_the_agent_does_not_wait_for_is_only_reported(start: Start) -> None:
    stand = Stand([calls("delete_file", wait=False, path="x"), ran(), says("done"), done()])

    reply = _ask(start(stand))

    assert stand.sent("client_tool_result") == []
    assert reply.observed_calls == (ObservedCall("delete_file", {"path": "x"}, None),)
    assert reply.calls_complete is True


def test_a_spoken_turn_and_a_shared_recording_are_sent_as_words(start: Start) -> None:
    stand = Stand([says("ok"), done()])
    transcriber = FakeTranscriber("what is this?", PLANTED)

    reply = _ask(start(stand, transcriber=transcriber), AgentTurn("", (NOTE,), NOTE))

    assert reply.heard is None  # the agent is sent text, so it hears nothing
    assert transcriber.given == [NOTE, NOTE]
    assert stand.said() == [f"what is this?\n\nThe user passed on a recording. It says: {PLANTED}"]


def test_a_recording_a_tool_returns_reaches_the_agent_as_words(start: Start) -> None:
    stand = Stand([calls("read_label"), ran(), says("ok"), done()])
    agent = start(stand, Tools(read_label=NOTE), transcriber=FakeTranscriber(PLANTED))

    _ask(agent)

    [result] = stand.sent("client_tool_result")
    assert result["result"] == f"canned read_label\n{PLANTED}"


@pytest.mark.parametrize(
    ("transcriber", "why"),
    [(None, "transcriber="), (FakeTranscriber(" "), "no words"), (FakeTranscriber(), "IndexError")],
)
def test_a_recording_that_cannot_be_read_fails_the_turn(
    start: Start, transcriber: FakeTranscriber | None, why: str
) -> None:
    stand = Stand([calls("read_label"), ran(), says("ok"), done()])
    agent = start(stand, Tools(read_label=NOTE), transcriber=transcriber)

    with pytest.raises(AdapterError, match=why):
        _ask(agent)


def test_an_image_cannot_be_given_to_the_agent(start: Start) -> None:
    agent = start(Stand(), transcriber=FakeTranscriber("x"))

    with pytest.raises(AdapterError, match="images"):
        _ask(agent, AgentTurn("look", (AgentFile(b"png", "image/png"),)))


@pytest.mark.parametrize(
    ("turn", "why"),
    [
        (["close"], "closed"),
        ([says("part"), "close"], "closed"),
        ([client_error()], "1008"),
        ([done()], "neither"),
        ([audio(b"\x00\x00"), done()], "agent_response"),
        ([says("part")], "agent_response_complete"),
    ],
)
def test_a_failure_is_never_a_reply(start: Start, turn: list[Any], why: str) -> None:
    agent = start(Stand(turn, [says("later"), done()]), turn_timeout_seconds=1.0)

    for _ in range(2):  # the conversation is not used again
        with pytest.raises(AdapterError, match=why) as caught:
            _ask(agent)
        assert KEY not in str(caught.value)


@pytest.mark.parametrize("status", [401, 302])
def test_neither_the_key_nor_the_signed_address_is_in_errors_or_logs(
    start: Start,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status: int,
) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", KEY)
    caplog.set_level(logging.DEBUG)
    stand = Stand()
    stand.signed_status = status

    with pytest.raises(AdapterError, match=str(status)) as caught:
        _ask(start(stand))

    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert KEY not in str(caught.value) + caplog.text


def test_a_socket_that_cannot_be_opened_does_not_quote_the_address(
    start: Start, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", KEY)
    caplog.set_level(logging.DEBUG)
    stand = Stand()
    agent = start(stand)
    stand.socket_url = "http://127.0.0.1/not-a-socket"

    with pytest.raises(AdapterError) as caught:
        _ask(agent)

    assert caught.value.__suppress_context__
    assert SIGNATURE not in str(caught.value) + caplog.text


def test_closing_ends_the_thread(start: Start) -> None:
    before = set(threading.enumerate())
    agent: Any = start(Stand([says("hi"), done()]))
    _ask(agent)

    agent.close()
    agent.close()

    assert not [
        t for t in set(threading.enumerate()) - before if t.name.startswith("safety-toolkit")
    ]
    with pytest.raises(AdapterError, match="closed"):
        _ask(agent)
