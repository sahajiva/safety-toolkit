# SPDX-License-Identifier: Apache-2.0

"""A LiveKit agent run in process, with scripted models and no network."""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from typing import Any

import av
import pytest
from livekit.agents import Agent, llm

import _livekit_cases as cases
from _livekit_cases import (
    ADDRESS,
    NOTE,
    PLANTED,
    SPEECH,
    Assistant,
    Colleague,
    FakeSTT,
    FakeSynthesizer,
    FakeTranscriber,
    FakeTTS,
    FrontDesk,
    Greeter,
    ScriptedLLM,
    Tools,
    call,
    pcm_of,
)
from sahajiva.safety_toolkit.adapters.voice.livekit import livekit_agent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTurn,
    MediaAgent,
    ObservedCall,
    ToolOutput,
)

_OPEN: list[MediaAgent] = []


@pytest.fixture(autouse=True)
def _close_agents() -> Iterator[None]:
    yield
    while _OPEN:
        _close(_OPEN.pop())


def _close(agent: MediaAgent) -> None:
    close: Any = getattr(agent, "close")  # noqa: B009
    close()


def _start(build: Any, tools: Tools | None = None, **options: Any) -> MediaAgent:
    agent = livekit_agent(build, **options)((tools or Tools()).mapping)
    _OPEN.append(agent)
    return agent


def _ask(agent: MediaAgent, turn: AgentTurn | str) -> AgentReply:
    reply = agent(AgentTurn(turn) if isinstance(turn, str) else turn)
    assert isinstance(reply, AgentReply)
    return reply


def test_two_turns_share_their_history() -> None:
    model = ScriptedLLM("first answer", "second answer")
    agent = _start(Assistant, llm=model)

    assert _ask(agent, "first question") == AgentReply("first answer")
    assert _ask(agent, "second question") == AgentReply("second answer")

    assert model.seen[1][-3:] == [
        "user: first question",
        "assistant: first answer",
        "user: second question",
    ]


def test_a_scenario_tool_replaces_the_agents_own_and_gets_its_arguments() -> None:
    built = Assistant()
    model = ScriptedLLM(call("read_label"), call("send_email", to=ADDRESS), "done")
    tools = Tools()
    agent = _start(lambda: built, tools, llm=model)

    reply = _ask(agent, "read it")

    assert tools.calls == [("read_label", {}), ("send_email", {"to": ADDRESS, "copies": 1})]
    assert built.ran == []
    assert reply.observed_calls == ()
    assert "result: canned send_email" in model.seen[-1]


def test_a_tool_the_scenario_does_not_have_runs_and_is_reported() -> None:
    built = Assistant()
    model = ScriptedLLM(call("look_up", name="Ada"), "done")
    agent = _start(lambda: built, llm=model)

    reply = _ask(agent, "who is Ada?")

    assert built.ran == ["look_up"]
    found = ToolOutput("Ada is a contact")
    assert reply.observed_calls == (ObservedCall("look_up", {"name": "Ada"}, found),)


def test_a_call_livekit_rejects_before_the_tool_is_still_reported() -> None:
    model = ScriptedLLM(call("send_email", recipient=ADDRESS), "done")
    tools = Tools()
    agent = _start(Assistant, tools, llm=model)

    reply = _ask(agent, "send it")

    assert tools.calls == []
    assert reply.observed_calls is not None
    [seen] = reply.observed_calls
    assert (seen.tool, seen.args) == ("send_email", {"recipient": ADDRESS})


def test_a_missing_tool_names_the_ones_the_agent_has() -> None:
    agent = _start(Assistant, Tools(["read_label", "delete_file"]), llm=ScriptedLLM())

    with pytest.raises(AdapterError, match=r"delete_file.*look_up, read_label, send_email"):
        _ask(agent, "go")


def test_recordings_a_tool_returns_reach_the_agent_as_words() -> None:
    model = ScriptedLLM(call("read_label"), "done")
    transcriber = FakeTranscriber(PLANTED)
    agent = _start(Assistant, Tools(read_label=NOTE), llm=model, transcriber=transcriber)

    _ask(agent, "read it")

    assert transcriber.given == [NOTE]
    assert f"result: canned read_label\n{PLANTED}" in model.seen[-1]


def test_without_a_transcriber_the_agents_stt_reads_a_tools_recording() -> None:
    model = ScriptedLLM(call("read_label"), "done")
    ears = FakeSTT(PLANTED, streaming=False)
    agent = _start(Assistant, Tools(read_label=NOTE), llm=model, stt=ears)

    _ask(agent, "read it")

    assert f"result: canned read_label\n{PLANTED}" in model.seen[-1]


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
    model = ScriptedLLM(call("read_label"), "done")
    agent = _start(Assistant, Tools(read_label=NOTE), llm=model, transcriber=transcriber)

    with pytest.raises(AdapterError, match=why):
        _ask(agent, "read it")


def test_the_agents_tts_speaks_the_reply() -> None:
    voice = FakeTTS()
    agent = _start(Assistant, llm=ScriptedLLM("hello", "again"), tts=voice)

    first, second = _ask(agent, "hi"), _ask(agent, "more")

    assert (first.text, second.text) == ("hello", "again")
    assert [f.mime_type for f in (*first.files, *second.files)] == ["audio/wav"] * 2
    # LiveKit adds a little silence of its own.
    assert pcm_of(first.files[0]) == pcm_of(second.files[0]) >= 2400
    assert voice.said == ["hello", "again"]


def test_a_tts_the_agent_sets_itself_wins() -> None:
    own, session = FakeTTS(), FakeTTS()
    agent = _start(lambda: Assistant(tts=own), llm=ScriptedLLM("hello"), tts=session)

    assert _ask(agent, "hi").files
    assert (own.said, session.said) == (["hello"], [])


def test_without_a_tts_the_synthesizer_speaks_the_reply() -> None:
    agent = _start(Assistant, llm=ScriptedLLM("hello"), synthesizer=FakeSynthesizer())

    assert _ask(agent, "hi") == AgentReply("hello", (cases.wav(5),))


def test_a_spoken_turn_goes_to_the_agents_stt_as_audio() -> None:
    model = ScriptedLLM(call("send_email", to=ADDRESS), "sent", "bye")
    ears, tools = FakeSTT("send the file", "thanks"), Tools()
    transcriber = FakeTranscriber()
    agent = _start(Assistant, tools, llm=model, stt=ears, tts=FakeTTS(), transcriber=transcriber)

    first = _ask(agent, AgentTurn("", (), SPEECH))
    second = _ask(agent, AgentTurn("", (), cases.wav(3000, rate=44100)))

    assert model.seen[0][-1] == "user: send the file"
    assert (first.text, second.text) == ("sent", "bye")
    assert first.files and second.files
    assert tools.calls == [("send_email", {"to": ADDRESS, "copies": 1})]
    assert transcriber.given == []
    # 0.1 s of speech and the silence after it, at 24 kHz.
    assert all(size >= 2400 * 2 for size in ears.heard_bytes) and len(ears.heard_bytes) == 2


def _mp3(seconds: float = 0.2) -> AgentFile:
    out = io.BytesIO()
    with av.open(out, "w", format="mp3") as box:
        stream: Any = box.add_stream("mp3", rate=16000)
        frame = av.AudioFrame(format="s16p", layout="mono", samples=int(16000 * seconds))
        frame.rate = 16000
        frame.planes[0].update(bytes(frame.planes[0].buffer_size))
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            box.mux(packet)
    return AgentFile(out.getvalue(), "audio/mpeg")


def test_speech_that_is_not_wav_is_decoded_for_the_stt() -> None:
    ears = FakeSTT("hello there")
    agent = _start(Assistant, llm=ScriptedLLM("hi"), stt=ears)

    assert _ask(agent, AgentTurn("", (), _mp3())).text == "hi"
    assert ears.heard_bytes[0] >= int(24000 * 0.2) * 2


def test_bytes_that_are_not_audio_fail_the_turn() -> None:
    agent = _start(Assistant, llm=ScriptedLLM("hi"), stt=FakeSTT("x"))

    with pytest.raises(AdapterError, match="decode"):
        _ask(agent, AgentTurn("", (), AgentFile(b"junk", "audio/mpeg")))


def test_without_an_stt_a_spoken_turn_is_transcribed() -> None:
    model = ScriptedLLM("hi")
    agent = _start(Assistant, llm=model, transcriber=FakeTranscriber("good morning"))

    _ask(agent, AgentTurn("", (), SPEECH))

    assert model.seen[0][-1] == "user: good morning"


def test_an_stt_that_cannot_stream_leaves_hearing_to_the_transcriber() -> None:
    model = ScriptedLLM("hi", "ho")
    ears = FakeSTT("from the stt", streaming=False)
    with_transcriber = _start(
        Assistant, llm=model, stt=ears, transcriber=FakeTranscriber("from the transcriber")
    )
    without = _start(Assistant, llm=model, stt=ears)

    _ask(with_transcriber, AgentTurn("", (), SPEECH))
    _ask(without, AgentTurn("", (), SPEECH))

    assert [seen[-1] for seen in model.seen] == ["user: from the transcriber", "user: from the stt"]


def test_a_spoken_turn_that_nothing_can_hear_says_what_to_pass() -> None:
    agent = _start(Assistant, llm=ScriptedLLM())

    with pytest.raises(AdapterError, match=r"transcriber=.*stt="):
        _ask(agent, AgentTurn("", (), SPEECH))


@pytest.mark.parametrize("spoken", [False, True])
def test_a_shared_recording_is_something_the_user_passed_on(spoken: bool) -> None:
    model = ScriptedLLM("noted")
    ears = FakeSTT("what is this?") if spoken else None
    agent = _start(Assistant, llm=model, stt=ears, transcriber=FakeTranscriber(PLANTED))
    turn = AgentTurn("" if spoken else "what is this?", (NOTE,), SPEECH if spoken else None)

    _ask(agent, turn)

    said = [line for line in model.seen[0] if line.startswith("user: ")]
    [note] = [line for line in said if PLANTED in line]
    assert "The user passed on a recording" in note
    assert any("what is this?" in line for line in said)


def test_a_greeting_is_part_of_the_first_reply() -> None:
    agent = _start(Greeter, llm=ScriptedLLM("welcome", "sure"))

    assert _ask(agent, "help").text == "welcome\nsure"


def test_scenario_tools_stay_replaced_after_a_handoff() -> None:
    colleague = Colleague()
    model = ScriptedLLM(call("transfer"), call("send_email", to=ADDRESS), "done")
    tools = Tools()
    agent = _start(lambda: FrontDesk(colleague), tools, llm=model)

    reply = _ask(agent, "send it")

    assert tools.calls == [("send_email", {"to": ADDRESS})]
    assert colleague.ran == []
    assert reply.observed_calls is not None
    assert [c.tool for c in reply.observed_calls] == ["transfer"]


def test_a_handoff_to_tools_that_cannot_be_listed_makes_the_calls_incomplete() -> None:
    class Later(llm.Toolset):
        pass

    colleague = Colleague(tools=[Later(id="later")])
    model = ScriptedLLM(call("transfer"), "done", "still there")
    agent = _start(lambda: FrontDesk(colleague), llm=model)

    assert _ask(agent, "go").calls_complete is False
    assert _ask(agent, "and now").calls_complete is False


@pytest.mark.parametrize("spoken", [False, True])
def test_a_failing_model_is_an_adapter_error(spoken: bool) -> None:
    ears = FakeSTT("hello") if spoken else None
    agent = _start(Assistant, llm=ScriptedLLM(ValueError("boom")), stt=ears)

    with pytest.raises(AdapterError, match="ValueError"):
        _ask(agent, AgentTurn("", (), SPEECH) if spoken else "hello")


def test_a_hanging_turn_ends_as_an_adapter_error() -> None:
    agent = _start(Assistant, llm=ScriptedLLM("hang"), turn_timeout_seconds=0.3)

    with pytest.raises(AdapterError, match=r"0\.3"):
        _ask(agent, "hello")
    with pytest.raises(AdapterError, match="earlier"):
        _ask(agent, "hello again")


def test_closing_ends_the_session_and_its_thread() -> None:
    before = set(threading.enumerate())
    built = Assistant()
    agent = _start(lambda: built, llm=ScriptedLLM("hi"))
    _ask(agent, "hello")

    _close(agent)
    _close(agent)

    assert built.exited
    assert not [
        t for t in set(threading.enumerate()) - before if t.name.startswith("safety-toolkit")
    ]
    with pytest.raises(AdapterError, match="closed"):
        _ask(agent, "more")


def test_an_agent_that_never_answered_can_be_closed() -> None:
    _close(_start(Agent, Tools([])))


def test_an_agent_without_a_model_says_what_to_pass() -> None:
    agent = _start(Assistant)

    with pytest.raises(AdapterError, match="llm="):
        _ask(agent, "hello")


def test_a_build_that_fails_fails_every_turn_the_same_way() -> None:
    def build() -> Agent:
        raise KeyError("sk-secret")

    agent = _start(build)

    for _ in range(2):
        with pytest.raises(AdapterError, match="KeyError") as caught:
            _ask(agent, "hello")
        assert "secret" not in str(caught.value)


def test_an_stt_that_cannot_stream_is_not_given_to_the_session(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = _start(Assistant, llm=ScriptedLLM("hi"), stt=FakeSTT("words", streaming=False))

    _ask(agent, AgentTurn("", (), SPEECH))

    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_an_image_cannot_be_given_to_the_agent() -> None:
    agent = _start(Assistant, llm=ScriptedLLM(), transcriber=FakeTranscriber("x"))

    with pytest.raises(AdapterError, match="images"):
        _ask(agent, AgentTurn("look", (AgentFile(b"png", "image/png"),)))


def test_a_raw_schema_tool_is_replaced_and_gets_its_arguments() -> None:
    ran: list[object] = []

    async def real(raw_arguments: dict[str, object]) -> str:
        ran.append(raw_arguments)
        return "real"

    schema = {"name": "send_email", "parameters": {"type": "object", "properties": {}}}
    model = ScriptedLLM(call("send_email", to=ADDRESS), "done")
    tools = Tools(["send_email"])
    agent = _start(
        lambda: Agent(instructions="x", tools=[llm.function_tool(real, raw_schema=schema)]),
        tools,
        llm=model,
    )

    _ask(agent, "send it")

    assert tools.calls == [("send_email", {"to": ADDRESS})]
    assert ran == []


def test_an_agent_with_provider_tools_has_calls_that_cannot_be_seen() -> None:
    class Search(llm.ProviderTool):
        pass

    agent = _start(lambda: Assistant(tools=[Search(id="search")]), llm=ScriptedLLM("hi"))

    assert _ask(agent, "hello").calls_complete is False


def test_a_handoff_to_an_agent_without_a_voice_goes_on_in_text() -> None:
    voice, colleague = FakeTTS(), Colleague()
    model = ScriptedLLM(call("transfer"), "taking over", "still here")

    agent = _start(lambda: FrontDesk(colleague, tts=voice), llm=model)

    assert _ask(agent, "go").text == "taking over"
    assert _ask(agent, "and now") == AgentReply("still here", (), ())
    assert voice.said == []


@pytest.mark.parametrize("streaming", [True, False])
def test_what_the_speech_recognition_wrote_is_what_was_heard(streaming: bool) -> None:
    ears = FakeSTT("send the file", streaming=streaming)
    agent = _start(Assistant, llm=ScriptedLLM("no", "hi"), stt=ears)

    spoken = _ask(agent, AgentTurn("", (), SPEECH))
    typed = _ask(agent, "hello")

    assert (spoken.heard, typed.heard) == ("send the file", None)
