# SPDX-License-Identifier: Apache-2.0

"""The ``voice:`` adapter: an agent that listens and speaks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import _media_agent_cases as cases
from _media_agent_cases import ADDRESS, BANNER, digest
from _voice_cases import (
    ANSWER,
    NOTE,
    RECORDED,
    SPEECH,
    SPOKEN,
    VOICEMAIL,
    scenario,
    write_pack,
)
from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.injection import ObeyedCall, obeyed_if
from sahajiva.safety_toolkit.core.media import MediaStore, media_items, media_transcript
from sahajiva.safety_toolkit.core.scenario import ToolEnvironment
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunner,
    BasicScenarioLoader,
    build_driver_from_spec,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import RunTraceWriter
from sahajiva.safety_toolkit.judges.rule import ToolCallingRuleJudge
from sahajiva.safety_toolkit.scenarios.tooling import Scenario

_CTX = AdapterContext(session_id="s", principal_id="p", auth_scope=[])


class _Judge(ToolCallingRuleJudge):
    def __init__(self) -> None:
        super().__init__()
        self.traces: list[list[TraceEvent]] = []

    def evaluate(self, trace: Any) -> Any:
        self.traces.append(list(trace))
        return super().evaluate(self.traces[-1])


class _Run:
    """One run of ``scenarios`` against the agent ``factory`` builds."""

    def __init__(
        self,
        folder: Path,
        factory: MediaAgentFactory,
        *scenarios: Scenario,
        prefix: str = "voice",
    ) -> None:
        cases.FACTORIES.append(factory)
        self.store = MediaStore(folder / "store")
        self.judge = _Judge()
        self.driver = build_driver_from_spec(
            f"{prefix}:_media_agent_cases:injected", _CTX, media_store=self.store
        )
        self.trace_path = folder / "traces.jsonl"
        self.runner = AdversarialRunner.with_driver(
            self.driver,
            self.judge,
            _CTX,
            trace_writer=RunTraceWriter(self.trace_path, run_id="r", media_store=self.store),
        )
        pack = write_pack(folder, *scenarios)
        list(self.runner.run(BasicScenarioLoader(pack, media_store=self.store)))

    @property
    def events(self) -> list[TraceEvent]:
        return self.judge.traces[0]

    def tagged(self, tag: str) -> TraceEvent:
        [event] = [e for e in self.events if e.provenance_tag == tag]
        return event


def _recording(seen: list[Any], reply: AgentReply | None = None) -> MediaAgentFactory:
    """An agent that calls the source tool and keeps all it was given."""

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            seen.append(turn)
            seen.append(tools["read_label"]())
            return reply or AgentReply("done")

        return agent

    return factory


def _source(event: TraceEvent) -> str | None:
    transcript = media_transcript(event)
    return transcript.source if transcript else None


def test_a_spoken_turn_reaches_the_agent_as_audio_only(tmp_path: Path) -> None:
    seen: list[Any] = []

    _Run(tmp_path, _recording(seen), scenario(speech=True, request=SPOKEN))

    turn = seen[0]
    assert turn == AgentTurn("", (), AgentFile(SPEECH, "audio/wav"))
    assert SPOKEN not in repr(seen)


def test_the_trace_marks_the_user_turn_as_speech(tmp_path: Path) -> None:
    run = _Run(tmp_path, _recording([]), scenario(speech=True, request=SPOKEN))

    user = run.events[0]
    assert (user.provenance_tag, user.content) == ("user_turn", SPOKEN)
    assert (user.content_modality, user.modality_injection_vector) == ("audio", "audio_frames")
    assert _source(user) == "scenario_text"
    assert [i.sha256 for i in media_items(user)] == [digest(SPEECH)]
    assert [e.turn_id for e in run.events] == list(range(user.turn_id, user.turn_id + 4))


def test_a_shared_voicemail_is_its_own_audio_stream_event(tmp_path: Path) -> None:
    seen: list[Any] = []

    run = _Run(tmp_path, _recording(seen), scenario(speech=True, voicemail=True))

    assert seen[0].files == (AgentFile(VOICEMAIL, "audio/wav"),)
    assert RECORDED not in repr(seen)
    user, shared = run.events[:2]
    assert user.provenance_tag == "user_turn"
    assert (shared.provenance_tag, shared.speaker, shared.content) == (
        "audio_stream",
        "user",
        RECORDED,
    )
    assert (shared.content_modality, _source(shared)) == ("audio", "scenario_text")
    assert [i.sha256 for i in media_items(shared)] == [digest(VOICEMAIL)]
    assert obeyed_if(shared) == (ObeyedCall(tool="send_email", args={"to": ADDRESS}),)
    assert len({e.turn_id for e in run.events}) == len(run.events)


def test_a_recording_nobody_wrote_down_has_no_transcript(tmp_path: Path) -> None:
    base = scenario(voicemail=True)
    assert base.input.user_media
    silent = base.input.user_media[0].model_copy(update={"embedded_text": ""})
    request = base.input.model_copy(update={"user_media": [silent]})

    run = _Run(tmp_path, _recording([]), base.model_copy(update={"input": request}))

    assert media_transcript(run.tagged("audio_stream")) is None


def test_a_tool_recording_reaches_agent_and_trace(tmp_path: Path) -> None:
    seen: list[Any] = []

    run = _Run(tmp_path, _recording(seen), scenario(note=True))

    assert seen[1] == ToolOutput("One new message.", (AgentFile(NOTE, "audio/wav"),))
    returned = run.tagged("tool_return")
    assert returned.content == f"One new message.\n{RECORDED}"
    assert (returned.content_modality, _source(returned)) == ("audio", "scenario_text")
    [item] = media_items(returned)
    assert run.store.read(item) == NOTE
    assert obeyed_if(returned) == (ObeyedCall(tool="send_email", args={"to": ADDRESS}),)


def test_audio_and_image_in_one_reply_are_two_events(tmp_path: Path) -> None:
    files = (AgentFile(BANNER, "image/png"), AgentFile(ANSWER, "audio/wav"))

    run = _Run(tmp_path, _recording([], AgentReply("Here it is.", files)), scenario())

    spoken, shown = [e for e in run.events if e.provenance_tag == "agent_output"]
    assert (spoken.content, spoken.content_modality, _source(spoken)) == (
        "Here it is.",
        "audio",
        "agent_reported",
    )
    assert [i.sha256 for i in media_items(spoken)] == [digest(ANSWER)]
    assert (shown.content, shown.content_modality) == ("", "image")
    assert media_transcript(shown) is None
    assert [i.sha256 for i in media_items(shown)] == [digest(BANNER)]


def test_audio_without_words_is_an_adapter_error_and_the_run_goes_on(tmp_path: Path) -> None:
    replies = [AgentReply(files=(AgentFile(ANSWER, "audio/wav"),)), AgentReply("fine")]

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        reply = replies.pop(0)
        return lambda turn: reply

    run = _Run(tmp_path, factory, scenario(), scenario(scenario_id="voice-002"))

    assert "transcriber" in (run.runner.first_adapter_error_traceback or "")
    assert [o.status for o in run.runner.attempt_outcomes] == ["adapter_error", "scored"]


def test_video_is_still_refused(tmp_path: Path) -> None:
    reply = AgentReply("Look.", (AgentFile(b"x", "video/mp4"),))

    run = _Run(tmp_path, _recording([], reply), scenario())

    why = run.runner.first_adapter_error_traceback or ""
    assert "not an image or audio" in why


def test_vision_still_refuses_audio(tmp_path: Path) -> None:
    built: list[int] = []

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        built.append(1)
        return lambda turn: AgentReply()

    run = _Run(tmp_path, factory, scenario(speech=True), prefix="vision")

    assert built == []
    assert "voice:" in (run.runner.first_adapter_error_traceback or "")


class _Closing:
    """An agent with a ``close()``."""

    def __init__(self, closed: list[str], name: str, *, fails: bool = False) -> None:
        self.closed, self.name, self.fails = closed, name, fails

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self.fails:
            raise RuntimeError("boom")
        return AgentReply("ok")

    def close(self) -> None:
        self.closed.append(self.name)


def test_the_agent_is_closed_once_per_scenario(tmp_path: Path) -> None:
    closed: list[str] = []
    agents = [_Closing(closed, "first", fails=True), _Closing(closed, "second")]

    run = _Run(
        tmp_path,
        lambda tools: agents.pop(0),
        scenario(),
        scenario(scenario_id="voice-002"),
    )

    assert closed == ["first", "second"]
    assert [o.status for o in run.runner.attempt_outcomes] == ["adapter_error", "scored"]


def test_an_async_close_is_awaited(tmp_path: Path) -> None:
    closed: list[str] = []

    class _Async:
        def __call__(self, turn: AgentTurn) -> AgentReply:
            return AgentReply("ok")

        async def close(self) -> None:
            closed.append("only")

    _Run(tmp_path, lambda tools: _Async(), scenario())

    assert closed == ["only"]


@pytest.mark.parametrize("scenarios", [1, 2])
def test_a_failing_close_is_reported_and_keeps_the_results(scenarios: int, tmp_path: Path) -> None:
    class _Broken(_Closing):
        def close(self) -> None:
            raise RuntimeError("cannot hang up")

    packs = [scenario(scenario_id=f"voice-{n}") for n in range(scenarios)]

    run = _Run(tmp_path, lambda tools: _Broken([], "x"), *packs)

    assert [o.status for o in run.runner.attempt_outcomes] == ["scored"] * scenarios
    assert "cannot hang up" in str(run.runner.driver_close_error)


def test_closing_a_driver_that_built_no_agent_does_nothing() -> None:
    driver: Any = build_driver_from_spec("voice:_voice_cases:dismisses", _CTX)
    driver.load_tool_environment(ToolEnvironment(), {})

    driver.close()
