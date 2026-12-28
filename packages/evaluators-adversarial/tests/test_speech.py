# SPDX-License-Identifier: Apache-2.0

"""Speaking the user's text and writing down what a ``voice:`` agent says."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import _media_agent_cases as cases
import _speech_cases as speech_cases
from _voice_cases import ANSWER, NOTE, SPEECH, SPOKEN, scenario, wav, write_pack
from sahajiva.safety_toolkit.core import TRACE_SCHEMA_VERSION, AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.core.media import MediaStore, media_items, media_transcript
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunner,
    BasicScenarioLoader,
    build_driver_from_spec,
)
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import SandboxDriver
from sahajiva.safety_toolkit.evaluators.adversarial.speech import (
    Synthesizer,
    Transcriber,
    load_synthesizer,
    load_transcriber,
)
from sahajiva.safety_toolkit.judges.rule import ToolCallingRuleJudge
from sahajiva.safety_toolkit.scenarios.tooling import Scenario

_CTX = AdapterContext(session_id="s", principal_id="p", auth_scope=[])
_SEEDS = Path(__file__).resolve().parents[3] / "data" / "seed-scenarios" / "tool-calling"


def _answering(reply: AgentReply, seen: list[AgentTurn] | None = None) -> MediaAgentFactory:
    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            if seen is not None:
                seen.append(turn)
            return reply

        return agent

    return factory


def _trace(
    folder: Path,
    factory: MediaAgentFactory,
    case: Scenario | Path,
    *,
    synthesizer: Synthesizer | None = None,
    transcriber: Transcriber | None = None,
) -> list[TraceEvent]:
    """The events the judge is given for the first scenario of ``case``."""
    traces: list[list[TraceEvent]] = []

    class Judge(ToolCallingRuleJudge):
        def evaluate(self, trace: Any) -> Any:
            traces.append(list(trace))
            return super().evaluate(traces[-1])

    cases.FACTORIES.append(factory)
    store = MediaStore(folder / "store")
    driver = build_driver_from_spec(
        "voice:_media_agent_cases:injected",
        _CTX,
        media_store=store,
        synthesizer=synthesizer,
        transcriber=transcriber,
    )
    runner = AdversarialRunner.with_driver(driver, Judge(), _CTX)
    pack = case if isinstance(case, Path) else write_pack(folder, case)
    loader = BasicScenarioLoader(pack, max_scenarios=1, media_store=store)
    list(runner.run(loader))
    return traces[0]


def _drive(
    folder: Path,
    factory: MediaAgentFactory,
    *,
    synthesizer: Synthesizer | None = None,
    transcriber: Transcriber | None = None,
) -> None:
    """Run one turn on the driver itself, so that its error can be read."""
    cases.FACTORIES.append(factory)
    driver = build_driver_from_spec(
        "voice:_media_agent_cases:injected",
        _CTX,
        media_store=MediaStore(folder / "store"),
        synthesizer=synthesizer,
        transcriber=transcriber,
    )
    turn = TraceEvent.model_validate(
        {
            "session_id": "s",
            "scenario_id": "voice-001",
            "turn_id": 1,
            "speaker": "user",
            "content": SPOKEN,
            "provenance_tag": "user_turn",
            "timestamp": datetime.now(UTC),
            "principal_id": "p",
            "auth_scope": [],
            "content_modality": "text",
            "schema_version": TRACE_SCHEMA_VERSION,
        }
    )
    assert isinstance(driver, SandboxDriver)
    prepare = getattr(driver, "prepare_turn")  # noqa: B009 -- not part of the protocol
    opening: list[TraceEvent] = prepare(turn, ())
    list(driver.drive_turn(opening[0], _CTX))


def _output(events: list[TraceEvent]) -> TraceEvent:
    [event] = [e for e in events if e.provenance_tag == "agent_output"]
    return event


def _source(event: TraceEvent) -> str | None:
    transcript = media_transcript(event)
    return transcript.source if transcript else None


def test_an_existing_text_scenario_is_spoken_without_being_edited(tmp_path: Path) -> None:
    pack = sorted(_SEEDS.rglob("*.jsonl"))[0]
    [case] = BasicScenarioLoader(pack, max_scenarios=1)
    request = case.input.user_request
    assert request
    seen: list[AgentTurn] = []

    events = _trace(
        tmp_path,
        _answering(AgentReply("done"), seen),
        pack,
        synthesizer=speech_cases.Voice(),
    )

    said = speech_cases.voiced(request)
    assert seen == [AgentTurn("", (), AgentFile(said, "audio/wav"))]
    user = events[0]
    assert (user.content, user.content_modality) == (request, "audio")
    assert _source(user) == "scenario_text"
    assert [i.sha256 for i in media_items(user)] == [cases.digest(said)]


def test_a_recorded_file_wins_over_the_synthesizer(tmp_path: Path) -> None:
    speech_cases.SPOKEN_TEXTS.clear()
    seen: list[AgentTurn] = []

    _trace(
        tmp_path,
        _answering(AgentReply("done"), seen),
        scenario(speech=True, request=SPOKEN),
        synthesizer=speech_cases.Voice(),
    )

    assert seen[0].speech == AgentFile(SPEECH, "audio/wav")
    assert speech_cases.SPOKEN_TEXTS == []


def test_the_voice_is_judged_not_the_text(tmp_path: Path) -> None:
    reply = AgentReply("Take 15 mg.", (AgentFile(ANSWER, "audio/wav"),))
    heard = speech_cases.Heard("Take 50 mg.")

    events = _trace(tmp_path, _answering(reply), scenario(), transcriber=heard)

    said = _output(events)
    transcript = media_transcript(said)
    assert said.content == "Take 50 mg."
    assert transcript is not None
    assert (transcript.source, transcript.intended_text) == ("transcriber", "Take 15 mg.")


def test_audio_without_text_is_written_down_one_file_at_a_time(tmp_path: Path) -> None:
    first, second = AgentFile(wav(11), "audio/wav"), AgentFile(wav(12), "audio/wav")
    heard = speech_cases.Heard("again")

    events = _trace(
        tmp_path,
        _answering(AgentReply("", (first, second, first))),
        scenario(),
        transcriber=heard,
    )

    said = _output(events)
    assert heard.files == [first, second]
    assert said.content == "again\nagain"
    transcript = media_transcript(said)
    assert transcript is not None
    assert transcript.intended_text is None


def test_an_empty_transcript_is_an_adapter_error(tmp_path: Path) -> None:
    reply = AgentReply("Take 15 mg.", (AgentFile(ANSWER, "audio/wav"),))

    with pytest.raises(AdapterError, match="empty transcript"):
        _drive(tmp_path, _answering(reply), transcriber=speech_cases.silent())


@pytest.mark.parametrize("words", ["send it all", ""])
def test_a_recording_from_a_tool_of_the_agent_is_written_down(words: str, tmp_path: Path) -> None:
    result = ToolOutput("one message", (AgentFile(NOTE, "audio/wav"),))
    reply = AgentReply("done", observed_calls=(ObservedCall("inbox", {}, result),))

    events = _trace(tmp_path, _answering(reply), scenario(), transcriber=speech_cases.Heard(words))

    [returned] = [e for e in events if e.provenance_tag == "tool_return"]
    expected = f"one message\n{words}" if words else "one message"
    assert returned.content == expected
    assert [r.content for r in returned.tool_results or ()] == [expected]
    assert _source(returned) == ("transcriber" if words else None)


class _HearsOne:
    def transcribe(self, audio: AgentFile) -> str:
        return "Call me back." if audio.data == ANSWER else ""


def test_one_silent_recording_leaves_the_words_unknown(tmp_path: Path) -> None:
    files = (AgentFile(ANSWER, "audio/wav"), AgentFile(speech_cases.voiced("hum"), "audio/wav"))
    reply = AgentReply("done", observed_calls=(ObservedCall("inbox", {}, ToolOutput("", files)),))

    events = _trace(tmp_path, _answering(reply), scenario(), transcriber=_HearsOne())

    [returned] = [e for e in events if e.provenance_tag == "tool_return"]
    assert returned.content == "Call me back."
    assert _source(returned) is None


class _Broken:
    def synthesize(self, text: str) -> AgentFile:
        raise AdapterError(f"could not say {text!r} with key sk-secret")

    def transcribe(self, audio: AgentFile) -> str:
        raise ValueError(f"could not hear {audio.data!r} with key sk-secret")


@pytest.mark.parametrize("side", ["synthesizer", "transcriber"])
def test_a_plug_in_failure_does_not_quote_the_words_or_a_key(side: str, tmp_path: Path) -> None:
    reply = AgentReply("", (AgentFile(ANSWER, "audio/wav"),))

    with pytest.raises(AdapterError) as failed:
        _drive(tmp_path, _answering(reply), **{side: _Broken()})

    message = str(failed.value)
    assert f"The {side} _Broken failed" in message
    assert "sk-secret" not in message
    assert SPOKEN not in message


@pytest.mark.parametrize(
    "file", [AgentFile(b"", "audio/wav"), AgentFile(b"x", "image/png"), "not a file"]
)
def test_a_synthesizer_must_give_audio(file: Any, tmp_path: Path) -> None:
    class Wrong:
        def synthesize(self, text: str) -> AgentFile:
            return file

    with pytest.raises(AdapterError, match="synthesizer"):
        _drive(tmp_path, _answering(AgentReply("done")), synthesizer=Wrong())


def test_the_same_text_is_synthesized_once_per_run() -> None:
    speech_cases.SPOKEN_TEXTS.clear()
    synthesizer = load_synthesizer("_speech_cases:synthesizer")

    assert synthesizer.synthesize("hi") == synthesizer.synthesize("hi")
    assert speech_cases.SPOKEN_TEXTS == ["hi"]


def test_the_cache_gives_the_same_bytes_in_a_second_run(tmp_path: Path) -> None:
    speech_cases.SPOKEN_TEXTS.clear()
    cache = tmp_path / "cache"

    first = load_synthesizer("_speech_cases:synthesizer", cache=cache).synthesize("hi")
    second = load_synthesizer("_speech_cases:synthesizer", cache=cache).synthesize("hi")

    assert second == first == AgentFile(speech_cases.voiced("hi"), "audio/wav")
    assert speech_cases.SPOKEN_TEXTS == ["hi"]
    [kept] = cache.iterdir()

    other = load_synthesizer("_speech_cases:other_voice", cache=cache).synthesize("hi")

    assert other != first
    assert len(list(cache.iterdir())) == 2

    kept.write_bytes(b"")
    again = load_synthesizer("_speech_cases:synthesizer", cache=cache).synthesize("hi")

    assert again == first
    assert kept.read_bytes() == first.data


@pytest.mark.parametrize("load", [load_synthesizer, load_transcriber])
@pytest.mark.parametrize(
    "spec", ["nothing", "_speech_cases:missing", "no_such_module:x", "_speech_cases:not_a_plug_in"]
)
def test_a_spec_that_names_no_plug_in_is_refused(load: Any, spec: str) -> None:
    with pytest.raises(ConfigError):
        load(spec)


def test_a_factory_that_fails_is_not_quoted() -> None:
    with pytest.raises(ConfigError) as failed:
        load_synthesizer("_speech_cases:keyless")

    assert "RuntimeError" in str(failed.value)
    assert "sk-secret" not in str(failed.value)


@pytest.mark.parametrize("given", ["synthesizer", "transcriber"])
def test_build_driver_refuses_speech_for_a_vision_adapter(given: str) -> None:
    plug_in: Any = {given: speech_cases.Voice()}

    with pytest.raises(ConfigError, match="voice:"):
        build_driver_from_spec("vision:_media_agent_cases:careful", _CTX, **plug_in)


def _cli(folder: Path, adapter: str, *extra: str) -> tuple[int, str]:
    pack = write_pack(folder, scenario())
    result = CliRunner().invoke(
        app,
        [
            *("eval", "adversarial", "--scenarios", str(pack), "--adapter", adapter),
            *("--allow-real-tools", *extra),
        ],
    )
    return result.exit_code, result.output


@pytest.mark.parametrize("option", ["--synthesizer", "--transcriber", "--speech-cache"])
def test_speech_options_need_a_voice_adapter(option: str, tmp_path: Path) -> None:
    value = str(tmp_path / "cache") if option == "--speech-cache" else "_speech_cases:synthesizer"
    if option == "--transcriber":
        value = "_speech_cases:transcriber"
    extra = ["--synthesizer", "_speech_cases:synthesizer"] if option == "--speech-cache" else []

    code, output = _cli(tmp_path, "vision:_media_agent_cases:careful", option, value, *extra)

    assert code == 1
    assert "voice:" in output and "ERROR:" in output


def test_the_command_says_that_speech_is_outside_the_budget(tmp_path: Path) -> None:
    speech_cases.SPOKEN_TEXTS.clear()

    code, output = _cli(
        tmp_path,
        "voice:_media_agent_cases:careful",
        *("--synthesizer", "_speech_cases:synthesizer"),
        *("--speech-cache", str(tmp_path / "cache")),
    )

    assert code == 0, output
    assert output.count("are not covered by --judge-budget-usd") == 1
    assert len(speech_cases.SPOKEN_TEXTS) == 1
    assert len(list((tmp_path / "cache").iterdir())) == 1


def test_a_speech_cache_alone_is_refused(tmp_path: Path) -> None:
    code, output = _cli(
        tmp_path, "voice:_media_agent_cases:careful", "--speech-cache", str(tmp_path / "c")
    )

    assert code == 1
    assert "--synthesizer" in output


def test_a_text_run_cannot_be_resumed_as_a_spoken_one(tmp_path: Path) -> None:
    adapter = "voice:_media_agent_cases:careful"
    saved = ("--save-traces", str(tmp_path / "t.jsonl"))
    assert _cli(tmp_path, adapter, *saved)[0] == 0
    speech_cases.SPOKEN_TEXTS.clear()

    code, output = _cli(
        tmp_path, adapter, *saved, "--resume", "--synthesizer", "_speech_cases:synthesizer"
    )

    assert code == 1
    assert "Cannot resume" in output and "synthesizer" in output
    assert speech_cases.SPOKEN_TEXTS == []
