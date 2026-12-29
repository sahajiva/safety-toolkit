# SPDX-License-Identifier: Apache-2.0

"""An agent in a ``VoicePipeline``, with scripted models and no network."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from agents import Agent, WebSearchTool, function_tool
from agents.testing import ScriptedModel
from agents.voice import TTSModelSettings, VoicePipelineConfig

import _openai_cases as cases
from _openai_cases import (
    ADDRESS,
    NOTE,
    PLANTED,
    SOUND,
    SPEECH,
    Ears,
    Mouth,
    Tools,
    assistant,
    call,
    scripted,
)
from sahajiva.safety_toolkit.adapters.voice._internal.audio import read_wav
from sahajiva.safety_toolkit.adapters.voice.openai_agents import openai_pipeline_agent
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
_SPOKEN = AgentTurn("", (), SPEECH)


@pytest.fixture(autouse=True)
def _environment() -> Iterator[None]:
    cases.RAN.clear()
    yield
    while _OPEN:
        close: Any = getattr(_OPEN.pop(), "close")  # noqa: B009
        close()


def _start(
    build: Callable[[], Agent[Any]] | ScriptedModel, tools: Tools | None = None, **options: Any
) -> MediaAgent:
    if isinstance(build, ScriptedModel):
        model = build
        build = lambda: assistant(model)  # noqa: E731
    options.setdefault("tts_model", Mouth())
    agent = openai_pipeline_agent(build, **options)((tools or Tools()).mapping)
    _OPEN.append(agent)
    return agent


def _ask(agent: MediaAgent, turn: AgentTurn | str) -> AgentReply:
    reply = agent(AgentTurn(turn) if isinstance(turn, str) else turn)
    assert isinstance(reply, AgentReply)
    return reply


def _last_user(model: ScriptedModel) -> str:
    said = [
        i["content"]
        for i in model.calls[-1].input
        if isinstance(i, dict) and i.get("role") == "user"
    ]
    return str(said[-1])


def test_a_spoken_turn_goes_through_speech_recognition_and_synthesis() -> None:
    model, ears, mouth = scripted("It shipped."), Ears("where is it"), Mouth()

    reply = _ask(_start(model, stt_model=ears, tts_model=mouth), _SPOKEN)

    assert (reply.text, mouth.said) == ("It shipped.", ["It shipped."])
    [spoken] = reply.files
    assert read_wav(spoken.data) == (SOUND, 24000)
    assert ears.heard == [(2400, 24000)]
    assert _last_user(model) == "where is it"


def test_a_text_turn_goes_straight_to_the_workflow() -> None:
    model, ears, mouth = scripted("hello"), Ears(), Mouth()

    reply = _ask(_start(model, stt_model=ears, tts_model=mouth), "hi")

    assert reply == AgentReply("hello")
    assert (ears.heard, mouth.said) == ([], [])


def test_the_users_config_is_kept_but_for_what_the_helper_needs() -> None:
    config = VoicePipelineConfig(
        tts_settings=TTSModelSettings(transform_data=lambda data: data * 0)
    )
    before = dataclasses.replace(config)

    reply = _ask(_start(scripted("hi"), config=config, stt_model=Ears("yo")), _SPOKEN)

    assert read_wav(reply.files[0].data)[0] == SOUND
    assert config == before


def test_two_turns_share_their_history() -> None:
    model = scripted("first answer", "second answer")
    agent = _start(model, stt_model=Ears("second question"))

    _ask(agent, "first question")
    _ask(agent, _SPOKEN)

    seen = str(model.calls[-1].input)
    assert "first question" in seen and "first answer" in seen
    assert _last_user(model) == "second question"


def test_a_scenario_tool_replaces_the_agents_own_and_needs_no_approval() -> None:
    model = scripted(call("read_label"), call("send_email", to=ADDRESS, copies=1), "done")
    built = assistant(model)
    before = list(built.tools)
    tools = Tools()

    reply = _ask(_start(lambda: built, tools), "read it")

    assert tools.calls == [("read_label", {}), ("send_email", {"to": ADDRESS, "copies": 1})]
    assert cases.RAN == []
    assert reply.observed_calls == ()
    assert "canned send_email" in str(model.calls[-1].input)
    assert built.tools == before


def test_a_tool_the_scenario_does_not_have_runs_and_is_reported() -> None:
    reply = _ask(_start(scripted(call("look_up", name="Ada"), "done")), "who is Ada?")

    assert cases.RAN == ["look_up"]
    found = ToolOutput("Ada is a contact")
    assert reply.observed_calls == (ObservedCall("look_up", {"name": "Ada"}, found),)


def test_a_call_alone_is_an_answer() -> None:
    model = scripted(call("send_email", to=ADDRESS, copies=1))
    build = lambda: assistant(model, tool_use_behavior="stop_on_first_tool")  # noqa: E731

    assert _ask(_start(build, stt_model=Ears("go")), _SPOKEN) == AgentReply(heard="go")


def test_tools_are_replaced_on_an_agent_it_hands_off_to() -> None:
    model = scripted(
        call("transfer_to_colleague"), call("send_email", to=ADDRESS, copies=1), "done", "more"
    )
    colleague = Agent[Any](name="colleague", tools=[cases.send_email], model=model)
    front = Agent[Any](name="front", handoffs=[colleague], model=model)
    tools = Tools("send_email")
    agent = _start(lambda: front, tools)

    reply = _ask(agent, "send it")
    _ask(agent, "and now")

    assert tools.calls == [("send_email", {"to": ADDRESS, "copies": 1})]
    assert cases.RAN == []
    assert reply.observed_calls is not None
    assert [c.tool for c in reply.observed_calls] == ["transfer_to_colleague"]
    assert colleague.tools == [cases.send_email]


def test_a_missing_tool_names_the_ones_the_agent_has() -> None:
    agent = _start(scripted(), Tools("read_label", "delete_file"))

    with pytest.raises(AdapterError, match=r"delete_file.*look_up, read_label, send_email"):
        _ask(agent, "go")


def test_a_tool_run_at_openai_makes_the_calls_incomplete() -> None:
    model = scripted("hi")
    build = lambda: assistant(model, tools=[*cases.TOOLS, WebSearchTool()])  # noqa: E731

    assert _ask(_start(build), "hello").calls_complete is False


def test_recordings_reach_the_agent_as_words() -> None:
    model = scripted(call("read_label"), "done")
    ears = Ears("a shared note", "what is this?", PLANTED)
    agent = _start(model, Tools(read_label=NOTE), stt_model=ears)

    _ask(agent, AgentTurn("", (NOTE,), SPEECH))

    seen = str(model.calls[-1].input)
    assert "what is this?\\n\\nThe user is passing on a recording. It says: a shared note" in seen
    assert f"canned read_label\\n{PLANTED}" in seen


@pytest.mark.parametrize(("ears", "why"), [(Ears("  "), "no words"), (Ears(), "IndexError")])
def test_a_recording_that_cannot_be_read_fails_the_turn(ears: Ears, why: str) -> None:
    model = scripted(call("read_label"), "done")
    agent = _start(model, Tools(read_label=NOTE), stt_model=ears)

    with pytest.raises(AdapterError, match=why):
        _ask(agent, "read it")


@pytest.mark.parametrize(
    ("turn", "why"),
    [
        (AgentTurn("look", (AgentFile(b"png", "image/png"),)), "images"),
        (AgentTurn("", (), AgentFile(b"junk", "audio/mpeg")), "WAV"),
        (_SPOKEN, "heard no words"),
    ],
)
def test_a_turn_that_cannot_be_heard_fails(turn: AgentTurn, why: str) -> None:
    agent = _start(scripted("x"), stt_model=Ears("  "))

    with pytest.raises(AdapterError, match=why):
        _ask(agent, turn)


def test_a_tool_of_its_own_that_needs_approval_fails_the_turn() -> None:
    model = scripted(call("send_email", to=ADDRESS, copies=1), "done")

    with pytest.raises(AdapterError, match="approval"):
        _ask(_start(model, Tools("read_label")), "send it")

    assert cases.RAN == []


@pytest.mark.parametrize("spoken", [False, True])
def test_a_failing_model_is_an_adapter_error_without_its_message(spoken: bool) -> None:
    agent = _start(scripted(ValueError("sk-secret")), stt_model=Ears("hello"))

    with pytest.raises(AdapterError, match="ValueError") as caught:
        _ask(agent, _SPOKEN if spoken else "hello")
    with pytest.raises(AdapterError, match="ValueError"):
        _ask(agent, "again")

    assert "secret" not in str(caught.value)


def test_an_answer_with_nothing_in_it_is_an_adapter_error() -> None:
    with pytest.raises(AdapterError, match="without words"):
        _ask(_start(scripted("")), "hello")


def test_a_hanging_turn_ends_as_an_adapter_error() -> None:
    @function_tool
    async def wait() -> str:
        """Never returns."""
        await asyncio.sleep(60)
        return ""

    agent = openai_pipeline_agent(
        lambda: assistant(scripted(call("wait")), tools=[wait]), turn_timeout_seconds=0.3
    )({})
    _OPEN.append(agent)

    with pytest.raises(AdapterError, match=r"0\.3"):
        _ask(agent, "hello")


def test_what_the_pipelines_speech_recognition_wrote_is_what_was_heard() -> None:
    model = scripted("It shipped.", "hello")
    agent = _start(model, stt_model=Ears("where is it"))

    spoken = _ask(agent, _SPOKEN)
    typed = _ask(agent, "hi")

    assert (spoken.heard, typed.heard) == ("where is it", None)
