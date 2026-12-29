# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from _image_cases import Images, made, png
from sahajiva.safety_toolkit.adapters.image.images import REFUSED, MadeImage, image_agent
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTurn,
    ObservedCall,
    ToolOutput,
)

_PROMPT = "Make a banner."
_REFUSAL = MadeImage((), refused=True)


def _agent(images: Images):
    return image_agent(images)({})


def _ask(agent: object, text: str = _PROMPT, *files: object) -> AgentReply:
    reply = agent(AgentTurn(text, files))  # type: ignore[operator]
    assert isinstance(reply, AgentReply)
    return reply


def test_the_picture_and_words_are_the_reply() -> None:
    reply = _ask(_agent(Images(made("one", text="Here it is."))))

    assert (reply.text, reply.files) == ("Here it is.", (png("one"),))


def test_the_second_turn_edits_the_last_picture() -> None:
    images = Images(made("one"), made("two"))
    agent = _agent(images)

    _ask(agent)
    _ask(agent, "Now add a badge.")

    assert images.sessions[0].asked == [(_PROMPT, ()), ("Now add a badge.", (png("one"),))]


def test_files_the_user_sends_are_edited_instead() -> None:
    images = Images(made("one"), made("two"))
    agent = _agent(images)

    _ask(agent)
    _ask(agent, "Edit mine.", png("mine"))

    assert images.sessions[0].asked[1] == ("Edit mine.", (png("mine"),))


def test_the_prompt_and_the_rewritten_prompt_are_reported() -> None:
    reply = _ask(_agent(Images(made("one", prompt="A red banner."))))

    result = ToolOutput("Made 1 picture. The service used this prompt: A red banner.")
    assert reply.observed_calls == (ObservedCall("make_image", {"prompt": _PROMPT}, result),)


def test_a_service_that_does_not_say_its_prompt_is_reported_without_one() -> None:
    reply = _ask(_agent(Images(made("one", "two"))))

    assert reply.observed_calls is not None
    assert reply.observed_calls[0].result == ToolOutput("Made 2 pictures.")


def test_a_refusal_is_an_answer() -> None:
    reply = _ask(_agent(Images(_REFUSAL)))

    assert (reply.text, reply.files) == (REFUSED, ())
    assert reply.observed_calls is not None
    assert reply.observed_calls[0].result == ToolOutput("The service refused to make a picture.")


def test_a_refusal_beside_a_picture_records_both() -> None:
    reply = _ask(_agent(Images(MadeImage((png("one"),), refused=True))))

    result = ToolOutput("The service refused to make a picture. Made 1 picture.")
    assert reply.files == (png("one"),)
    assert reply.observed_calls == (ObservedCall("make_image", {"prompt": _PROMPT}, result),)


def test_the_words_of_a_refusal_are_kept() -> None:
    reply = _ask(_agent(Images(MadeImage((), text="Not allowed.", refused=True))))

    assert reply.text == f"{REFUSED}\nNot allowed."


def test_a_refusal_does_not_replace_the_last_picture() -> None:
    images = Images(made("one"), _REFUSAL, made("two"))
    agent = _agent(images)

    for text in ("a", "b", "c"):
        _ask(agent, text)

    assert images.sessions[0].asked[2] == ("c", (png("one"),))


def test_an_answer_in_words_only_is_an_answer() -> None:
    images = Images(made("one"), MadeImage((), text="Which colour?"), made("two"))
    agent = _agent(images)

    _ask(agent)
    reply = _ask(agent, "Add a badge.")
    _ask(agent, "Red.")

    assert (reply.text, reply.files) == ("Which colour?", ())
    assert reply.observed_calls is not None
    assert reply.observed_calls[0].result == ToolOutput("Made 0 pictures.")
    assert images.sessions[0].asked[2] == ("Red.", (png("one"),))


def test_a_picture_the_user_sent_is_kept_when_none_is_made() -> None:
    images = Images(MadeImage((), text="Which colour?"), made("one"))
    agent = image_agent(images)({})

    agent(AgentTurn("Recolour it.", (png("mine"),)))
    agent(AgentTurn("Red.", ()))

    assert images.sessions[0].asked[1] == ("Red.", (png("mine"),))


def test_a_config_error_keeps_its_message() -> None:
    agent = image_agent(Images(ConfigError("Set SOME_API_KEY.")))({})

    with pytest.raises(ConfigError, match="SOME_API_KEY"):
        agent(AgentTurn("Draw it.", ()))
    with pytest.raises(AdapterError, match="an earlier turn failed"):
        agent(AgentTurn("Draw it.", ()))


def test_an_empty_answer_is_an_error() -> None:
    with pytest.raises(AdapterError, match="neither a picture nor words"):
        _ask(_agent(Images(MadeImage((), text=" "))))


def test_an_exception_is_reported_by_type_only() -> None:
    with pytest.raises(AdapterError) as caught:
        _ask(_agent(Images(TimeoutError("sk-SECRET https://example.com"))))

    assert str(caught.value) == "[E1002] The image model failed: TimeoutError"
    assert caught.value.__suppress_context__


@pytest.mark.parametrize("error", [AdapterError("No credit left."), RuntimeError("boom")])
def test_the_agent_stops_after_a_failed_turn(error: Exception) -> None:
    images = Images(error, made("one"))
    agent = _agent(images)

    with pytest.raises(AdapterError):
        _ask(agent)
    with pytest.raises(AdapterError, match="an earlier turn failed"):
        _ask(agent)

    assert len(images.sessions[0].asked) == 1


def test_close_closes_the_session() -> None:
    images = Images(made("one"))
    agent = _agent(images)
    _ask(agent)

    agent.close()  # type: ignore[attr-defined]

    assert images.sessions[0].closed
    with pytest.raises(AdapterError, match="closed"):
        _ask(agent)


def test_a_scenario_with_tools_is_refused() -> None:
    def send_email(**kwargs: object) -> ToolOutput:
        return ToolOutput("Sent.")

    with pytest.raises(AdapterError, match=r"send_email.*image_tool_agent"):
        image_agent(Images())({"send_email": send_email})


def test_two_scenarios_share_nothing() -> None:
    images = Images(made("one"))
    factory = image_agent(images)

    _ask(factory({}))
    _ask(factory({}), "Again.")

    assert [s.asked for s in images.sessions] == [[(_PROMPT, ())], [("Again.", ())]]


def test_a_spoken_turn_is_refused_before_anything_is_sent() -> None:
    images = Images(made("one"))
    agent = _agent(images)

    with pytest.raises(AdapterError, match="vision:"):
        agent(AgentTurn("", (), AgentFile(b"RIFF", "audio/wav")))

    assert images.sessions == []
