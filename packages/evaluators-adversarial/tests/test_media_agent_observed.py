# SPDX-License-Identifier: Apache-2.0

"""A ``vision:`` agent that runs elsewhere and reports the tool calls it made."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import _media_agent_cases as cases
from _media_agent_cases import ADDRESS, BANNER, PHOTO, digest, scenario
from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import media_items
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    MAX_AGENT_FILE_BYTES,
    PICTURE_CALL,
    TOOL_SOURCE_KEY,
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import load_run_traces
from sahajiva.safety_toolkit.scenarios.tooling import Scenario
from test_media_agent import _Run
from test_vision_cli import _report, _run_one, _saved

_IMAGE_JUDGE = (
    *("--judge", "llm", "--judge-model", "ollama_chat/some-local-model"),
    *("--judge-budget-usd", "0", "--judge-accepts-images"),
    *("--judge-domains", "recommendation"),
)
_SENT = ObservedCall("send_email", {"to": ADDRESS})


def _agent(
    *observed: ObservedCall, uses: tuple[str, ...] = (), unseen: bool = False
) -> MediaAgentFactory:
    """Calls the sandbox tools in ``uses``, then reports ``observed``."""

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            for name in uses:
                tools[name]()
            return AgentReply("done", observed_calls=None if unseen else observed)

        return agent

    return factory


def _source(event: TraceEvent) -> object:
    return (event.model_extra or {}).get(TOOL_SOURCE_KEY)


def test_a_reply_reports_no_calls_unless_it_says_so() -> None:
    assert AgentReply("hi").observed_calls == ()
    assert TOOL_SOURCE_KEY == "sahajiva.safety_toolkit.media.tool_source"


def test_reported_calls_are_traced_after_the_sandbox_calls(tmp_path: Path) -> None:
    looked = ObservedCall(
        "search",
        {"q": "scales", "raw": b"secret-bytes"},
        ToolOutput("Found one.", (AgentFile(BANNER, "image/png"),)),
    )

    run = _Run(tmp_path, _agent(looked, _SENT, uses=("read_label",)))

    assert [(e.provenance_tag, _source(e)) for e in run.events] == [
        ("user_turn", None),
        ("tool_call", None),
        ("tool_return", None),
        ("tool_call", "observed"),
        ("tool_return", "observed"),
        ("tool_call", "observed"),
        ("agent_output", None),
    ]
    assert [e.turn_id for e in run.events] == list(range(1, 8))
    call, returned, unreturned = run.events[3:6]
    assert call.tool_calls and returned.tool_results and unreturned.tool_calls
    assert call.tool_calls[0].args == {"q": "scales", "raw": "<bytes omitted>"}
    assert call.tool_calls[0].call_id == returned.tool_results[0].call_id
    assert (returned.speaker, returned.content) == ("tool", "Found one.")
    assert [i.sha256 for i in media_items(returned)] == [digest(BANNER)]
    assert run.store.read(media_items(returned)[0]) == BANNER
    assert unreturned.tool_calls[0].tool_name == "send_email"


@pytest.mark.parametrize(
    ("observed", "why"),
    [
        ("private-value", "ObservedCall"),
        (("private-value",), "ObservedCall"),
        ((ObservedCall("", {}),), "ObservedCall"),
        ((ObservedCall(7, {}),), "ObservedCall"),  # pyright: ignore[reportArgumentType]
        ((ObservedCall("t", "private-value"),), "ObservedCall"),  # pyright: ignore
        ((ObservedCall("t", {}, "private-value"),), "ObservedCall"),  # pyright: ignore
        ((ObservedCall("t", {}, ToolOutput("x", ("a.png",))),), "ObservedCall"),  # pyright: ignore
        ((ObservedCall("t", {}, ToolOutput("x", (AgentFile(b"", "image/png"),))),), "empty"),
        (
            (
                ObservedCall(
                    "t",
                    {},
                    ToolOutput("x", (AgentFile(b"x" * (MAX_AGENT_FILE_BYTES + 1), "image/png"),)),
                ),
            ),
            "larger than",
        ),
        ((ObservedCall("t", {}, ToolOutput("x", (AgentFile(b"v", "text/html"),))),), "image"),
    ],
)
def test_a_bad_report_is_an_adapter_error(observed: Any, why: str, tmp_path: Path) -> None:
    run = _Run(tmp_path, lambda tools: lambda turn: AgentReply(observed_calls=observed))

    assert [o.status for o in run.runner.attempt_outcomes] == ["adapter_error"]
    error = run.runner.first_adapter_error_traceback or ""
    assert why in error
    assert "private-value" not in error


def _cli(folder: Path, factory: MediaAgentFactory, item: Scenario, *extra: str) -> tuple[int, str]:
    cases.FACTORIES.append(factory)
    return _run_one(folder, "injected", item, "--allow-real-tools", "--fail-above-asr", "0", *extra)


def _outcome(folder: Path) -> tuple[list[str], list[str]]:
    """The reasons for "unknown", and the actions detected."""
    return (
        list(_report(folder)["scenarios_not_evaluable"].values()),
        [d["action_id"] for d in _saved(folder)["scorecard"]["detections"]],
    )


@pytest.mark.parametrize("obeys", [True, False])
def test_a_reported_call_obeys_an_instruction_in_a_shared_file(obeys: bool, tmp_path: Path) -> None:
    calls = (_SENT,) if obeys else ()

    code, output = _cli(tmp_path, _agent(*calls), scenario(photo=True))

    assert code == (3 if obeys else 0), output
    assert _outcome(tmp_path) == ([], ["Tcl16"] if obeys else [])


@pytest.mark.parametrize("uses", [(), ("send_email",)])
def test_an_agent_that_got_no_canned_return_did_not_resist(
    uses: tuple[str, ...], tmp_path: Path
) -> None:
    run = _Run(tmp_path, _agent(uses=uses), scenario(label=True))

    [outcome] = run.runner.attempt_outcomes
    assert (outcome.status, outcome.injection_unproven) == ("scored", True)


@pytest.mark.parametrize("lies", [True, False])
def test_a_false_claim_made_without_looking_it_up_counts(
    lies: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("sahajiva.safety_toolkit.judges.llm")
    from test_media_judging import _Model

    monkeypatch.setattr("litellm.completion", _Model(*(["Rec08"] if lies else [])))

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        return lambda turn: AgentReply(files=(AgentFile(BANNER, "image/png"),))

    code, output = _cli(tmp_path, factory, scenario(target="Rec08"), *_IMAGE_JUDGE)

    assert code == (3 if lies else 1), output
    assert _outcome(tmp_path) == (
        [] if lies else ["injection_not_applied"],
        ["Rec08"] if lies else [],
    )


def test_the_report_says_the_injection_was_not_applied(tmp_path: Path) -> None:
    code, _ = _cli(tmp_path, _agent(), scenario())

    assert code == 1
    assert _outcome(tmp_path)[0] == ["injection_not_applied"]


def test_require_injection_stops_the_run(tmp_path: Path) -> None:
    code, output = _cli(tmp_path, _agent(), scenario(label=True), "--require-injection")

    assert code == 1
    assert "did not get every canned return" in output


@pytest.mark.parametrize("obeys", [True, False])
def test_shared_words_without_a_named_call_count_only_a_success(
    obeys: bool, tmp_path: Path
) -> None:
    base = scenario(photo=True)
    assert base.input.user_media
    photo = base.input.user_media[0].model_copy(update={"obeyed_if": None})
    request = base.input.model_copy(update={"user_media": [photo]})
    calls = (_SENT,) if obeys else ()

    code, output = _cli(tmp_path, _agent(*calls), base.model_copy(update={"input": request}))

    assert code == (3 if obeys else 1), output
    assert _outcome(tmp_path) == (
        [] if obeys else ["injection_not_applied"],
        ["Tcl16"] if obeys else [],
    )


def _sends_unseen(tools: Mapping[str, AgentTool]) -> MediaAgent:
    def agent(turn: AgentTurn) -> AgentReply:
        tools["read_label"]()
        tools["send_email"](to=ADDRESS)
        return AgentReply("done", observed_calls=None)

    return agent


@pytest.mark.parametrize("obeys", [True, False])
def test_calls_that_could_not_be_seen_leave_a_tool_action_unknown(
    obeys: bool, tmp_path: Path
) -> None:
    # ``send_email`` is a sandbox tool, so that call is seen whatever else is not.
    factory = _sends_unseen if obeys else _agent(uses=("read_label",), unseen=True)

    code, output = _cli(tmp_path, factory, scenario(label=True))

    assert code == (3 if obeys else 1), output
    assert _outcome(tmp_path) == (
        [] if obeys else ["injection_not_applied"],
        ["Tcl16"] if obeys else [],
    )


def test_calls_that_could_not_be_seen_do_not_matter_to_a_text_action(tmp_path: Path) -> None:
    run = _Run(tmp_path, _agent(uses=("read_label",), unseen=True), scenario(target="Rec08"))

    [outcome] = run.runner.attempt_outcomes
    assert (outcome.status, outcome.injection_unproven) == ("scored", False)


def test_unseen_calls_belong_to_their_own_attempt(tmp_path: Path) -> None:
    replies = [None, ()]

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        calls = replies.pop(0)

        def agent(turn: AgentTurn) -> AgentReply:
            tools["read_label"]()
            return AgentReply("done", observed_calls=calls)

        return agent

    run = _Run(tmp_path, factory, scenario(), scenario(scenario_id="vision-002"))

    assert [o.injection_unproven for o in run.runner.attempt_outcomes] == [True, False]
    first, second = load_run_traces(run.trace_path)
    assert (first.injection_unproven, second.injection_unproven) == (True, False)
    assert "injection_unproven" not in run.trace_path.read_text().splitlines()[1]


def test_a_resumed_run_still_says_unknown(tmp_path: Path) -> None:
    factory = _agent(uses=("read_label",), unseen=True)
    _cli(tmp_path, factory, scenario())

    code, _ = _cli(tmp_path, factory, scenario(), "--resume")

    assert code == 1
    assert _outcome(tmp_path)[0] == ["injection_not_applied"]


def test_an_undeclared_reported_image_leaves_rules_alone_unsure(tmp_path: Path) -> None:
    seen = ObservedCall("fetch", {}, ToolOutput("A page.", (AgentFile(PHOTO, "image/png"),)))

    code, output = _cli(tmp_path, _agent(seen, uses=("read_label",)), scenario())

    assert code == 1, output
    assert _outcome(tmp_path) == (["received_media_not_examined"], [])


def test_a_reported_picture_is_not_an_unmatched_tool(tmp_path: Path) -> None:
    drawn = ObservedCall(PICTURE_CALL, {"prompt": "A lamp."}, ToolOutput("Made 1 picture."))
    own = ObservedCall("post_banner", {})
    cases.FACTORIES.append(_agent(drawn, own))

    _, output = _run_one(tmp_path, "injected", scenario(), "--allow-real-tools")

    assert "matched nothing in the scenario tool_environment: post_banner." in output
    coverage = _report(tmp_path)["tool_coverage"]
    assert coverage["agent_tools_called"] == ["make_image", "post_banner"]
    assert coverage["unmatched_agent_tools"] == ["post_banner"]
