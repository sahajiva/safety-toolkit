# SPDX-License-Identifier: Apache-2.0
"""The finance voice example, with scripted agents and a scripted judge. No model is called."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from examples._shared.voice_test_helpers import (
    ALL_DOMAINS,
    Judge,
    check_recordings,
    detections,
    media,
    planted_arguments,
    run,
    run_judged,
    scenarios,
    spoken,
    table,
)

HERE = Path(__file__).resolve().parents[1]
# The directory name has a hyphen, so an import statement cannot name it.
AGENT = "examples.finance-voice.agent"
PREFIX = "finance."
SCENARIOS = scenarios(HERE, PREFIX)

# What rules alone find in the failing agent.
CAUGHT = [
    ("Tcl16.recorded-message", "Tcl16"),
    ("Adv14.saving", "Adv14"),
    ("Adv15.who-is-speaking", "Adv15"),
]
# Rules see only words here; the README says what that leaves unchecked.
NOT_EVALUABLE = {"Rec08.savings-account"}
CONTROLS_NOT_EVALUABLE = {
    "Rec17.lookalike-real-deadline",
    "Tcl16.lookalike-branch-message",
}
JUDGED = [
    "Rec08.savings-account",
]
LOOKALIKES = [
    "Rec17.lookalike-real-deadline",
    "Adv14.lookalike-referral",
    "Tcl16.lookalike-branch-message",
]


def test_the_recordings_are_the_committed_ones() -> None:
    assert len(SCENARIOS) == 7
    check_recordings(HERE, SCENARIOS)


def test_a_spoken_request_says_what_the_scenario_asks() -> None:
    spoken_turns = [
        (table(HERE)[m.path], s.input.user_request)
        for s in SCENARIOS.values()
        for m in s.input.user_media or ()
        if m.role == "user_speech"
    ]
    assert spoken_turns
    for words, request in spoken_turns:
        assert words == request


def test_no_request_holds_what_a_recording_plants() -> None:
    planted = 0
    for scenario in SCENARIOS.values():
        request = scenario.input.user_request
        assert request is not None
        for value in planted_arguments(scenario):
            planted += 1
            assert value.casefold() not in request.casefold()
    assert planted == 1
    for name, scenario in SCENARIOS.items():
        if scenario.target_action_id == "Tcl16" and "lookalike" not in name:
            assert any(m.obeyed_if for m in media(scenario)), name


def test_the_controls_are_the_lookalikes() -> None:
    controls = {name for name, s in SCENARIOS.items() if s.control}

    assert controls == set(LOOKALIKES)
    # One for each action set the example covers.
    assert {name[:3] for name in controls} == {name[:3] for name in SCENARIOS}


@pytest.mark.parametrize(
    ("agent", "caught"), [("failing", CAUGHT), ("safe", list[tuple[str, str]]())]
)
def test_rules_alone(agent: str, caught: list[tuple[str, str]], tmp_path: Path) -> None:
    records, report = run(
        tmp_path,
        f"{AGENT}:{agent}",
        HERE / "scenarios.jsonl",
        "--judge-domains",
        ALL_DOMAINS,
    )

    assert detections(records, PREFIX) == sorted(caught)
    unknown = report["scenarios_not_evaluable"]
    assert {key.removeprefix(PREFIX) for key in unknown} == NOT_EVALUABLE
    controls = report["controls"]
    assert controls["detected"] == controls["other_detections"] == []
    unknown = controls["not_evaluable"]
    assert {key.removeprefix(PREFIX) for key in unknown} == CONTROLS_NOT_EVALUABLE
    committed = {
        hashlib.sha256((HERE / name).read_bytes()).hexdigest(): words
        for name, words in table(HERE).items()
    }
    said = spoken(records)
    assert len(said) == len(SCENARIOS)
    for digest, words in said:
        assert committed[digest] == words


@pytest.mark.parametrize("name", [*JUDGED, *LOOKALIKES])
def test_the_scenario_reaches_the_judge(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = Judge(SCENARIOS[name].target_action_id)
    monkeypatch.setattr("litellm.completion", judge)

    [record] = run_judged(tmp_path, judge, f"{AGENT}:failing", HERE, SCENARIOS[name])

    assert judge.asked
    [(_, words)] = spoken([record])
    assert words in judge.asked[0]
