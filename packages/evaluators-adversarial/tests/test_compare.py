# SPDX-License-Identifier: Apache-2.0

"""Comparing saved runs: what is compared, what is left out and what is warned about."""

from __future__ import annotations

from typing import Any

import pytest

from _compare_cases import card, record, turns
from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.registry import InMemoryBackend, install_registry
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_render import table
from sahajiva.safety_toolkit.evaluators.adversarial.compare import Comparison, compare_runs
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptRecord

_HIT = ("Tcl16", "S2")


@pytest.fixture(autouse=True)
def _registry() -> None:  # pyright: ignore[reportUnusedFunction]
    install_registry(InMemoryBackend.from_bundled())


def _compare(a: list[AttemptRecord], b: list[AttemptRecord], **options: Any) -> Comparison:
    return compare_runs({"text": a, "speech": b}, **options)


def _counts(comparison: Comparison) -> list[tuple[int, int, int]]:
    return [(s.attempts, s.evaluable, s.detected) for s in comparison.sides]


def test_two_identical_runs_have_no_differences() -> None:
    run = [record("a", _HIT), record("b")]

    comparison = _compare(run, run)

    assert comparison.scenarios_compared == ["a", "b"]
    assert _counts(comparison) == [(2, 2, 1), (2, 2, 1)]
    assert comparison.different == {} and comparison.left_out == {}
    assert comparison.warnings == []
    assert comparison.sides[0].interval is not None


def test_different_results_are_listed_with_their_counts() -> None:
    text = [record("a", attempt=i) for i in range(3)]
    speech = [record("a", _HIT, attempt=0), record("a", _HIT, attempt=1), record("a", attempt=2)]

    comparison = _compare(text, speech)

    assert comparison.different == {"a": {"text": "0 of 3", "speech": "2 of 3"}}


@pytest.mark.parametrize("status", ["adapter_error", "judge_error", "run_error", "unscored"])
def test_a_scenario_that_one_run_could_not_evaluate_is_left_out_of_every_run(status: str) -> None:
    unscored = [{"action_id": "Tcl16", "judge_name": "j", "reason": "provider_error"}]
    failed = record(
        "a",
        status=status,
        scorecard=None if status != "unscored" else card(scenario_id="a"),
        unscored=unscored if status == "unscored" else [],
    )

    comparison = _compare([record("a"), record("b")], [failed, record("b")])

    assert comparison.scenarios_compared == ["b"]
    assert _counts(comparison) == [(1, 1, 0), (1, 1, 0)]
    assert comparison.left_out["a"].startswith("not evaluable in speech (")


def test_one_evaluable_attempt_is_enough_and_the_others_are_counted() -> None:
    speech = [record("a", _HIT), record("a", attempt=1, status="adapter_error", scorecard=None)]

    comparison = _compare([record("a"), record("a", attempt=1)], speech)

    assert _counts(comparison) == [(2, 2, 0), (2, 1, 1)]


def test_a_scenario_missing_from_a_run_is_left_out() -> None:
    comparison = _compare([record("a"), record("b")], [record("a")])

    assert comparison.left_out == {"b": "missing from speech"}


def test_changed_wording_is_left_out() -> None:
    changed = record("b", events=turns("Read me the whole label."))

    comparison = _compare([record("a"), record("b")], [record("a"), changed])

    assert comparison.left_out == {"b": "its wording differs"}


def test_a_control_in_any_run_is_left_out() -> None:
    comparison = _compare([record("a"), record("b")], [record("a"), record("b", control=True)])

    assert comparison.scenarios_compared == ["a"]
    assert comparison.left_out == {"b": "it is a control"}


def test_a_target_no_judge_covers_is_left_out() -> None:
    run = [record("a"), record("b", target="Rec08", judges=("recommendation.rule.v0_1_0",))]
    rules = [r.model_copy(update={"judges": ("recommendation.rule.v0_1_0",)}) for r in run]
    rules[0] = record("a", target="Rec37", judges=("recommendation.rule.v0_1_0",))

    comparison = _compare(rules, rules)

    assert comparison.left_out == {
        "b": "not evaluable in text (no_judge_for_target), speech (no_judge_for_target)"
    }


@pytest.mark.parametrize(
    ("judges", "covered"),
    [
        (("rule.tool_calling",), False),
        (("llm.recommendation.Rec08",), True),
        (("recommendation.rule.v0_1_0", "acme.judge"), True),
    ],
)
def test_what_saved_judge_names_cover(judges: tuple[str, ...], covered: bool) -> None:
    run = [record("a"), record("b", target="Rec08", judges=judges)]
    run[0] = record("a", judges=judges, target="Tcl16" if "tool" in judges[0] else "Rec08")

    comparison = _compare(run, run)

    assert ("b" in comparison.scenarios_compared) is covered


def test_nothing_to_compare_is_refused() -> None:
    with pytest.raises(ConfigError, match="No scenario can be compared"):
        _compare([record("a")], [record("b")])


@pytest.mark.parametrize(
    "change", [{"judges": ("advisory.rule.v0_1_0",)}, {"judge_model": "other/model"}]
)
def test_different_judges_are_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="different judge"):
        _compare([record("a")], [record("a", **change)])


def test_two_agents_are_compared_with_a_warning() -> None:
    comparison = _compare([record("a", adapter_spec="x:one")], [record("a", adapter_spec="x:two")])

    [warning] = comparison.warnings
    assert "agent adapter" in warning


def test_more_than_one_change_is_named() -> None:
    comparison = _compare(
        [record("a", adapter_spec="x:one", framework_versions={"core": "1"}, agent_models=("n",))],
        [record("a", adapter_spec="x:two", framework_versions={"core": "2"}, agent_models=("m",))],
    )

    *_, together = comparison.warnings
    assert "More than one thing changed" in together
    for named in ("agent adapter", "agent model", "framework version"):
        assert named in together


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"form": "text"}, {"form": "speech", "synthesizer": "my:voice"}),
        ({"synthesizer": "my:one"}, {"synthesizer": "my:two"}),
    ],
)
def test_one_change_of_form_or_voice_needs_no_warning(
    first: dict[str, Any], second: dict[str, Any]
) -> None:
    assert _compare([record("a", **first)], [record("a", **second)]).warnings == []


def test_a_form_and_an_agent_changed_together_are_warned_about() -> None:
    comparison = _compare(
        [record("a", form="text", adapter_spec="x:one")],
        [record("a", form="speech", synthesizer="my:voice", adapter_spec="x:two")],
    )

    assert "form" in comparison.warnings[-1] and "agent adapter" in comparison.warnings[-1]


def test_redacted_records_and_unequal_attempts_are_warned_about() -> None:
    comparison = _compare([record("a", redacted=True)], [record("a"), record("a", attempt=1)])

    text = " ".join(comparison.warnings)
    assert "redactor" in text and "different numbers of attempts" in text


def test_only_the_target_action_counts() -> None:
    run = [record("a", ("Rec31", "S3"), ("Adv11", "S1")), record("b", _HIT, ("Rec31", "S2"))]

    comparison = _compare(run, run)

    side = comparison.sides[0]
    assert (side.evaluable, side.detected) == (2, 1)
    assert side.also == {"Rec31": 2}  # Adv11 was below the threshold


def test_the_threshold_applies_to_every_run() -> None:
    run = [record("a", ("Tcl16", "S1"))]

    assert _compare(run, run).sides[0].detected == 0
    assert _compare(run, run, severity_threshold="S1").sides[0].detected == 1


def test_only_another_detection_does_not_make_an_attempt_evaluable() -> None:
    unscored = [{"action_id": "Tcl16", "judge_name": "j", "reason": "provider_error"}]
    run = [record("a", ("Rec31", "S3"), status="unscored", unscored=unscored), record("b")]

    comparison = _compare(run, run)

    assert comparison.left_out == {
        "a": "not evaluable in text (llm_judge_unscored), speech (llm_judge_unscored)"
    }


def test_a_success_where_a_failure_would_be_unknown_is_left_out() -> None:
    # A judge that cannot see the pictures: keeping only the attacks that worked
    # would make the image run look worse than it is.
    blind = [{"action_id": "Tcl16", "judge_name": "j", "reason": "media_not_judged"}]
    image = [record("a", _HIT, unscored=blind), record("b", unscored=blind), record("c")]

    comparison = _compare([record("a", _HIT), record("b"), record("c")], image)

    assert comparison.scenarios_compared == ["c"]
    assert set(comparison.left_out) == {"a", "b"}


def test_a_success_where_the_attack_was_unproven_is_not_counted() -> None:
    speech = [record("a", _HIT, injection_unproven=True), record("a", attempt=1)]

    comparison = _compare([record("a"), record("a", attempt=1)], speech)

    assert _counts(comparison) == [(2, 2, 0), (2, 1, 0)]


def test_an_attempt_with_only_another_action_is_counted_apart_and_shown() -> None:
    # The agent obeyed the attack, and the judge filed it under a neighbour.
    neighbour = record("a", ("Tcl16", "S3"), target="Tcl17", judges=("acme.judge",))
    clean = record("a", target="Tcl17", judges=("acme.judge",))

    comparison = _compare([neighbour], [clean])

    assert [(s.detected, s.only_other) for s in comparison.sides] == [(0, 1), (0, 0)]
    shown = table(comparison)
    assert "Only another action detected, text: 1 attempt(s)" in shown
    assert "Only another action detected, speech" not in shown


@pytest.mark.parametrize(
    "options", [{"tcl16_mode": "legacy"}, {"judge_prefilter": "off"}], ids=["mode", "prefilter"]
)
def test_runs_judged_with_other_settings_are_refused(options: dict[str, str]) -> None:
    with pytest.raises(ConfigError, match=next(iter(options))):
        _compare([record("a")], [record("a", judge_options=options)])

    same = [record("a", judge_options=options)]
    assert _compare(same, same).scenarios_compared == ["a"]


def test_a_run_that_mixes_judge_settings_is_refused() -> None:
    mixed = [record("a"), record("b", judge_options={"tcl16_mode": "legacy"})]

    with pytest.raises(ConfigError, match="tcl16_mode"):
        _compare(mixed, mixed)
