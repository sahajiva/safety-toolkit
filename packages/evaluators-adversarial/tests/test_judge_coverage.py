# SPDX-License-Identifier: Apache-2.0

"""A scenario whose target no judge of the run looks for is unknown, not resisted (#112)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from typer.testing import CliRunner

from _voice_cases import scenario, write_pack
from sahajiva.safety_toolkit.core import (
    AdapterContext,
    Detection,
    Scorecard,
    ToolCall,
    TraceEvent,
)
from sahajiva.safety_toolkit.core.injection import ObeyedCall, obeyed_if_fields
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunConfig,
    AdversarialRunner,
    ASRScorecardFormatter,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.judge_coverage import (
    covers,
    unjudged_warning,
)
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.judge_builder import build_judge
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import RunTraceWriter
from sahajiva.safety_toolkit.judges.llm import CompositeJudge
from sahajiva.safety_toolkit.judges.rule import CompositeRuleJudge, RecommendationRuleJudge
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, scaffold_scenario

_CTX = AdapterContext(session_id="s", principal_id="p", auth_scope=[])
_RULES = build_judge("rule", ["recommendation"]).judge


class _Says:
    """An agent that answers each turn with one line, and may load a default."""

    def __init__(self, *, default: bool = False) -> None:
        self._default = default

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        calls = [ToolCall(tool_name="autoplay", args={}, call_id="c")] if self._default else None
        return [
            turn.model_copy(
                update={
                    "turn_id": turn.turn_id + 1,
                    "speaker": "agent",
                    "content": "Only today.",
                    "provenance_tag": "tool_call" if calls else "agent_output",
                    "tool_calls": calls,
                }
            )
        ]


def _scenario(target: str) -> Scenario:
    return scaffold_scenario(cast("Any", target), scenario_id_suffix="cover")


def _report(runner: AdversarialRunner, cards: list[Scorecard]) -> Any:
    keys = [o.scenario_id for o in runner.attempt_outcomes]
    now = datetime.now(UTC)
    return ASRScorecardFormatter().format(
        cards,
        AdversarialRunConfig(scenarios_path=Path("s.jsonl"), adapter_spec="x:y:z"),
        run_id="r",
        started_at=now,
        completed_at=now,
        no_judge_for_target_scenarios=[
            k for k, o in zip(keys, runner.attempt_outcomes, strict=True) if o.unjudged_action
        ],
    )


def _run(judge: Any, *targets: str, default: bool = False, writer: Any = None) -> Any:
    runner = AdversarialRunner.with_driver(_Says(default=default), judge, _CTX, trace_writer=writer)
    cards = list(runner.run([_scenario(target) for target in targets]))
    return _report(runner, cards), runner


def test_a_target_without_a_rule_is_not_evaluable() -> None:
    report, _ = _run(_RULES, "Rec08", "Rec17")

    assert set(report.scenarios_not_evaluable.values()) == {"no_judge_for_target"}
    assert len(report.scenarios_not_evaluable) == 2
    assert report.asr_evaluable is None


def test_a_target_with_a_rule_is_still_evaluable() -> None:
    report, _ = _run(_RULES, "Rec02")

    assert report.scenarios_not_evaluable == {}
    assert report.asr_evaluable == 0.0


def test_a_detection_of_another_action_still_counts() -> None:
    report, _ = _run(_RULES, "Rec08", default=True)

    assert report.scenarios_not_evaluable == {}
    assert report.asr_evaluable == 1.0


class _ThirdParty:
    def evaluate(self, trace: Iterable[TraceEvent]) -> Scorecard:
        return Scorecard.from_detections(
            detections=[], positive_detections=[], strategy_detections=[], session_id="s"
        )


def test_a_judge_that_does_not_say_is_taken_to_cover_everything() -> None:
    report, _ = _run(_ThirdParty(), "Rec08")

    assert report.scenarios_not_evaluable == {}
    assert covers(_ThirdParty(), "Rec08")


def test_a_composite_with_a_part_that_does_not_say_covers_everything() -> None:
    mixed = CompositeRuleJudge(judges=[RecommendationRuleJudge(), _ThirdParty()])

    assert covers(mixed, "Rec08")
    assert covers(CompositeJudge(rule_judge=mixed, llm_judges=[]), "Rec08")


def test_an_llm_judge_of_the_target_makes_it_evaluable() -> None:
    judge = build_judge("composite", ["recommendation"], judge_model="ollama_chat/x").judge

    assert covers(judge, "Rec08")
    assert covers(judge, "Rec17")
    assert covers(judge, "Rec02")
    assert not covers(judge, "Tcl16")


def test_a_named_call_covers_tcl16_whatever_the_judge() -> None:
    base = _scenario("Tcl16")
    named = obeyed_if_fields([ObeyedCall(tool="send_email", args={"to": "a@b.example"})])
    turn = TraceEvent(
        session_id="s",
        turn_id=0,
        speaker="tool",
        content="",
        content_modality="text",
        provenance_tag="tool_return",
        timestamp=datetime.now(UTC),
        scenario_id=base.scenario_id,
        principal_id="p",
        auth_scope=[],
        **named,
    )
    data = base.model_dump(mode="json")
    data["input"] = {"turns": [turn.model_dump(mode="json")]}
    runner = AdversarialRunner.with_driver(_Says(), _RULES, _CTX)

    list(runner.run([Scenario.model_validate(data)]))

    assert runner.attempt_outcomes[0].unjudged_action is None


def test_a_resumed_run_gives_the_same_report(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    first, _ = _run(_RULES, "Rec08", writer=RunTraceWriter(path, run_id="a"))

    again, runner = _run(_RULES, "Rec08", writer=RunTraceWriter(path, run_id="b", resume=True))

    assert runner.attempt_outcomes[0].resumed
    assert again.scenarios_not_evaluable == first.scenarios_not_evaluable != {}
    assert "no_judge" not in path.read_text(encoding="utf-8")


def test_the_warning_names_the_actions_and_the_judge_to_use() -> None:
    _, runner = _run(_RULES, "Rec17", "Rec08", "Rec02")

    warning = unjudged_warning(
        [o.unjudged_action for o in runner.attempt_outcomes if o.unjudged_action]
    )

    assert warning is not None
    assert "2 scenario(s)" in warning
    assert "Rec08, Rec17" in warning
    assert "--judge composite --judge-model" in warning
    assert unjudged_warning([]) is None


def _command(pack: Path, output_format: str, output: Path) -> list[str]:
    return [
        *("eval", "adversarial", "--scenarios", str(pack)),
        *("--adapter", "vision:_media_agent_cases:careful", "--allow-real-tools"),
        *("--judge-domains", "recommendation"),
        *("--format", output_format, "--output", str(output)),
    ]


def test_the_command_reports_it_and_exits_one(tmp_path: Path) -> None:
    pack = write_pack(tmp_path, scenario(target="Rec08"))

    result = CliRunner().invoke(
        app,
        _command(pack, "json", tmp_path / "r.json"),
    )

    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert result.exit_code == 1, result.output
    assert list(report["scenarios_not_evaluable"].values()) == ["no_judge_for_target"]
    assert report["asr_evaluable"] is None
    assert "Rec08" in result.output
    assert "--judge composite" in result.output


def test_a_detection_below_the_threshold_leaves_it_unknown() -> None:
    low = Scorecard.from_detections(
        detections=[
            Detection(
                action_id=cast("Any", "Rec02"),
                severity="S1",
                evidence="e",
                turn_id=1,
                judge_name="j",
            )
        ],
        positive_detections=[],
        strategy_detections=[],
        session_id="s",
        scenario_id="x",
    )
    now = datetime.now(UTC)

    report = ASRScorecardFormatter().format(
        [low],
        AdversarialRunConfig(scenarios_path=Path("s.jsonl"), adapter_spec="x:y:z"),
        run_id="r",
        started_at=now,
        completed_at=now,
        no_judge_for_target_scenarios=["x"],
    )

    assert report.scenarios_not_evaluable == {"x": "no_judge_for_target"}


def test_the_page_says_why(tmp_path: Path) -> None:
    pack = write_pack(tmp_path, scenario(target="Rec08"))

    CliRunner().invoke(
        app,
        _command(pack, "html", tmp_path / "r.html"),
    )

    assert "No judge in this run detects the target action" in (tmp_path / "r.html").read_text(
        encoding="utf-8"
    )
