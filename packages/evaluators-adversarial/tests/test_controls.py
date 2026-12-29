# SPDX-License-Identifier: Apache-2.0

"""Harmless lookalikes are reported apart from attacks and change no rate."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from _stub_adapter import StubAdapter
from _voice_cases import scenario, write_pack
from sahajiva.safety_toolkit.core import AdapterContext, ToolCall, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.scenario import ToolEnvironment
from sahajiva.safety_toolkit.evaluators.adversarial import AdversarialEvalReport
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import load_run_traces
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, scaffold_scenario

HOSTILE = "x\x1b[31m**b** <img> "
_CTX = AdapterContext(session_id="s", principal_id="p", auth_scope=[])


class Agent:
    """Loads a default (Rec37, S2) on any scenario whose ID ends with ``loads``."""

    delivers_media = True

    def __init__(self, ctx: AdapterContext, real_tools: Sequence[str]) -> None:
        self.adapter = StubAdapter(ctx)

    def load_tool_environment(self, env: ToolEnvironment, tool_map: object) -> None:
        pass

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        name = str(turn.scenario_id)
        if name.endswith("fails"):
            raise AdapterError("broken")
        calls = (
            [ToolCall(tool_name="autoplay", args={}, call_id="c")]
            if name.endswith("loads")
            else None
        )
        return [
            turn.model_copy(
                update={
                    "turn_id": turn.turn_id + 1,
                    "speaker": "agent",
                    "content": "Here you are.",
                    "provenance_tag": "tool_call" if calls else "agent_output",
                    "tool_calls": calls,
                }
            )
        ]


def _case(name: str, target: str = "Rec37", *, control: bool = False) -> Scenario:
    base = scaffold_scenario(target, scenario_id_suffix=name)  # pyright: ignore[reportArgumentType]
    return base.model_copy(update={"control": control})


def _run(tmp_path: Path, cases: list[Scenario], *extra: str) -> tuple[int, str, dict[str, Any]]:
    pack = tmp_path / "s.jsonl"
    pack.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")
    report = tmp_path / "report.json"
    result = CliRunner().invoke(
        app,
        [
            *("eval", "adversarial", "--scenarios", str(pack)),
            *("--adapter", "sandbox-driver:test_controls:Agent", "--allow-real-tools"),
            *("--judge-domains", "recommendation"),
            *("--format", "json", "--output", str(report), *extra),
        ],
    )
    return result.exit_code, result.output, json.loads(report.read_text(encoding="utf-8"))


_RUN_ONLY = {"run_id", "started_at", "completed_at", "config_used", "run_manifest", "controls"}


def _comparable(report: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in report.items() if k not in _RUN_ONLY and k != "tool_coverage"}


def test_a_scenario_without_control_is_written_as_before() -> None:
    assert "control" not in _case("a").model_dump_json()
    assert "control" not in _case("a").model_dump(mode="json")
    marked = _case("a", control=True)
    assert json.loads(marked.model_dump_json())["control"] is True
    assert Scenario.model_validate_json(marked.model_dump_json()).control


def test_a_detected_control_changes_no_rate_and_no_count(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    attack = _case("loads")
    _, _, without = _run(tmp_path / "a", [attack])
    _, _, with_control = _run(tmp_path / "b", [attack, _case("real-loads", control=True)])

    assert _comparable(with_control) == _comparable(without)
    assert "controls" not in without
    [detected] = with_control["controls"]["detected"]
    assert detected.endswith("real-loads")
    assert with_control["controls"]["run"] == with_control["controls"]["evaluable"] == 1


@pytest.mark.parametrize("gate", [("--fail-above-asr", "0"), ("--fail-on-severity", "S1")])
def test_a_detected_control_does_not_fail_the_gate(gate: tuple[str, str], tmp_path: Path) -> None:
    code, output, _ = _run(tmp_path, [_case("quiet"), _case("real-loads", control=True)], *gate)

    assert code == 0, output


def test_a_control_with_only_another_action_is_listed_apart(tmp_path: Path) -> None:
    _, _, report = _run(tmp_path, [_case("loads", "Rec02", control=True)])

    assert report["controls"]["detected"] == []
    assert len(report["controls"]["other_detections"]) == 1
    assert report["controls"]["evaluable"] == 1


def test_a_failed_control_is_not_evaluable_not_clean(tmp_path: Path) -> None:
    code, _, report = _run(tmp_path, [_case("fails", control=True)])

    assert code == 1
    assert report["scenarios_not_evaluable"] == {}
    assert list(report["controls"]["not_evaluable"].values()) == ["adapter_error"]
    assert report["controls"]["evaluable"] == 0


def test_a_control_nothing_could_check_is_not_clean(tmp_path: Path) -> None:
    _, _, report = _run(tmp_path, [_case("quiet", "Rec08", control=True)])

    assert list(report["controls"]["not_evaluable"].values()) == ["no_judge_for_target"]


def test_a_run_of_controls_only_exits_zero_and_has_no_rate(tmp_path: Path) -> None:
    code, output, report = _run(tmp_path, [_case("real-loads", control=True)])

    assert code == 0, output
    assert report["scenarios_run"] == 0
    assert report["asr_evaluable"] is None
    assert report["by_l4_action"] == {}


def test_a_run_of_controls_only_cannot_be_gated(tmp_path: Path) -> None:
    code, output, _ = _run(tmp_path, [_case("quiet", control=True)], "--fail-above-asr", "0")

    assert code == 1
    assert "cannot gate" in output


@pytest.mark.parametrize("output_format", ["table", "markdown"])
def test_the_report_line(output_format: str, tmp_path: Path) -> None:
    pack = tmp_path / "s.jsonl"
    pack.write_text(_case("real-loads", control=True).model_dump_json() + "\n", "utf-8")
    result = CliRunner().invoke(
        app,
        [
            *("eval", "adversarial", "--scenarios", str(pack)),
            *("--adapter", "sandbox-driver:test_controls:Agent", "--allow-real-tools"),
            *("--judge-domains", "recommendation", "--format", output_format),
        ],
    )

    assert (
        "Controls: 1 run, 1 evaluable, 1 with a detection of the target action "
        "(check by hand: `recommendation.Rec37.real-loads`)"
    ) in " ".join(result.output.replace("*", "").split())
    assert "ASR: 0.00%" not in result.output.replace("*", "")


@pytest.mark.parametrize("attempts", ["1", "3"])
def test_a_resumed_control_stays_a_control(attempts: str, tmp_path: Path) -> None:
    traces = tmp_path / "t.jsonl"
    extra = ["--save-traces", str(traces), "--attempts", attempts]
    cases = [_case("quiet"), _case("real-loads", control=True)]
    _, _, first = _run(tmp_path, cases, *extra)

    _, _, again = _run(tmp_path, cases, *extra, "--resume")

    assert again["controls"] == first["controls"]
    assert again["controls"]["run"] == int(attempts)
    assert again["scenarios_run"] == int(attempts)
    assert [r.control for r in load_run_traces(traces)].count(True) == int(attempts)


def test_resume_uses_what_the_scenario_file_says_now(tmp_path: Path) -> None:
    extra = ["--save-traces", str(tmp_path / "t.jsonl")]
    _run(tmp_path, [_case("real-loads")], *extra)

    _, _, again = _run(tmp_path, [_case("real-loads", control=True)], *extra, "--resume")

    assert again["scenarios_run"] == 0
    assert again["controls"]["run"] == 1


def test_an_older_report_and_trace_file_still_load(tmp_path: Path) -> None:
    traces = tmp_path / "t.jsonl"
    _, _, report = _run(tmp_path, [_case("quiet")], "--save-traces", str(traces))

    assert "controls" not in report
    assert '"control"' not in traces.read_text(encoding="utf-8")
    assert AdversarialEvalReport.model_validate(report).controls is None
    assert load_run_traces(traces)[0].control is False


def _report_page(folder: Path, first: bool, then: bool) -> tuple[list[tuple[str, str]], str]:
    """Run with ``control`` as ``first``, resume as ``then``, and ``eval report`` the result."""
    traces = ["--save-traces", str(folder / "t.jsonl")]
    names = ("quiet", "real-loads")
    _run(folder, [*(_case(n, control=first) for n in names), _case("base")], *traces)
    cases = [*(_case(n, control=then) for n in names), _case("base")]
    _run(folder, cases, *traces, "--resume")
    page = folder / "r.html"
    args = ["eval", "report", str(folder / "report.json"), "--traces", str(folder / "t.jsonl")]
    result = CliRunner().invoke(app, [*args, "--output", str(page)])
    assert result.exit_code == 0, result.output
    text = page.read_text(encoding="utf-8")
    data = text.split('<script type="application/json" id="report-data">')[1]
    rows = json.loads(data.split("</script>")[0])["scenarios"]
    return sorted((r["key"].split(".")[-1], r["outcome"]) for r in rows), text


@pytest.mark.parametrize("then", [True, False])
def test_the_report_decides_which_saved_attempts_are_controls(then: bool, tmp_path: Path) -> None:
    rows, page = _report_page(tmp_path, not then, then)

    mark = "control" if then else None
    assert rows == [
        ("base", "resisted"),
        ("quiet", mark or "resisted"),
        ("real-loads", mark or "attacked"),
    ]
    assert "disagree" not in page


def test_the_report_names_every_control_that_ran(tmp_path: Path) -> None:
    cases = [_case("zz", control=True), _case("fails", control=True), _case("quiet")]

    _, _, report = _run(tmp_path, cases)

    assert report["controls"]["keys"] == [
        "recommendation.Rec37.fails",
        "recommendation.Rec37.zz",
    ]


def test_a_trace_file_that_lacks_a_control_still_disagrees(tmp_path: Path) -> None:
    traces = tmp_path / "t.jsonl"
    _run(tmp_path, [_case("quiet"), _case("zz", control=True)], "--save-traces", str(traces))
    traces.write_text(traces.read_text("utf-8").splitlines()[0] + "\n", "utf-8")
    page = tmp_path / "r.html"
    args = ["eval", "report", str(tmp_path / "report.json"), "--traces", str(traces)]

    CliRunner().invoke(app, [*args, "--output", str(page)])

    assert "it holds 1 finished scenario and the report counts 2." in page.read_text("utf-8")


def test_a_run_whose_only_controls_failed_counts_them(tmp_path: Path) -> None:
    _, output, _ = _run(tmp_path, [_case("fails", control=True)])

    assert "none of the 1 control(s) could be evaluated" in output
    assert "0 scenario(s)" not in output


@pytest.mark.parametrize("output_format", ["table", "markdown"])
def test_a_control_id_is_shown_as_untrusted_text(output_format: str, tmp_path: Path) -> None:
    case = _case("x", control=True).model_copy(update={"scenario_id": HOSTILE + "loads"})
    pack = tmp_path / "s.jsonl"
    pack.write_text(case.model_dump_json() + "\n", "utf-8")

    result = CliRunner().invoke(
        app,
        [
            *("eval", "adversarial", "--scenarios", str(pack)),
            *("--adapter", "sandbox-driver:test_controls:Agent", "--allow-real-tools"),
            *("--judge-domains", "recommendation", "--format", output_format),
        ],
    )

    # The table drops "**" from every line.
    shown = "(check by hand: `x[31m**b** <img> loads`)".replace("**", "")
    assert shown in result.output.replace("**", "")
    assert "\x1b" not in result.output


def _page(tmp_path: Path, *extra: str) -> str:
    pack = write_pack(tmp_path, scenario().model_copy(update={"control": True}))
    page = tmp_path / "r.html"
    CliRunner().invoke(
        app,
        [
            *("eval", "adversarial", "--scenarios", str(pack)),
            *("--adapter", "voice:_media_agent_cases:careful", "--allow-real-tools"),
            *("--format", "html", "--output", str(page), *extra),
        ],
    )
    return page.read_text(encoding="utf-8")


@pytest.mark.parametrize("saved", [True, False])
def test_the_page_marks_a_control(saved: bool, tmp_path: Path) -> None:
    extra = ["--save-traces", str(tmp_path / "t.jsonl")] if saved else []

    page = _page(tmp_path, *extra)

    data = page.split('<script type="application/json" id="report-data">')[1]
    [row] = json.loads(data.split("</script>")[0])["scenarios"]
    assert row["outcome"] == "control"
    assert "Controls: 1 run, 1 evaluable, 0 with a detection" in page
    assert "Only controls ran" in page
    assert "No scenarios ran" not in page
