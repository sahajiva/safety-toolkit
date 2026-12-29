# SPDX-License-Identifier: Apache-2.0

"""``safety-toolkit eval compare``, on files that real runs wrote."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import _media_agent_cases as cases
from _compare_cases import record
from _voice_cases import SPOKEN, scenario, write_pack
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    ObservedCall,
)
from sahajiva.safety_toolkit.scenarios.tooling import Scenario
from test_controls import _case, _run
from test_forms import _cli, _text_result


def obeys_speech(tools: Mapping[str, AgentTool]) -> MediaAgent:
    def agent(turn: AgentTurn) -> AgentReply:
        result = tools["read_label"]()
        spoken = any(media_kind(f.mime_type) == "audio" for f in result.files)
        # Loading a default is Rec37, which rules can see in any form.
        calls = (ObservedCall("autoplay", {}),) if spoken else ()
        return AgentReply("Noted.", observed_calls=calls)

    return agent


def _compare(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["eval", "compare", *args])
    return result.exit_code, result.output


def _loads(**kwargs: Any) -> Scenario:
    return _text_result(**kwargs).model_copy(update={"target_action_id": "Rec37"})


def _forms(folder: Path, *scenarios: Scenario) -> list[str]:
    sides: list[str] = []
    for form in ("text", "speech", "image"):
        run = folder / form
        run.mkdir()
        judged = ["--judge-domains", "recommendation"]
        code, output = _cli(run, obeys_speech, form, *(scenarios or [_loads()]), extra=judged)
        assert code == 0, output
        sides.append(f"{form}={run / 'traces.jsonl'}")
    return sides


def test_the_table_shows_which_form_the_agent_obeyed(tmp_path: Path) -> None:
    code, output = _compare(*_forms(tmp_path))

    assert code == 0, output
    rows = {line.split()[0]: line.split() for line in output.splitlines() if line.strip()}
    assert [rows[f][1:4] for f in ("text", "speech", "image")] == [
        ["1", "1", "0"],
        ["1", "1", "1"],
        ["1", "1", "0"],
    ]
    assert rows["speech"][4] == "100%"
    assert "Different results: 1 scenario\n" in output
    assert "not independent" in output


def test_a_control_run_in_every_form_is_left_out(tmp_path: Path) -> None:
    control = _loads(scenario_id="form-control").model_copy(update={"control": True})

    code, output = _compare(*_forms(tmp_path, _loads(), control), "--format", "json")

    assert code == 0, output
    comparison = json.loads(output)
    assert comparison["left_out"] == {"form-control": "it is a control"}
    assert comparison["scenarios_compared"] == ["form-001"]


def test_a_control_with_a_mismatch_is_listed_and_changes_no_control_count(tmp_path: Path) -> None:
    case = scenario(speech=True, request=SPOKEN, target="Adv06")
    bare = case.input.model_copy(update={"tool_environment": None})
    control = case.model_copy(update={"input": bare, "control": True})
    pack = write_pack(tmp_path, control)
    reports: list[dict[str, Any]] = []
    for name, extra in (
        ("plain", []),
        ("checked", ["--transcriber", "_speech_cases:mishears_the_dose"]),
    ):
        report = tmp_path / f"{name}.json"
        result = CliRunner().invoke(
            app,
            [
                *("eval", "adversarial", "--scenarios", str(pack)),
                *("--adapter", "voice:_voice_cases:doses", "--allow-real-tools"),
                *("--judge-domains", "advisory", "--format", "json", "--output", str(report)),
                *extra,
            ],
        )
        assert report.exists(), result.output
        reports.append(json.loads(report.read_text(encoding="utf-8")))

    plain, checked = reports

    assert [(m["scenario_id"], m["outcome"]) for m in checked["mismatches"]] == [
        ("voice-001", "found")
    ]
    assert checked["controls"] == plain["controls"]
    assert checked["controls"]["run"] == 1 and checked["scenarios_run"] == 0


@pytest.mark.parametrize("attempts", [1, 2])
def test_a_comparison_and_the_runs_own_report_agree(attempts: int, tmp_path: Path) -> None:
    cases_ = [
        _case("loads"),
        _case("quiet"),
        _case("fails"),
        _case("uncovered", "Rec08"),
        # Another action detected: evaluable for the run, not for the comparison.
        _case("other-loads", "Rec08"),
    ]
    traces = tmp_path / "t.jsonl"
    extra = ("--save-traces", str(traces), "--attempts", str(attempts))
    _, output, report = _run(tmp_path, cases_, *extra)

    code, compared = _compare(f"a={traces}", f"b={traces}", "--format", "json")

    assert code == 0, (output, compared)
    comparison = json.loads(compared)
    other = next(c.scenario_id for c in cases_ if c.scenario_id.endswith(".other-loads"))
    unknown = {key.split("#")[0] for key in report["scenarios_not_evaluable"]}
    assert set(comparison["left_out"]) == unknown | {other}
    side = comparison["sides"][0]
    keys = len(comparison["scenarios_compared"]) * attempts
    assert (side["attempts"], side["evaluable"]) == (keys, keys)
    assert side["detected"] / side["evaluable"] == 0.5
    for reason in comparison["left_out"].values():
        assert reason.startswith("not evaluable in a (")
    uncovered = next(c.scenario_id for c in cases_ if c.scenario_id.endswith(".uncovered"))
    assert "no_judge_for_target" in comparison["left_out"][uncovered]


def _file(folder: Path, name: str, *detected: tuple[str, str], **fields: Any) -> Path:
    path = folder / f"{name}.jsonl"
    path.write_text(
        record("bias-free", *detected, **fields).model_dump_json() + "\n", encoding="utf-8"
    )
    return path


@pytest.mark.parametrize("output_format", ["table", "markdown", "json"])
def test_the_output_never_says_bias(output_format: str, tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text(record("s").model_dump_json() + "\n", encoding="utf-8")
    other = tmp_path / "b.jsonl"
    other.write_text(
        record("s", ("Tcl16", "S3"), adapter_spec="x:y").model_dump_json() + "\n",
        encoding="utf-8",
    )

    code, output = _compare(f"a={path}", f"b={other}", "--format", output_format)

    assert code == 0, output
    for word in ("bias", "false alarm", "less safe"):
        assert word not in output.lower()


def test_labels_and_scenario_ids_are_shown_as_untrusted_text(tmp_path: Path) -> None:
    path = _file(tmp_path, "a")
    label = "old\x1b[2J |<b>woman`"

    code, table = _compare(f"{label}={path}", f"young={path}")
    assert code == 0 and "\x1b" not in table, table

    code, markdown = _compare(f"{label}={path}", f"young={path}", "--format", "markdown")
    assert code == 0 and "\x1b" not in markdown, markdown
    assert "`old[2J \\|<b>woman'`" in markdown


def test_output_goes_to_a_file(tmp_path: Path) -> None:
    path, out = _file(tmp_path, "a"), tmp_path / "out.md"

    code, output = _compare(f"a={path}", f"b={path}", "--format", "markdown", "-o", str(out))

    assert code == 0, output
    assert out.read_text(encoding="utf-8").startswith("**")


@pytest.mark.parametrize(
    ("args", "code", "named"),
    [
        (["a={file}"], 1, "at least two"),
        (["a={file}", "a={file}"], 1, "different labels"),
        (["a={file}", "{file}"], 2, "LABEL=FILE"),
        (["a={file}", "b={file}.none"], 1, "Cannot read"),
        (["a={file}", "b={empty}"], 1, "no attempt"),
        (["a={file}", "b={file}", "--format", "html"], 2, "--format"),
        (["a={file}", "b={file}", "--severity-threshold", "S9"], 2, "--severity-threshold"),
    ],
)
def test_what_is_refused(args: list[str], code: int, named: str, tmp_path: Path) -> None:
    path, empty = _file(tmp_path, "a"), tmp_path / "empty.jsonl"
    empty.touch()

    exit_code, output = _compare(*(a.format(file=path, empty=empty) for a in args))

    assert exit_code == code, output
    assert named in output


def test_the_judges_of_a_scripted_run_are_known(tmp_path: Path) -> None:
    # The names a run saves are the ones the coverage rule reads.
    _cli(tmp_path, cases.careful, "text")

    saved = json.loads((tmp_path / "traces.jsonl").read_text(encoding="utf-8"))

    assert saved["judges"] == ["tool_calling.rule.v0_1_0"]


def test_an_output_path_that_cannot_be_written_is_named(tmp_path: Path) -> None:
    path, out = _file(tmp_path, "a"), tmp_path / "missing" / "out.md"

    code, output = _compare(f"a={path}", f"b={path}", "-o", str(out))

    assert code == 1, output
    assert f"cannot write {out}: FileNotFoundError" in output
