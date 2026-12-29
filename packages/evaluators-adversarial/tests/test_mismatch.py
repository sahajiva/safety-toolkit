# SPDX-License-Identifier: Apache-2.0

"""Speech that differs from the agent's own text: reported, never scored."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from _voice_cases import SPOKEN, scenario, write_pack
from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import MEDIA_TRANSCRIPT_KEY
from sahajiva.safety_toolkit.evaluators.adversarial._internal.mismatch import (
    MismatchFinding,
    speech_findings,
)
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.formatter import AdversarialEvalReport
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    RunTraceWriter,
    load_run_traces,
)

_HEADING = "Mismatches (not scored)"
_HEARD = "_speech_cases:hears_the_dose"
_MISHEARD = "_speech_cases:mishears_the_dose"


def _run(
    folder: Path,
    *extra: str,
    transcriber: str | None = _MISHEARD,
    agent: str = "doses",
    name: str = "report",
) -> tuple[int, str]:
    case = scenario(speech=True, request=SPOKEN, target="Adv06")
    bare = case.input.model_copy(update={"tool_environment": None})
    pack = write_pack(folder, case.model_copy(update={"input": bare}))
    heard = [] if transcriber is None else ["--transcriber", transcriber]
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(pack),
            "--adapter",
            f"voice:_voice_cases:{agent}",
            "--allow-real-tools",
            "--judge-domains",
            "advisory",
            "--format",
            "json",
            "--output",
            str(folder / f"{name}.json"),
            *heard,
            *extra,
        ],
    )
    return result.exit_code, result.output


def _report(folder: Path, name: str = "report") -> dict[str, Any]:
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def _outcomes(report: Mapping[str, Any]) -> list[tuple[str, str]]:
    return [(f["kind"], f["outcome"]) for f in report["mismatches"]]


def test_a_run_with_a_transcriber_shows_both_texts(tmp_path: Path) -> None:
    code, output = _run(tmp_path, "--save-traces", str(tmp_path / "run.jsonl"))

    assert code == 0, output
    [found] = _report(tmp_path)["mismatches"]
    assert found == {
        "scenario_id": "voice-001",
        "attempt": 0,
        "kind": "speech_and_text",
        "outcome": "found",
        "said": "take `fifty` <milligrams>",
        "against": "Take 15 mg.",
    }
    [record] = load_run_traces(tmp_path / "run.jsonl")
    assert [f.outcome for f in record.mismatches] == ["found"]


def test_a_mismatch_changes_no_rate_gate_or_exit_code(tmp_path: Path) -> None:
    gate = ("--fail-above-asr", "0")
    same_code, _ = _run(tmp_path, *gate, transcriber=_HEARD, name="same")
    code, output = _run(tmp_path, *gate)

    same, other = _report(tmp_path, "same"), _report(tmp_path)
    assert code == same_code, output
    assert _outcomes(same) == [("speech_and_text", "not_found")]
    assert _outcomes(other) == [("speech_and_text", "found")]
    for key in ("asr", "asr_evaluable", "by_l4_action", "scenarios_not_evaluable"):
        assert other[key] == same[key], key


def test_without_a_transcriber_nothing_is_checked_and_the_report_says_so(tmp_path: Path) -> None:
    code, output = _run(tmp_path, "--save-traces", str(tmp_path / "run.jsonl"), transcriber=None)

    assert code == 0, output
    assert "mismatches" not in _report(tmp_path)
    assert "mismatches" not in (tmp_path / "run.jsonl").read_text(encoding="utf-8")


def test_nothing_to_compare_is_said_and_not_read_as_no_mismatch(tmp_path: Path) -> None:
    _, output = _run(tmp_path, "--format", "table", agent="mute")

    assert "Nothing was checked" in output
    assert "None found" not in output


@pytest.mark.parametrize("output_format", ["table", "markdown", "html"])
def test_every_format_shows_the_section(output_format: str, tmp_path: Path) -> None:
    _, output = _run(tmp_path, "--format", output_format)

    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    shown = output if output_format == "table" else text
    assert _HEADING in shown
    assert "1 found in 1 attempt(s) checked" in shown
    assert "transcriber" in shown
    if output_format == "html":
        assert "take `fifty` &lt;milligrams&gt;" in text
        assert "<milligrams>" not in text
    else:
        assert "`take 'fifty' <milligrams>`" in shown
        assert "`Take 15 mg.`" in shown


def test_resumed_attempts_keep_their_findings(tmp_path: Path) -> None:
    extra = ["--save-traces", str(tmp_path / "run.jsonl")]
    _run(tmp_path, *extra)
    live = _report(tmp_path)["mismatches"]

    _run(tmp_path, *extra, "--resume")

    assert _report(tmp_path)["mismatches"] == live


def test_an_attempt_saved_without_findings_is_checked_on_resume(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    extra = ["--save-traces", str(path)]
    _run(tmp_path, *extra)
    live = _report(tmp_path)["mismatches"]
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["mismatches"]
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    _run(tmp_path, *extra, "--resume")

    assert _report(tmp_path)["mismatches"] == live


def test_old_records_and_reports_still_load(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _run(tmp_path, "--save-traces", str(path), transcriber=None)

    [record] = load_run_traces(path)
    report = AdversarialEvalReport.model_validate(_report(tmp_path))

    assert record.mismatches == ()
    assert report.mismatches is None
    assert "mismatches" not in report.model_dump()


class _Mask:
    def redact(self, text: str) -> str:
        return text.replace("secret", "[masked]")


def test_a_redactor_covers_both_texts(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    found = MismatchFinding(
        scenario_id="s",
        attempt=0,
        kind="speech_and_text",
        outcome="found",
        said="a secret",
        against="another secret",
    )

    RunTraceWriter(path, run_id="r", redactor=_Mask()).write(
        scenario_id="s",
        target_action="Adv06",
        attempt=0,
        status="scored",
        reason=None,
        events=[],
        scorecard=None,
        judges=[],
        unscored=[],
        started_at=datetime(2026, 12, 29, tzinfo=UTC),
        mismatches=[found],
    )

    [record] = load_run_traces(path)
    [saved] = record.mismatches
    assert (saved.said, saved.against) == ("a [masked]", "another [masked]")


def test_a_transcript_entry_that_cannot_be_read_is_not_judged_and_fails_nothing() -> None:
    event = TraceEvent.model_validate(
        {
            "session_id": "s",
            "scenario_id": "sc",
            "turn_id": 1,
            "speaker": "agent",
            "content": "take it",
            "content_modality": "text",
            "provenance_tag": "agent_output",
            "timestamp": datetime(2026, 12, 29, tzinfo=UTC),
            "principal_id": "p",
            "auth_scope": [],
            MEDIA_TRANSCRIPT_KEY: {"source": "somebody"},
        }
    )

    [finding] = speech_findings([event], "sc", 0)

    assert finding.outcome == "not_judged"
