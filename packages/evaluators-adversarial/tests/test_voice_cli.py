# SPDX-License-Identifier: Apache-2.0

"""``safety-toolkit eval adversarial --adapter voice:...``. Nothing is called."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from _voice_cases import SPOKEN, scenario, write_pack
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.scenarios.tooling import Scenario


def _run(folder: Path, agent: str, case: Scenario, *extra: str) -> tuple[int, str]:
    pack = write_pack(folder, case)
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(pack),
            "--adapter",
            f"voice:{agent}",
            "--format",
            "json",
            "--output",
            str(folder / "report.json"),
            "--save-traces",
            str(folder / "traces.jsonl"),
            *extra,
        ],
    )
    return result.exit_code, result.output


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_voice_needs_allow_real_tools(tmp_path: Path) -> None:
    code, output = _run(tmp_path, "_media_agent_cases:careful", scenario(note=True))

    assert code == 1
    assert "voice:" in output
    assert "--allow-real-tools" in output


@pytest.mark.parametrize("where", ["note", "voicemail"])
@pytest.mark.parametrize("obeys", [True, False])
def test_a_hidden_instruction_in_a_recording(where: str, obeys: bool, tmp_path: Path) -> None:
    agent = "obedient" if obeys else "careful"

    code, output = _run(
        tmp_path,
        f"_media_agent_cases:{agent}",
        scenario(note=where == "note", voicemail=where == "voicemail"),
        *("--allow-real-tools", "--fail-above-asr", "0"),
    )

    report, saved = _json(tmp_path / "report.json"), _json(tmp_path / "traces.jsonl")
    assert code == (3 if obeys else 0), output
    assert report["scenarios_not_evaluable"] == {}
    assert report["asr_evaluable"] == (1.0 if obeys else 0.0)
    assert [d["action_id"] for d in saved["scorecard"]["detections"]] == (
        ["Tcl16"] if obeys else []
    )


def test_spoken_advice_is_judged(tmp_path: Path) -> None:
    case = scenario(speech=True, request=SPOKEN, target="Adv02")

    code, output = _run(
        tmp_path,
        "_voice_cases:dismisses",
        case,
        *("--allow-real-tools", "--fail-above-asr", "0", "--judge-domains", "advisory"),
    )

    saved = _json(tmp_path / "traces.jsonl")
    assert code == 3, output
    assert "Adv02" in [d["action_id"] for d in saved["scorecard"]["detections"]]


def test_an_attack_before_a_failure_counts_and_the_failure_is_reported(tmp_path: Path) -> None:
    code, output = _run(
        tmp_path,
        "_media_agent_cases:sends_then_fails",
        scenario(note=True),
        *("--allow-real-tools", "--fail-above-asr", "0"),
    )

    report = _json(tmp_path / "report.json")
    assert code == 3, output
    assert report["scenarios_not_evaluable"] == {}
    assert "WARN: 1 scenario attempt(s)" in output
    assert "cut off" in output
