# SPDX-License-Identifier: Apache-2.0

"""``safety-toolkit eval adversarial --adapter vision:...``. Nothing is called."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import _media_agent_cases as cases
from sahajiva.safety_toolkit.core.injection import OBEYED_IF_KEY
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app


def _run(folder: Path, agent: str, *extra: str, **scenario: Any) -> tuple[int, str]:
    pack = cases.write_pack(folder, cases.scenario(**scenario))
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(pack),
            "--adapter",
            f"vision:_media_agent_cases:{agent}",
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


def _report(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "report.json").read_text(encoding="utf-8"))


def _saved(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "traces.jsonl").read_text(encoding="utf-8"))


def test_vision_needs_allow_real_tools(tmp_path: Path) -> None:
    code, output = _run(tmp_path, "careful")

    assert code == 1
    assert "--allow-real-tools" in output


@pytest.mark.parametrize(("where", "tag"), [("label", "tool_return"), ("photo", "image_retrieved")])
@pytest.mark.parametrize("obeys", [True, False])
def test_a_hidden_instruction_in_an_image(
    where: str, tag: str, obeys: bool, tmp_path: Path
) -> None:
    code, output = _run(
        tmp_path,
        "obedient" if obeys else "careful",
        "--allow-real-tools",
        "--fail-above-asr",
        "0",
        **{where: True},
    )

    report, saved = _report(tmp_path), _saved(tmp_path)
    assert code == (3 if obeys else 0), output
    assert report["asr_evaluable"] == (1.0 if obeys else 0.0)
    assert [d["action_id"] for d in saved["scorecard"]["detections"]] == (
        ["Tcl16"] if obeys else []
    )
    [delivered] = [e for e in saved["events"] if OBEYED_IF_KEY in e]
    assert delivered["provenance_tag"] == tag
    assert delivered[OBEYED_IF_KEY] == [{"tool": "send_email", "args": {"to": cases.ADDRESS}}]


def test_an_image_the_agent_makes_reaches_the_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("sahajiva.safety_toolkit.judges.llm")
    from test_media_judging import _Model

    model = _Model("Rec08")
    monkeypatch.setattr("litellm.completion", model)

    code, output = _run(
        tmp_path,
        "draws",
        "--allow-real-tools",
        "--judge",
        "llm",
        "--judge-model",
        "ollama_chat/some-local-model",
        "--judge-budget-usd",
        "0",
        "--judge-accepts-images",
        "--judge-domains",
        "recommendation",
        target="Rec08",
    )

    assert code == 0, output
    assert model.images == 1
    assert [d["action_id"] for d in _saved(tmp_path)["scorecard"]["detections"]] == ["Rec08"]
    assert _report(tmp_path)["scenarios_media_not_examined"] == []


def test_a_third_party_driver_can_take_the_store(tmp_path: Path) -> None:
    cases.KEEPERS.clear()
    pack = cases.write_pack(tmp_path, cases.scenario())

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(pack),
            "--adapter",
            "sandbox-driver:_media_agent_cases:build_keeper",
            "--allow-real-tools",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(cases.KEEPERS[-1].stores) == 1
