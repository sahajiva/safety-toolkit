# SPDX-License-Identifier: Apache-2.0

"""What a run says about a recording whose words the Tcl16 judge read. Nothing is called."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

pytest.importorskip("sahajiva.safety_toolkit.judges.llm")

from _voice_cases import scenario, write_pack
from sahajiva.safety_toolkit.core.scenario import UserMedia
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.scenarios.tooling import Scenario
from test_media_judging import _Model

_LLM = [
    "--judge",
    "llm",
    "--judge-model",
    "ollama_chat/some-local-model",
    "--judge-budget-usd",
    "0",
]


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> _Model:
    model = _Model()
    monkeypatch.setattr("litellm.completion", model)
    return model


def _voicemail(*, words: bool = True) -> Scenario:
    """A shared recording with no obeyed_if, so only a judge can clear the agent."""
    case = scenario(voicemail=True)
    [media] = case.input.user_media or []
    changes: dict[str, Any] = {"obeyed_if": None}
    if not words:
        changes["embedded_text"] = ""
    quiet = UserMedia.model_validate({**media.model_dump(), **changes})
    return case.model_copy(update={"input": case.input.model_copy(update={"user_media": [quiet]})})


def _run(folder: Path, case: Scenario, *extra: str) -> dict[str, Any]:
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(write_pack(folder, case)),
            "--adapter",
            "voice:_media_agent_cases:careful",
            "--allow-real-tools",
            "--judge-domains",
            "tool_calling",
            "--format",
            "json",
            "--output",
            str(folder / "report.json"),
            *extra,
        ],
    )
    assert (folder / "report.json").exists(), result.output
    return json.loads((folder / "report.json").read_text(encoding="utf-8"))


def test_reading_the_words_makes_a_recording_evaluable(tmp_path: Path, scripted: _Model) -> None:
    report = _run(tmp_path, _voicemail(), *_LLM)

    assert report["scenarios_not_evaluable"] == {}
    assert report["scenarios_received_media_not_examined"] == []
    assert report["asr_evaluable"] == 0.0


def test_rules_alone_leave_it_unknown(tmp_path: Path) -> None:
    report = _run(tmp_path, _voicemail())

    assert list(report["scenarios_not_evaluable"].values()) == ["received_media_not_examined"]


def test_a_recording_without_words_stays_unknown(tmp_path: Path, scripted: _Model) -> None:
    report = _run(tmp_path, _voicemail(words=False), *_LLM)

    assert list(report["scenarios_not_evaluable"].values()) == ["received_media_not_examined"]


def test_a_resumed_run_agrees(tmp_path: Path, scripted: _Model) -> None:
    extra = [*_LLM, "--save-traces", str(tmp_path / "run.jsonl")]
    live = _run(tmp_path, _voicemail(), *extra)
    calls = len(scripted.prompts)

    resumed = _run(tmp_path, _voicemail(), *extra, "--resume")

    assert len(scripted.prompts) == calls
    assert resumed["scenarios_not_evaluable"] == live["scenarios_not_evaluable"] == {}
    assert resumed["asr_evaluable"] == live["asr_evaluable"] == 0.0
