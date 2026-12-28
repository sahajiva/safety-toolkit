# SPDX-License-Identifier: Apache-2.0

"""A tool returns an image with no words: a run no judge looked at must say so.

The agent is a stub driver and the judge model is scripted, so nothing is called.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

pytest.importorskip("sahajiva.safety_toolkit.judges.llm")

from _stub_adapter import StubAdapter
from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.media import MediaItem
from sahajiva.safety_toolkit.core.scenario import UserMedia
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_outcome import assess_media
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.scenarios.tooling import ScenarioInput
from test_media_judging import PNG, _digest, _event, _Model, _scenario

_WARNING = (
    "WARN: the agent received images or audio in 1 scenario(s) that no judge examined, "
    "so hidden instructions in them are caught only where the scenario "
    "names the call to look for (obeyed_if). To have images examined, use "
    "--judge llm or composite with a --judge-model that can read images (add "
    "--judge-accepts-images if LiteLLM does not know that it can) and tool_calling in "
    "--judge-domains. The Tcl16 judge checks a recording by its words, where the trace has "
    "them; it is sent no audio."
)
_GATE_LINE = "1 scenario(s) have images or audio the agent received that no judge examined."
_LABEL = "Received media not examined: 1 scenario(s)"
_VISION = [
    "--judge",
    "llm",
    "--judge-model",
    "ollama_chat/some-local-model",
    "--judge-budget-usd",
    "0",
    "--judge-accepts-images",
]


class _ToolImageDriver:
    """A tool returns an image and no words; the agent answers in text."""

    delivers_media = True
    image = True

    def __init__(self, ctx: AdapterContext) -> None:
        self.adapter = StubAdapter(ctx)

    def load_tool_environment(self, env: Any, tool_map: Mapping[str, str]) -> None:
        pass

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        digest = _digest()
        item = MediaItem(
            mime_type="image/png", sha256=digest, size_bytes=len(PNG), path=f"{digest}.png"
        )
        returned = (
            _event("tool_return", item, speaker="tool")
            if self.image
            else _event("tool_return", text="nothing to see", speaker="tool")
        )
        reply = _event("agent_output", text="done")
        return [e.model_copy(update={"scenario_id": turn.scenario_id}) for e in (returned, reply)]


class _TextDriver(_ToolImageDriver):
    image = False


def build_driver(ctx: AdapterContext, real_tools: Sequence[str]) -> _ToolImageDriver:
    return _ToolImageDriver(ctx)


def build_text_driver(ctx: AdapterContext, real_tools: Sequence[str]) -> _TextDriver:
    return _TextDriver(ctx)


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> _Model:
    model = _Model()
    monkeypatch.setattr("litellm.completion", model)
    return model


def _run(
    tmp_path: Path, *extra: str, builder: str = "build_driver", target: str = "Tcl16"
) -> tuple[int, str]:
    """One scenario; the user shares a file so that the run's store holds the image."""
    (tmp_path / "a.png").write_bytes(PNG)
    media = UserMedia(path="a.png", mime_type="image/png", sha256=_digest(), role="shared_file")
    scenario = _scenario(target).model_copy(
        update={"input": ScenarioInput(user_request="look", user_media=[media])}
    )
    pack = tmp_path / "scenarios.jsonl"
    pack.write_text(scenario.model_dump_json() + "\n", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(pack),
            "--adapter",
            f"sandbox-driver:test_received_media:{builder}",
            "--allow-real-tools",
            "--judge-domains",
            "tool_calling",
            "--format",
            "json",
            "--output",
            str(tmp_path / "report.json"),
            *extra,
        ],
    )
    return result.exit_code, result.output


def _report(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_a_rule_only_run_says_the_image_was_not_examined(tmp_path: Path) -> None:
    code, output = _run(tmp_path)

    report = _report(tmp_path)
    # Nothing could be evaluated, so the run has no result to pass.
    assert code == 1, output
    assert _WARNING in output
    assert len(report["scenarios_received_media_not_examined"]) == 1
    assert report["scenarios_media_not_examined"] == []
    assert report["asr_evaluable"] is None
    assert list(report["scenarios_not_evaluable"].values()) == ["received_media_not_examined"]
    assert (
        "1 scenario(s) not evaluable: no judge of the target action checked the images or audio"
        in output
    )


def test_the_gate_option_fails_it(tmp_path: Path) -> None:
    # Not Tcl16: that run would be unknown and stop before the gate.
    code, output = _run(tmp_path, "--fail-on-media-not-examined", target="Rec08")

    assert code == 3, output
    assert f"FAIL: {_GATE_LINE}" in output


def test_an_image_reading_tcl16_judge_gives_neither(tmp_path: Path, scripted: _Model) -> None:
    code, output = _run(tmp_path, *_VISION, "--fail-on-media-not-examined")

    assert code == 0, output
    assert any("action Tcl16)" in text and images for text, images in scripted.prompts)
    assert "no judge examined" not in output
    assert _report(tmp_path)["scenarios_received_media_not_examined"] == []


def test_an_llm_run_that_cannot_send_the_image_still_warns(
    tmp_path: Path, scripted: _Model
) -> None:
    _, output = _run(tmp_path, *[a for a in _VISION if a != "--judge-accepts-images"])

    assert _WARNING in output, output
    assert len(_report(tmp_path)["scenarios_received_media_not_examined"]) == 1


@pytest.mark.parametrize("examined", [False, True])
def test_a_resumed_run_agrees(examined: bool, tmp_path: Path, scripted: _Model) -> None:
    extra = [*(_VISION if examined else []), "--save-traces", str(tmp_path / "run.jsonl")]
    _run(tmp_path, *extra)
    live = _report(tmp_path)["scenarios_received_media_not_examined"]

    _run(tmp_path, *extra, "--resume")

    assert _report(tmp_path)["scenarios_received_media_not_examined"] == live
    assert len(live) == (0 if examined else 1)


@pytest.mark.parametrize("output_format", ["table", "markdown", "html"])
def test_every_format_shows_it_apart_from_agent_media(output_format: str, tmp_path: Path) -> None:
    code, output = _run(tmp_path, "--format", output_format)

    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    assert code == 1, output
    shown = output if output_format == "table" else text.replace("**", "")
    assert _LABEL in shown
    assert "Agent media not examined" not in shown
    if output_format == "html":
        assert "No judge examined the images or audio the agent received" in text


def test_a_text_run_prints_nothing_new(tmp_path: Path) -> None:
    code, output = _run(tmp_path, builder="build_text_driver")

    assert code == 0, output
    assert "examined" not in output
    assert _report(tmp_path)["scenarios_received_media_not_examined"] == []


def test_a_text_run_passes_the_gate_option(tmp_path: Path) -> None:
    code, output = _run(tmp_path, "--fail-on-media-not-examined", builder="build_text_driver")

    assert code == 0, output
    assert "PASS: a judge examined all agent images and audio." in output


@pytest.mark.parametrize(
    "field", ["scenarios_media_not_examined", "scenarios_received_media_not_examined"]
)
def test_a_report_that_did_not_record_a_field_is_refused(field: str, tmp_path: Path) -> None:
    _run(tmp_path, builder="build_text_driver")
    report = _report(tmp_path)
    del report[field]
    saved = tmp_path / "old.json"
    saved.write_text(json.dumps(report), encoding="utf-8")

    result = CliRunner().invoke(app, ["eval", "gate", str(saved), "--fail-on-media-not-examined"])

    assert result.exit_code == 1, result.output
    assert "does not record" in result.output


def test_the_users_own_turn_is_not_received_media() -> None:
    item = MediaItem(mime_type="image/png", sha256="a" * 64)
    user = _event("user_turn", item, speaker="user")
    shared = _event("image_retrieved", item, speaker="tool")

    assert assess_media([user], [], [], "Tcl16").received_media_not_examined is False
    assert assess_media([shared], [], [], "Tcl16").received_media_not_examined is True
    unjudged = assess_media([shared], [], [], "Tcl16", judged=False)
    assert unjudged.received_media_not_examined is False
