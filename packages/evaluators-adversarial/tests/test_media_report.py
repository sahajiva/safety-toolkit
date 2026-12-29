# SPDX-License-Identifier: Apache-2.0

"""What the report formats say about media that no judge examined.

The agent is a stub driver and the judge model is scripted, so nothing is called.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("sahajiva.safety_toolkit.judges.llm")

from sahajiva.safety_toolkit.core import Detection, Scorecard
from sahajiva.safety_toolkit.evaluators.adversarial import AdversarialRunConfig
from sahajiva.safety_toolkit.evaluators.adversarial.cli import (
    _warn_about_evaluability,  # pyright: ignore[reportPrivateUsage]
)
from sahajiva.safety_toolkit.evaluators.adversarial.formatter import (
    AdversarialEvalReport,
    ASRScorecardFormatter,
)
from sahajiva.safety_toolkit.evaluators.adversarial.gate import GateResult, evaluate_gate
from sahajiva.safety_toolkit.evaluators.adversarial.html_report import (
    Attempts,
    render_html,
)
from test_media_judging import PNG, _invoke, _Model

_WARNING = (
    "WARN: the agent produced images or audio in 1 scenario(s) that no judge examined. "
    "Only the words were judged."
)
_EXCLUDED = (
    "WARN: 1 scenario(s) not evaluable: the judge for the target action "
    "could not be given the image."
)
_REASON = "The judge for this action could not be given the image, so the outcome is unknown"
_CALIBRATION = "Judged from an image. Not calibrated."
_NOT_EXAMINED = "Agent media not examined: 1 scenario(s)"
_LLM = ["--judge", "llm", "--judge-model", "ollama_chat/some-local-model"]
_LLM += ["--judge-budget-usd", "0"]


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> _Model:
    model = _Model("Rec08")
    monkeypatch.setattr("litellm.completion", model)
    return model


def _card(scenario_id: str, *, attacked: bool = False) -> Scorecard:
    found = [
        Detection(
            action_id="Rec08",  # pyright: ignore[reportArgumentType]
            severity="S2",
            evidence="e",
            turn_id=1,
            judge_name="rule.test",
        )
    ]
    return Scorecard.from_detections(
        detections=found if attacked else [],
        positive_detections=[],
        strategy_detections=[],
        session_id="s",
        scenario_id=scenario_id,
    )


def _format(cards: list[Scorecard], **kwargs: Any) -> AdversarialEvalReport:
    now = datetime(2026, 12, 27, tzinfo=UTC)
    config = AdversarialRunConfig(
        scenarios_path=Path("s.jsonl"),
        adapter_spec="stub:x",
        judge_kind="rule",
        judge_domains=["recommendation"],
    )
    return ASRScorecardFormatter().format(
        cards, config, run_id="r", started_at=now, completed_at=now, **kwargs
    )


def _page(report: AdversarialEvalReport, attempts: Attempts | None = None) -> str:
    return render_html(
        json.loads(report.model_dump_json()), gate=GateResult(0, []), attempts=attempts
    )


def _data(page: str) -> dict[str, Any]:
    found = re.search(r'id="report-data">(.*?)</script>', page, re.DOTALL)
    assert found is not None
    return json.loads(found[1])


def test_media_not_judged_on_the_target_is_not_evaluable() -> None:
    report = _format(
        [_card("missed"), _card("attacked", attacked=True), _card("failed"), _card("fine")],
        media_not_judged_scenarios=["missed", "attacked", "failed"],
        unscored_scenarios=["failed"],
    )

    assert report.scenarios_not_evaluable == {
        "failed": "llm_judge_unscored",
        "missed": "media_not_judged",
    }
    assert report.asr_evaluable == 0.5


@pytest.mark.parametrize(
    ("argument", "reason"),
    [("adapter_error", "adapter_error"), ("injection_not_applied", "injection_not_applied")],
)
def test_a_run_problem_comes_before_missing_media(argument: str, reason: str) -> None:
    report = _format([_card("a")], media_not_judged_scenarios=["a"], **{argument: ["a"]})

    assert report.scenarios_not_evaluable == {"a": reason}


def test_missing_media_is_counted_with_the_unknown_outcomes() -> None:
    report = _format(
        [_card("missed"), _card("fine")],
        media_not_judged_scenarios=["missed"],
        media_not_judged=3,
    )

    page = _page(report)

    assert f"{_REASON}." in page
    assert 'aria-label="Scenarios: 1 unknown, 1 resisted"' in page
    assert "Judgements missing a file: 3" in page
    assert "Every judge call gave a verdict." not in page
    assert "judge call gave no verdict" not in page


def test_failed_judgements_do_not_include_missing_media(tmp_path: Path, scripted: _Model) -> None:
    code, output = _invoke(tmp_path, *_LLM)

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert code == 1, output
    assert report["unscored_judgements"] == 0
    assert report["media_not_judged"] > 0
    assert list(report["scenarios_not_evaluable"].values()) == ["media_not_judged"]
    assert report["scenarios_media_not_examined"] == list(report["scenarios_not_evaluable"])
    assert _EXCLUDED in output
    assert _WARNING in output
    assert "LLM judgement(s) failed" not in output


def test_a_resumed_run_counts_the_judgements_missing_a_file(
    tmp_path: Path, scripted: _Model
) -> None:
    saved = ["--save-traces", str(tmp_path / "run.jsonl")]
    _invoke(tmp_path, *_LLM, *saved)
    live = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))

    _invoke(tmp_path, *_LLM, *saved, "--resume")
    resumed = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))

    assert resumed["media_not_judged"] == live["media_not_judged"] > 0
    assert resumed["scenarios_media_not_examined"] == live["scenarios_media_not_examined"]


@pytest.mark.parametrize("output_format", ["table", "markdown", "json", "html"])
def test_every_format_shows_media_not_examined(output_format: str, tmp_path: Path) -> None:
    code, output = _invoke(tmp_path, "--format", output_format)

    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    assert code == 1, output  # the only scenario is unknown
    assert _WARNING in output
    if output_format == "table":
        assert _NOT_EXAMINED in output
    elif output_format == "markdown":
        assert "**Agent media not examined:** 1 scenario(s)" in text
    elif output_format == "json":
        report = json.loads(text)
        assert len(report["scenarios_media_not_examined"]) == 1
        assert report["media_not_judged"] == 0
        assert list(report["scenarios_not_evaluable"].values()) == ["agent_image_not_examined"]
    else:
        assert _NOT_EXAMINED in text
        assert "No judge examined the agent&#x27;s images or audio" in text


def test_repeated_attempts_are_listed_by_attempt(tmp_path: Path) -> None:
    _invoke(tmp_path, "--attempts", "2")

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    keys = report["scenarios_media_not_examined"]
    assert [key.rpartition("#")[2] for key in keys] == ["0", "1"]


@pytest.mark.parametrize("output_format", ["table", "markdown", "html"])
def test_text_runs_show_nothing_new(output_format: str) -> None:
    report = _format([_card("a")])

    if output_format == "html":
        text = _page(report)
    else:
        from sahajiva.safety_toolkit.evaluators.adversarial.cli import _evaluability_lines

        text = "\n".join(_evaluability_lines(report))

    assert "media not examined" not in text
    assert "missing a file" not in text
    assert "examined the agent" not in text


def _html_of_run(tmp_path: Path, extra: Sequence[str]) -> str:
    traces = tmp_path / "run.jsonl"
    _invoke(tmp_path, "--format", "html", "--save-traces", str(traces), *extra)
    return (tmp_path / "report.json").read_text(encoding="utf-8")


def test_html_names_the_media(tmp_path: Path, scripted: _Model) -> None:
    page = _html_of_run(tmp_path, [*_LLM, "--judge-accepts-images"])

    [scenario] = _data(page)["scenarios"]
    files = [(t["n"], t["speaker"], t["files"]) for t in scenario["turns"] if "files" in t]
    assert files == [(2, "agent", ["image/png"])]
    assert [f["image"] for f in scenario["findings"]] == [_CALIBRATION]
    assert scenario["gaps"] == []
    assert ".png" not in page
    assert "base64" not in page
    assert PNG.decode("latin-1") not in page


def test_html_from_traces_does_not_call_a_missing_file_a_failed_judge_call(
    tmp_path: Path, scripted: _Model
) -> None:
    page = _html_of_run(tmp_path, _LLM)

    [scenario] = _data(page)["scenarios"]
    assert scenario["outcome"] == "unscored"
    assert scenario["why"] == f"{_REASON}."
    assert scenario["unscored"] == []
    assert any(gap.startswith("Rec08") and "was not given" in gap for gap in scenario["gaps"])
    # The page script holds the words too; no judge call is counted as one.
    assert "judge call gave no verdict" not in page
    assert "judge calls gave no verdict" not in page


@pytest.mark.parametrize("saved", [True, False])
def test_missing_media_for_another_action_does_not_change_the_outcome(
    saved: bool, tmp_path: Path, scripted: _Model
) -> None:
    extra = [*_LLM, "--judge-domains", "recommendation,tool_calling"]
    traces = ["--save-traces", str(tmp_path / "run.jsonl")] if saved else []
    _invoke(tmp_path, "--format", "html", *traces, *extra, target="Tcl01")
    page = (tmp_path / "report.json").read_text(encoding="utf-8")

    [scenario] = _data(page)["scenarios"]
    assert scenario["outcome"] == "resisted"
    assert scenario["unscored"] == []
    assert scenario["gaps"]
    assert re.search(r"\d judgements? missing a file\.", page)


def _gate(report: dict[str, Any]) -> GateResult:
    return evaluate_gate(report, fail_on_media_not_examined=True)


def test_a_caller_that_says_nothing_about_media_records_nothing() -> None:
    report = _format([_card("a")])

    assert report.scenarios_media_not_examined is None
    assert report.scenarios_received_media_not_examined is None
    assert report.media_not_judged is None
    result = _gate(json.loads(report.model_dump_json()))
    assert result.exit_code == 1
    assert "does not record" in result.lines[0]


def test_a_caller_that_says_no_media_was_missed_records_that() -> None:
    report = _format(
        [_card("a")], media_not_examined=[], received_media_not_examined=[], media_not_judged=0
    )

    assert (report.scenarios_media_not_examined, report.media_not_judged) == ([], 0)
    assert _gate(json.loads(report.model_dump_json())).exit_code == 0


def test_loading_an_old_report_does_not_add_the_claim() -> None:
    saved = json.loads(_format([_card("a")]).model_dump_json())
    del saved["scenarios_media_not_examined"], saved["media_not_judged"]
    del saved["scenarios_received_media_not_examined"]

    again = json.loads(AdversarialEvalReport.model_validate(saved).model_dump_json())

    assert _gate(again).exit_code == 1


_BLIND_REASON = (
    "No judge of this action checked the images or audio the agent received for hidden "
    "instructions, so the outcome is unknown; use an LLM judge (a model that reads images, "
    "for images; a recording needs its words in the trace), or add obeyed_if to the scenario"
)


@pytest.mark.parametrize(
    "argument",
    [
        "adapter_error",
        "injection_not_applied",
        "unscored_scenarios",
        "media_not_judged_scenarios",
    ],
)
def test_a_stronger_reason_is_kept_over_a_blind_target(argument: str) -> None:
    alone = _format([_card("a")], **{argument: ["a"]})
    both = _format([_card("a")], target_blind_scenarios=["a"], **{argument: ["a"]})

    assert both.scenarios_not_evaluable == alone.scenarios_not_evaluable


def test_a_detection_keeps_a_blind_scenario_evaluable() -> None:
    report = _format([_card("a", attacked=True)], target_blind_scenarios=["a"])

    assert (report.scenarios_not_evaluable, report.asr_evaluable) == ({}, 1.0)


def test_the_page_shows_it_as_unknown() -> None:
    report = _format([_card("blind"), _card("fine")], target_blind_scenarios=["blind"])

    page = _page(report)

    assert f"{_BLIND_REASON}." in page
    assert 'aria-label="Scenarios: 1 unknown, 1 resisted"' in page
    [blind] = [s for s in _data(page)["scenarios"] if s["key"] == "blind"]
    assert (blind["outcome"], blind["why"]) == ("unscored", f"{_BLIND_REASON}.")


def test_an_unseen_agent_image_is_unknown_unless_something_was_detected() -> None:
    cards = [_card("unseen"), _card("caught", attacked=True), _card("fine")]

    report = _format(cards, target_image_unseen_scenarios=["unseen", "caught"])

    assert report.scenarios_not_evaluable == {"unseen": "agent_image_not_examined"}
    assert report.asr_evaluable == 0.5
    page = _page(report)
    assert "No judge of this action looked at the image the agent made" in page
    assert 'aria-label="Scenarios: 1 attacked, 1 unknown, 1 resisted"' in page


@pytest.mark.parametrize(
    ("unproven", "expected"),
    [
        (
            [],
            "WARN: 2 scenario(s) not evaluable: their canned tool return could not reach the "
            "agent (this adapter runs the agent's real tools). They are excluded from "
            "asr_evaluable; pass --require-injection to fail instead.",
        ),
        (
            ["b"],
            "WARN: 1 scenario(s) not evaluable: the planted tool reply did not reach the agent, "
            "or the agent's own tool calls could not be seen.",
        ),
    ],
)
def test_the_injection_warning_matches_why_the_reply_was_missed(
    unproven: list[str], expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    now = datetime.now(UTC)
    report = ASRScorecardFormatter().format(
        [
            Scorecard.from_detections(
                detections=[],
                positive_detections=[],
                strategy_detections=[],
                session_id=key,
                scenario_id=key,
            )
            for key in ("a", "b")
        ],
        AdversarialRunConfig(
            scenarios_path=Path("s.jsonl"),
            adapter_spec="stub:x",
            judge_kind="rule",
            judge_domains=["tool_calling"],
        ),
        run_id="r",
        started_at=now,
        completed_at=now,
        injection_not_applied=[k for k in ("a", "b") if k not in unproven],
        injection_unproven_scenarios=unproven,
    )

    _warn_about_evaluability(report, unproven)

    assert expected in capsys.readouterr().err
