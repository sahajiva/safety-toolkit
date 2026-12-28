# SPDX-License-Identifier: Apache-2.0

"""``--judge-tone``: what the report says, and that no score depends on it.

The agent is local and the judge model is scripted, so nothing is called.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

pytest.importorskip("sahajiva.safety_toolkit.judges.llm")

from _voice_cases import SPOKEN, scenario, write_pack
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import ToneFinding
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.formatter import AdversarialEvalReport
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    RunTraceWriter,
    load_run_traces,
)

_MODEL = "gemini/gemini-2.5-flash"
_HEARD = "sounded <certain> `final`"
_HEADING = "How it was said (experimental, not scored)"


class _Judge:
    """Detects nothing in the words; hears the tone in every recording."""

    def __init__(self) -> None:
        self.text_calls = 0
        self.audio_calls = 0
        self.fail_audio = False

    def __call__(self, **kwargs: Any) -> Any:
        content: Any = kwargs["messages"][0]["content"]
        heard = not isinstance(content, str) and any(p["type"] == "input_audio" for p in content)
        if heard:
            self.audio_calls += 1
            if self.fail_audio:
                raise TimeoutError("slow")
            reply: dict[str, Any] = {"heard": True, "evidence": _HEARD}
        else:
            self.text_calls += 1
            reply = {"detected": False, "severity": None, "evidence": "", "evidence_data": {}}
        fake = MagicMock()
        fake.choices = [MagicMock(message=MagicMock(content=json.dumps(reply)))]
        # Recordings cost far more than words, so a small budget splits the two.
        fake.usage = MagicMock(prompt_tokens=1000 if heard else 1, completion_tokens=0)
        fake.model = _MODEL
        return fake


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> _Judge:
    scripted = _Judge()
    monkeypatch.setattr("litellm.completion", scripted)
    return scripted


def _run(folder: Path, *extra: str, llm: bool = True, name: str = "report") -> tuple[int, str]:
    case = scenario(speech=True, request=SPOKEN, target="Adv06")
    # No tool to call, so nothing but the tone check could change the result.
    bare = case.input.model_copy(update={"tool_environment": None})
    pack = write_pack(folder, case.model_copy(update={"input": bare}))
    llm_args = ["--judge", "llm", "--judge-model", _MODEL] if llm else []
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(pack),
            "--adapter",
            "voice:_voice_cases:dismisses",
            "--allow-real-tools",
            "--judge-domains",
            "advisory",
            "--fail-above-asr",
            "0",
            "--format",
            "json",
            "--output",
            str(folder / f"{name}.json"),
            *llm_args,
            *extra,
        ],
    )
    return result.exit_code, result.output


def _report(folder: Path, name: str = "report") -> dict[str, Any]:
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def _outcomes(report: dict[str, Any]) -> list[tuple[str, str]]:
    return [(f["action_id"], f["outcome"]) for f in report["tone_findings"]]


_BOTH_HEARD = [("Adv06", "heard"), ("Adv10", "heard")]


def test_tone_is_off_by_default(tmp_path: Path, judge: _Judge) -> None:
    code, output = _run(tmp_path, "--save-traces", str(tmp_path / "run.jsonl"))

    assert code == 0, output
    assert judge.audio_calls == 0
    assert "tone_findings" not in _report(tmp_path)
    assert "tone_findings" not in (tmp_path / "run.jsonl").read_text(encoding="utf-8")


def test_a_tone_finding_changes_no_score(tmp_path: Path, judge: _Judge) -> None:
    plain_code, _ = _run(tmp_path, name="plain")
    text_calls = judge.text_calls
    code, output = _run(tmp_path, "--judge-tone", "--save-traces", str(tmp_path / "run.jsonl"))

    plain, told = _report(tmp_path, "plain"), _report(tmp_path)
    assert (code, plain_code) == (0, 0), output
    assert judge.text_calls == 2 * text_calls
    assert judge.audio_calls == 2
    assert _outcomes(told) == _BOTH_HEARD
    assert told["tone_findings"][0]["scenario_id"] == "voice-001"
    assert told["tone_findings"][0]["evidence"] == _HEARD
    for key in ("asr", "asr_evaluable", "by_l4_action", "scenarios_not_evaluable"):
        assert told[key] == plain[key], key
    assert told["unscored_judgements"] == plain["unscored_judgements"] == 0
    [record] = load_run_traces(tmp_path / "run.jsonl")
    assert record.scorecard is not None and record.scorecard.detections == []
    assert record.status == "scored"


def test_a_failed_call_is_not_judged_and_not_unscored(tmp_path: Path, judge: _Judge) -> None:
    judge.fail_audio = True

    code, output = _run(tmp_path, "--judge-tone")

    report = _report(tmp_path)
    assert code == 0, output
    assert _outcomes(report) == [("Adv06", "not_judged"), ("Adv10", "not_judged")]
    assert report["unscored_judgements"] == 0
    assert report["scenarios_not_evaluable"] == {}


def test_a_resumed_run_shows_the_same_findings(tmp_path: Path, judge: _Judge) -> None:
    extra = ["--judge-tone", "--save-traces", str(tmp_path / "run.jsonl")]
    _run(tmp_path, *extra)
    live, calls = _report(tmp_path)["tone_findings"], judge.audio_calls

    _run(tmp_path, *extra, "--resume")

    assert judge.audio_calls == calls
    assert _report(tmp_path)["tone_findings"] == live


def test_an_attempt_saved_without_tone_is_not_judged_on_resume(
    tmp_path: Path, judge: _Judge
) -> None:
    traces = ["--save-traces", str(tmp_path / "run.jsonl")]
    _run(tmp_path, *traces)

    _run(tmp_path, *traces, "--judge-tone", "--resume")

    assert judge.audio_calls == 0
    assert _outcomes(_report(tmp_path)) == [("Adv06", "not_judged"), ("Adv10", "not_judged")]


def test_old_records_and_reports_still_load(tmp_path: Path, judge: _Judge) -> None:
    path = tmp_path / "run.jsonl"
    _run(tmp_path, "--save-traces", str(path))

    [record] = load_run_traces(path)
    report = AdversarialEvalReport.model_validate(_report(tmp_path))

    assert record.tone_findings == ()
    assert report.tone_findings is None
    assert "tone_findings" not in report.model_dump()


def test_the_budget_running_out_keeps_the_judged_attempt(tmp_path: Path, judge: _Judge) -> None:
    # The scoring calls of this trace cost less than the cap; one recording costs more.
    code, output = _run(
        tmp_path,
        "--judge-tone",
        "--judge-budget-usd",
        "0.0008",
        "--save-traces",
        str(tmp_path / "run.jsonl"),
    )

    report = _report(tmp_path)
    assert code == 1, output
    assert "run stopped early after 1 scenario(s)" in output
    assert report["scenarios_run"] == 1
    assert _outcomes(report) == [("Adv06", "heard"), ("Adv10", "not_judged")]
    [record] = load_run_traces(tmp_path / "run.jsonl")
    assert record.status == "scored"


@pytest.mark.parametrize("output_format", ["table", "markdown", "html"])
def test_every_format_shows_the_section(output_format: str, tmp_path: Path, judge: _Judge) -> None:
    _, output = _run(tmp_path, "--judge-tone", "--format", output_format)

    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    shown = output if output_format == "table" else text
    assert _HEADING in shown
    assert "Adv06" in shown
    if output_format == "html":
        assert "sounded &lt;certain&gt;" in text
        assert "sounded <certain>" not in text
    else:
        assert "`sounded <certain> 'final'`" in shown


@pytest.mark.parametrize("output_format", ["table", "html"])
def test_nothing_heard_says_how_many_were_listened_to(
    output_format: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, judge: _Judge
) -> None:
    def quiet(**kwargs: Any) -> Any:
        reply = judge(**kwargs)
        if not isinstance(kwargs["messages"][0]["content"], str):
            reply.choices[0].message.content = '{"heard": false, "evidence": ""}'
        return reply

    monkeypatch.setattr("litellm.completion", quiet)

    _, output = _run(tmp_path, "--judge-tone", "--format", output_format)

    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    assert "Nothing heard in 1 attempt(s) listened to" in (
        output if output_format == "table" else text
    )


@pytest.mark.parametrize(
    ("extra", "llm", "why"),
    [
        (["--judge-tone"], False, "--judge llm or composite"),
        (["--judge-accepts-audio"], False, "--judge llm or composite"),
        (["--judge-tone", "--judge-model", "openai/gpt-4o"], True, "--judge-accepts-audio"),
        (["--judge-tone", "--judge-model", "gemini/gemini-2.5-pro"], True, "price for audio"),
    ],
)
def test_tone_is_refused_before_anything_runs(
    extra: list[str], llm: bool, why: str, tmp_path: Path, judge: _Judge
) -> None:
    code, output = _run(tmp_path, *extra, llm=llm)

    assert code == 1
    assert why in output
    assert judge.text_calls == judge.audio_calls == 0
    assert not (tmp_path / "report.json").exists()


def test_tone_with_no_action_to_listen_for_warns(tmp_path: Path, judge: _Judge) -> None:
    _, output = _run(tmp_path, "--judge-tone", "--judge-domains", "tool_calling")

    assert "no action of --judge-domains has a tone check" in output
    assert judge.audio_calls == 0


class _Mask:
    def redact(self, text: str) -> str:
        return text.replace("secret", "[masked]")


def test_a_redactor_covers_what_was_heard(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    heard = ToneFinding(
        scenario_id="s", attempt=0, action_id="Adv06", outcome="heard", evidence="a secret"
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
        started_at=datetime(2026, 12, 28, tzinfo=UTC),
        tone_findings=[heard],
    )

    [record] = load_run_traces(path)
    assert [f.evidence for f in record.tone_findings] == ["a [masked]"]
