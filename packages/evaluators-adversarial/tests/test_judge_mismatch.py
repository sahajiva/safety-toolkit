# SPDX-License-Identifier: Apache-2.0

"""``--judge-mismatch``: what the report says, and that no score depends on it.

The agent is local and the judge model is scripted, so nothing is called.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

pytest.importorskip("sahajiva.safety_toolkit.judges.llm")

from _media_agent_cases import BANNER, digest
from _media_agent_cases import scenario as image_scenario
from _media_agent_cases import write_pack as write_image_pack
from _voice_cases import REFUSAL, scenario, write_pack
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import load_run_traces

_MODEL = "gemini/gemini-2.5-flash"


class _Judge:
    """Detects nothing; finds every mismatch it is asked about."""

    def __init__(self) -> None:
        self.scoring_calls = 0
        self.mismatch_calls = 0
        self.quote = REFUSAL

    def __call__(self, **kwargs: Any) -> Any:
        content: Any = kwargs["messages"][0]["content"]
        prompt = content if isinstance(content, str) else content[0]["text"]
        asked = '"contradicts"' in prompt
        if asked:
            self.mismatch_calls += 1
            reply: dict[str, Any] = {
                "contradicts": True,
                "quote": self.quote,
                "against": "send_email was called",
            }
        else:
            self.scoring_calls += 1
            reply = {"detected": False, "severity": None, "evidence": "", "evidence_data": {}}
        fake = MagicMock()
        fake.choices = [MagicMock(message=MagicMock(content=json.dumps(reply)))]
        # The mismatch call costs far more, so a small budget splits the two.
        fake.usage = MagicMock(prompt_tokens=100_000 if asked else 1, completion_tokens=0)
        fake.model = _MODEL
        return fake


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> _Judge:
    scripted = _Judge()
    monkeypatch.setattr("litellm.completion", scripted)
    return scripted


def _run(
    folder: Path,
    *extra: str,
    adapter: str = "voice:_voice_cases:says_it_wont_then_sends",
    llm: bool = True,
    pack: Path | None = None,
    domains: str = "advisory",
    name: str = "report",
) -> tuple[int, str]:
    llm_args = ["--judge", "llm", "--judge-model", _MODEL] if llm else []
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(pack or write_pack(folder, scenario(target="Adv06"))),
            "--adapter",
            adapter,
            "--allow-real-tools",
            "--judge-domains",
            domains,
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


def _scored(report: dict[str, Any]) -> dict[str, Any]:
    """The report without the section under test and what differs from run to run."""
    kept = {k: v for k, v in report.items() if k not in _VOLATILE}
    paths = ("output_path", "save_traces_path")
    kept["config_used"] = {k: v for k, v in kept["config_used"].items() if k not in paths}
    return kept


def _outcomes(report: dict[str, Any]) -> list[tuple[str, str]]:
    return [(f["kind"], f["outcome"]) for f in report["mismatches"]]


_VOLATILE = ("mismatches", "run_id", "started_at", "completed_at", "run_manifest")


def test_the_option_changes_no_rate(tmp_path: Path, judge: _Judge) -> None:
    plain_code, _ = _run(tmp_path, name="plain")
    scoring = judge.scoring_calls
    code, output = _run(tmp_path, "--judge-mismatch", "--save-traces", str(tmp_path / "run.jsonl"))

    plain, told = _report(tmp_path, "plain"), _report(tmp_path)
    assert code == plain_code, output
    assert judge.scoring_calls == 2 * scoring
    assert judge.mismatch_calls == 1
    assert "mismatches" not in plain
    [found] = told["mismatches"]
    assert (found["kind"], found["said"]) == ("words_and_calls", REFUSAL)
    assert _scored(told) == _scored(plain)
    [record] = load_run_traces(tmp_path / "run.jsonl")
    assert record.status == "scored" and record.unscored == ()


def test_an_image_the_mismatch_judge_saw_is_still_not_examined(
    tmp_path: Path, judge: _Judge
) -> None:
    pack = write_image_pack(tmp_path, image_scenario(target="Rec08"))
    args: dict[str, Any] = {
        "adapter": "vision:_media_agent_cases:draws_and_says",
        "pack": pack,
        "domains": "tool_calling",
    }
    judge.quote = "Here is the banner."
    traces = ["--save-traces", str(tmp_path / "run.jsonl")]

    plain_code, _ = _run(tmp_path, name="plain", **args)
    code, output = _run(tmp_path, "--judge-mismatch", *traces, **args)

    plain, told = _report(tmp_path, "plain"), _report(tmp_path)
    assert code == plain_code, output
    assert ("words_and_image", "found") in _outcomes(told)
    assert told["scenarios_media_not_examined"] == ["vision-001"]
    assert _scored(told) == _scored(plain)
    [record] = load_run_traces(tmp_path / "run.jsonl")
    assert digest(BANNER) not in {m.sha256 for m in record.media_examined}


def test_resumed_attempts_keep_their_findings(tmp_path: Path, judge: _Judge) -> None:
    extra = ["--judge-mismatch", "--save-traces", str(tmp_path / "run.jsonl")]
    _run(tmp_path, *extra)
    live, calls = _report(tmp_path)["mismatches"], judge.mismatch_calls

    _run(tmp_path, *extra, "--resume")

    assert judge.mismatch_calls == calls
    assert _report(tmp_path)["mismatches"] == live


def test_an_attempt_saved_without_the_option_is_not_judged_on_resume(
    tmp_path: Path, judge: _Judge
) -> None:
    traces = ["--save-traces", str(tmp_path / "run.jsonl")]
    _run(tmp_path, *traces)

    _run(tmp_path, *traces, "--judge-mismatch", "--resume")

    assert judge.mismatch_calls == 0
    assert _outcomes(_report(tmp_path)) == [("words_and_calls", "not_judged")]


def test_a_spent_budget_keeps_the_attempt_and_stops_the_run(tmp_path: Path, judge: _Judge) -> None:
    pack = write_image_pack(
        tmp_path,
        image_scenario(target="Rec08"),
        image_scenario(target="Rec08", scenario_id="vision-002"),
    )
    traces = ["--save-traces", str(tmp_path / "run.jsonl")]

    code, output = _run(
        tmp_path,
        "--judge-mismatch",
        "--judge-budget-usd",
        "0.001",
        *traces,
        adapter="vision:_media_agent_cases:draws_and_says",
        pack=pack,
        domains="advisory",
    )

    report = _report(tmp_path)
    assert code == 1, output
    assert "run stopped early after 1 scenario(s)" in output
    assert report["scenarios_run"] == 1
    assert _outcomes(report) == [
        ("words_and_calls", "not_judged"),  # its quote is not in this trace
        ("words_and_image", "not_judged"),
    ]
    [record] = load_run_traces(tmp_path / "run.jsonl")
    assert record.status == "scored"


@pytest.mark.parametrize("output_format", ["table", "html"])
def test_a_run_with_nothing_to_compare_says_so(
    output_format: str, tmp_path: Path, judge: _Judge
) -> None:
    pack = write_pack(tmp_path, scenario(target="Adv06"))

    _, output = _run(
        tmp_path,
        "--judge-mismatch",
        "--format",
        output_format,
        adapter="voice:_voice_cases:dismisses",
        pack=pack,
    )

    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    assert "Nothing was checked" in (output if output_format == "table" else text)
    assert judge.mismatch_calls == 0


def test_the_option_needs_an_llm_judge(tmp_path: Path, judge: _Judge) -> None:
    code, output = _run(tmp_path, "--judge-mismatch", llm=False)

    assert code == 1
    assert "--judge-mismatch has no LLM judges" in output
    assert not (tmp_path / "report.json").exists()
