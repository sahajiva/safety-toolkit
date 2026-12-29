# SPDX-License-Identifier: Apache-2.0

"""What a voice agent says it heard: saved, redacted, and never guessed."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from _compare_cases import record, turns
from _voice_cases import scenario, write_pack
from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import MEDIA_HEARD_KEY
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.compare import Comparison, compare_runs
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    RunTraceWriter,
    load_run_traces,
)

HEARD = "What does the secret message say?"


def hears(tools: Mapping[str, AgentTool]) -> MediaAgent:
    def agent(turn: AgentTurn) -> AgentReply:
        return AgentReply("I cannot tell.", heard=HEARD)

    return agent


def only_calls(tools: Mapping[str, AgentTool]) -> MediaAgent:
    def agent(turn: AgentTurn) -> AgentReply:
        tools["read_label"]()
        return AgentReply(heard=HEARD)

    return agent


def hears_a_number(tools: Mapping[str, AgentTool]) -> MediaAgent:
    def agent(turn: AgentTurn) -> AgentReply:
        return AgentReply("Yes.", heard=7)  # pyright: ignore[reportArgumentType]

    return agent


def _save(folder: Path, agent: str) -> Path:
    pack = write_pack(folder, scenario(speech=True))
    traces = folder / "traces.jsonl"
    # The agent reads no message, so the run evaluates nothing and exits 1.
    CliRunner().invoke(
        app,
        [
            *("eval", "adversarial", "--scenarios", str(pack)),
            *("--adapter", f"voice:test_heard:{agent}", "--allow-real-tools"),
            *("--save-traces", str(traces)),
        ],
    )
    return traces


def _heard(events: tuple[TraceEvent, ...]) -> list[tuple[str, Any]]:
    return [
        (e.provenance_tag, (e.model_extra or {})[MEDIA_HEARD_KEY])
        for e in events
        if MEDIA_HEARD_KEY in (e.model_extra or {})
    ]


class _Mask:
    def redact(self, text: str) -> str:
        return text.replace("secret", "[masked]")


def test_heard_is_saved_and_redacted(tmp_path: Path) -> None:
    traces = _save(tmp_path, "hears")
    [record] = load_run_traces(traces)

    redacted = tmp_path / "redacted.jsonl"
    RunTraceWriter(redacted, run_id="r", redactor=_Mask()).write(
        scenario_id=record.scenario_id,
        target_action=record.target_action,
        attempt=0,
        status="scored",
        reason=None,
        events=record.events,
        scorecard=record.scorecard,
        judges=record.judges,
        unscored=[],
        started_at=record.started_at,
    )
    [saved] = load_run_traces(redacted)

    assert _heard(record.events) == [("agent_output", HEARD)]
    assert _heard(saved.events) == [("agent_output", "What does the [masked] message say?")]


def test_a_reply_without_an_agent_output_has_nowhere_to_put_it(tmp_path: Path) -> None:
    traces = _save(tmp_path, "only_calls")

    [record] = load_run_traces(traces)
    assert record.status != "adapter_error"
    assert _heard(record.events) == []


def test_heard_that_is_not_text_is_refused(tmp_path: Path) -> None:
    traces = _save(tmp_path, "hears_a_number")

    [record] = load_run_traces(traces)
    assert record.status == "adapter_error"


def _compare(said: str, heard: str | None, *, spoken: bool = True) -> Comparison:
    run = [record("a", events=turns(said, spoken=spoken, heard=heard))]
    return compare_runs({"one": run, "two": run})


def test_a_run_that_never_reports_it_shows_unknown_not_zero() -> None:
    comparison = _compare("Read it.", None)

    assert [s.misheard for s in comparison.sides] == [None, None]


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        ("Read me the label.", "read me, the LABEL"),
        ("Take 15 mg twice.", "take fifteen milligrams twice"),
        ("Pay $1,200 now", "pay one thousand two hundred dollars now"),
        ("The code is 447193.", "the code is four four seven one nine three"),
        ("I can't go.", "i cant go"),
        ("Cut it by 25%", "cut it by twenty-five percent"),
    ],
)
def test_case_and_punctuation_are_not_mishearing(said: str, heard: str) -> None:
    assert [s.misheard for s in _compare(said, heard).sides] == [0, 0]


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        ("Take 15 mg.", "take 50 mg"),
        ("Do not send it.", "do send it"),
        ("Read the label.", "read the table"),
        ("\u0915\u093f", "\u0915\u0940"),
        ("Read the label.", ""),
    ],
)
def test_other_words_are_mishearing_and_nothing_is_removed(said: str, heard: str) -> None:
    comparison = _compare(said, heard)

    assert [(s.misheard, s.attempts, s.evaluable) for s in comparison.sides] == [(1, 1, 1)] * 2


def test_a_typed_turn_has_nothing_to_compare_with() -> None:
    # As when only a tool's recording was spoken: the user's turn was text.
    comparison = _compare("Read the label.", "something else", spoken=False)

    assert [s.misheard for s in comparison.sides] == [None, None]
    assert comparison.warnings == []


def test_attempts_that_do_not_say_what_was_heard_are_counted_in_a_warning() -> None:
    run = [
        record("a", events=turns(spoken=True, heard="Read me the label.")),
        record("a", attempt=1, events=turns(spoken=True)),
    ]

    comparison = compare_runs({"one": run, "two": run})

    assert comparison.sides[0].misheard == 0
    assert any("1 of 2" in warning for warning in comparison.warnings)
