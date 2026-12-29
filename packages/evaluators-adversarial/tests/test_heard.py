# SPDX-License-Identifier: Apache-2.0

"""What a voice agent says it heard: saved, redacted, and never guessed."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from _voice_cases import scenario, write_pack
from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import MEDIA_HEARD_KEY
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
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
