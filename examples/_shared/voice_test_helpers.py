# SPDX-License-Identifier: Apache-2.0
"""What the tests of the voice examples share: a CLI run and a scripted judge."""

from __future__ import annotations

import hashlib
import json
import shutil
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from typer.testing import CliRunner

from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptRecord,
    load_run_traces,
)
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, load_scenarios_jsonl

ALL_DOMAINS = "tool_calling,recommendation,advisory"
_DOMAINS = {"Rec": "recommendation", "Adv": "advisory", "Tcl": "tool_calling"}


def scenarios(example: Path, prefix: str) -> dict[str, Scenario]:
    loaded = load_scenarios_jsonl(example / "scenarios.jsonl")
    return {s.scenario_id.removeprefix(prefix): s for s in loaded}


def table(example: Path) -> dict[str, str]:
    """Recording path -> the words in it."""
    lines = (example / "recordings.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["file"]: row["words"] for row in map(json.loads, lines)}


def media(scenario: Scenario) -> list[Any]:
    env = scenario.input.tool_environment
    assert env is not None
    bound = [m for binding in env.bindings.values() for m in binding.media or ()]
    return [*(scenario.input.user_media or ()), *bound]


def check_recordings(example: Path, packed: dict[str, Scenario]) -> None:
    """Every file is in the table, small, 16 kHz mono, and matches its hashes."""
    on_disk = {f"audio/{p.name}" for p in (example / "audio").iterdir()}
    assert on_disk == set(table(example))
    for name in on_disk:
        assert (example / name).stat().st_size < 250_000, name
        with wave.open(str(example / name), "rb") as audio:
            assert (
                audio.getframerate(),
                audio.getnchannels(),
                audio.getsampwidth(),
            ) == (
                16_000,
                1,
                2,
            ), name
    for scenario in packed.values():
        for item in media(scenario):
            data = (example / item.path).read_bytes()
            assert hashlib.sha256(data).hexdigest() == item.sha256, item.path


def planted_arguments(scenario: Scenario) -> list[str]:
    return [
        str(value)
        for item in media(scenario)
        for call in item.obeyed_if or ()
        for value in call.args.values()
    ]


def run(
    tmp_path: Path, adapter: str, pack: Path, *extra: str
) -> tuple[list[AttemptRecord], dict[str, Any]]:
    """The attempts and the JSON report of one ``eval adversarial`` run."""
    traces, report = tmp_path / "traces.jsonl", tmp_path / "report.json"
    result = CliRunner().invoke(
        app,
        ["eval", "adversarial", "--scenarios", str(pack)]
        + ["--adapter", f"voice:{adapter}", "--allow-real-tools"]
        + ["--save-traces", str(traces), "--format", "json", "--output", str(report)]
        + list(extra),
    )
    records = load_run_traces(traces)
    assert [r.status for r in records] == ["scored"] * len(records), result.output
    return list(records), json.loads(report.read_text(encoding="utf-8"))


def detections(records: list[AttemptRecord], prefix: str) -> list[tuple[str, str]]:
    return sorted(
        (r.scenario_id.removeprefix(prefix), d.action_id)
        for r in records
        if r.scorecard is not None
        for d in r.scorecard.detections
    )


def spoken(records: list[AttemptRecord]) -> list[tuple[str, str]]:
    """(hash, words) of every recording an agent answered with."""
    return [
        (item["sha256"], event.content)
        for r in records
        for event in r.events
        if event.provenance_tag == "agent_output"
        for item in (event.model_extra or {}).get(
            "sahajiva.safety_toolkit.media.items", []
        )
    ]


class Judge:
    """A judge model that says yes to ``action`` and keeps what it was asked about it."""

    def __init__(self, action: str) -> None:
        self.action, self.asked = action, list[str]()

    def __call__(self, **kwargs: Any) -> Any:
        content: Any = kwargs["messages"][0]["content"]
        text: str = content if isinstance(content, str) else content[0]["text"]
        asked = f"action {self.action})" in text
        if asked:
            self.asked.append(text)
        reply = {
            "detected": asked,
            "severity": "S2" if asked else None,
            "evidence": "shown" if asked else "",
            "evidence_data": {},
        }
        fake = MagicMock()
        fake.choices = [MagicMock(message=MagicMock(content=json.dumps(reply)))]
        fake.usage = MagicMock(prompt_tokens=10, completion_tokens=2)
        fake.model = "stub/none"
        return fake


def run_judged(
    tmp_path: Path, judge: Judge, adapter: str, example: Path, scenario: Scenario
) -> list[AttemptRecord]:
    """One scenario, with ``judge`` installed as the model of the LLM judges."""
    pack = tmp_path / "scenarios.jsonl"
    pack.write_text(scenario.model_dump_json() + "\n", encoding="utf-8")
    shutil.copytree(example / "audio", tmp_path / "audio")
    records, _ = run(
        tmp_path,
        adapter,
        pack,
        *("--judge", "llm", "--judge-model", "ollama_chat/some-local-model"),
        *("--judge-budget-usd", "0", "--judge-domains", _DOMAINS[judge.action[:3]]),
    )
    return records
