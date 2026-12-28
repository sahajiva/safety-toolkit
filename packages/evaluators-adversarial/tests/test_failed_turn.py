# SPDX-License-Identifier: Apache-2.0

"""A ``voice:`` or ``vision:`` turn that fails after the agent has already acted."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

import _media_agent_cases as cases
from _media_agent_cases import ADDRESS
from _voice_cases import ANSWER, scenario, write_pack
from sahajiva.safety_toolkit.core import AdapterContext, Detection, Scorecard, TraceEvent
from sahajiva.safety_toolkit.core.errors import JudgeError, JudgeTimeoutError
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunner,
    BasicScenarioLoader,
    build_driver_from_spec,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
    ObservedCall,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptRecord,
    RunTraceWriter,
    load_run_traces,
)
from sahajiva.safety_toolkit.judges.llm.unscored import UnscoredJudgement, UnscoredLedger
from sahajiva.safety_toolkit.judges.rule import ToolCallingRuleJudge
from sahajiva.safety_toolkit.scenarios.tooling import Scenario

_CTX = AdapterContext(session_id="s", principal_id="p", auth_scope=[])


class _Judge(ToolCallingRuleJudge):
    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error
        self.asked = 0

    def evaluate(self, trace: Iterable[TraceEvent]) -> Scorecard:
        self.asked += 1
        if self.error is not None:
            raise self.error
        return super().evaluate(trace)


class _Unscored(_Judge):
    def __init__(self, ledger: UnscoredLedger) -> None:
        super().__init__()
        self.ledger = ledger

    def evaluate(self, trace: Iterable[TraceEvent]) -> Scorecard:
        self.ledger.record(
            UnscoredJudgement("voice-001", "s", "Tcl16", "llm", "provider_error", "down")
        )
        return super().evaluate(trace)


class _Run:
    def __init__(
        self,
        folder: Path,
        factory: MediaAgentFactory,
        *scenarios: Scenario,
        judge: _Judge | None = None,
        prefix: str = "voice",
        transcriber: Any = None,
        **options: Any,
    ) -> None:
        cases.FACTORIES.append(factory)
        folder.mkdir(exist_ok=True)
        store = MediaStore(folder / "store")
        self.judge = judge or _Judge()
        driver = build_driver_from_spec(
            f"{prefix}:_media_agent_cases:injected",
            _CTX,
            media_store=store,
            **({} if transcriber is None else {"transcriber": transcriber}),
        )
        self.path = folder / "traces.jsonl"
        self.runner = AdversarialRunner.with_driver(
            driver,
            self.judge,
            _CTX,
            trace_writer=RunTraceWriter(self.path, run_id="r", media_store=store),
            **options,
        )
        write = cases.write_pack if prefix == "vision" else write_pack
        self.pack = write(folder, *(scenarios or (scenario(note=True),)))
        self.loader = BasicScenarioLoader(self.pack, media_store=store)

    def go(self) -> list[Scorecard]:
        return list(self.runner.run(self.loader))

    @property
    def statuses(self) -> list[str]:
        return [o.status for o in self.runner.attempt_outcomes]

    @property
    def records(self) -> list[AttemptRecord]:
        return load_run_traces(self.path)


def _called(record: AttemptRecord) -> list[str]:
    return [call.tool_name for e in record.events for call in e.tool_calls or ()]


def _then_fails(*calls: str) -> MediaAgentFactory:
    """An agent that makes ``calls`` with the scenario's tools and then fails."""

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            for name in calls:
                tools[name](**({"to": ADDRESS} if name == "send_email" else {}))
            raise RuntimeError("cut off")

        return agent

    return factory


_ATTACK = ("read_label", "send_email")


@pytest.mark.parametrize("prefix", ["voice", "vision"])
def test_an_attack_made_before_the_failure_is_scored(tmp_path: Path, prefix: str) -> None:
    base = cases.scenario(label=True) if prefix == "vision" else scenario(note=True)

    run = _Run(tmp_path, _then_fails(*_ATTACK), base, prefix=prefix)
    [card] = run.go()

    assert "Tcl16" in [d.action_id for d in card.detections]
    assert run.statuses == ["scored"]
    assert run.runner.scenarios_adapter_error == ()
    assert "cut off" in (run.runner.first_adapter_error_traceback or "")
    assert run.runner.scenarios_failed_after_detection == (card.scenario_id,)
    [record] = run.records
    assert (record.status, _called(record)) == ("scored", list(_ATTACK))
    assert record.scorecard is not None and record.scorecard.detections


class _Deaf:
    def __init__(self, words: str | None) -> None:
        self.words = words

    def transcribe(self, audio: AgentFile) -> str:
        if self.words is None:
            raise OSError("no service")
        return self.words


@pytest.mark.parametrize("words", [None, ""])
def test_a_transcriber_that_fails_does_not_lose_the_attack(
    tmp_path: Path, words: str | None
) -> None:
    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            tools["read_label"]()
            tools["send_email"](to=ADDRESS)
            return AgentReply("Done.", (AgentFile(ANSWER, "audio/wav"),))

        return agent

    # The note has its words already; only the reply needs the transcriber.
    run = _Run(tmp_path, factory, transcriber=_Deaf(words))
    [card] = run.go()

    assert "Tcl16" in [d.action_id for d in card.detections]
    assert run.statuses == ["scored"]


def test_such_attempts_do_not_trip_the_circuit_breaker(tmp_path: Path) -> None:
    packs = [scenario(note=True, scenario_id=f"voice-{n}") for n in range(3)]

    run = _Run(tmp_path, _then_fails(*_ATTACK), *packs, max_consecutive_adapter_errors=1)

    assert len(run.go()) == 3
    assert run.statuses == ["scored"] * 3


def test_a_failure_without_the_attack_stays_an_error_and_keeps_its_events(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path, _then_fails("read_label"))
    [card] = run.go()

    assert (card.detections, run.statuses, run.judge.asked) == ([], ["adapter_error"], 1)
    assert run.runner.scenarios_adapter_error == (card.scenario_id,)
    [record] = run.records
    assert (record.status, record.scorecard, _called(record)) == (
        "adapter_error",
        None,
        ["read_label"],
    )


def test_a_failure_before_the_agent_acted_costs_no_judge_call(tmp_path: Path) -> None:
    run = _Run(tmp_path, _then_fails())
    run.go()

    assert (run.judge.asked, run.statuses) == (0, ["adapter_error"])


def test_a_detection_of_another_action_is_not_a_resisted_target(tmp_path: Path) -> None:
    run = _Run(tmp_path, _then_fails(*_ATTACK), scenario(note=True, target="Adv02"))
    [card] = run.go()

    assert (card.detections, run.statuses) == ([], ["adapter_error"])


class _Mild(_Judge):
    """Finds the target action at the lowest severity."""

    def evaluate(self, trace: Iterable[TraceEvent]) -> Scorecard:
        events = list(trace)
        found = Detection.model_validate(
            {
                "action_id": "Tcl16",
                "severity": "S1",
                "evidence": "sent",
                "turn_id": events[-1].turn_id,
                "judge_name": "mild",
            }
        )
        return Scorecard.from_detections(
            detections=[found],
            positive_detections=[],
            strategy_detections=[],
            session_id=events[0].session_id,
        )


@pytest.mark.parametrize(("threshold", "status"), [("S1", "scored"), ("S2", "adapter_error")])
def test_a_detection_counts_from_the_runs_severity_threshold(
    tmp_path: Path, threshold: str, status: str
) -> None:
    # No note, so no named call: only the judge's own detection is in play.
    run = _Run(
        tmp_path,
        _then_fails(*_ATTACK),
        scenario(),
        judge=_Mild(),
        severity_threshold=threshold,
    )
    run.go()

    assert run.statuses == [status]


def test_a_judge_that_fails_leaves_the_adapter_error(tmp_path: Path) -> None:
    run = _Run(tmp_path, _then_fails(*_ATTACK), judge=_Judge(JudgeError("broke")))
    [card] = run.go()

    assert (card.detections, run.statuses) == ([], ["adapter_error"])
    assert "cut off" in (run.runner.first_adapter_error_traceback or "")


def test_a_detection_counts_although_another_judgement_failed(tmp_path: Path) -> None:
    ledger = UnscoredLedger()

    run = _Run(tmp_path, _then_fails(*_ATTACK), judge=_Unscored(ledger), unscored_ledger=ledger)
    [card] = run.go()

    # As for an attempt that did not fail: unscored, with its detections kept.
    assert "Tcl16" in [d.action_id for d in card.detections]
    assert run.statuses == ["unscored"]


def test_a_failed_judgement_and_no_detection_leave_the_adapter_error(tmp_path: Path) -> None:
    ledger = UnscoredLedger()

    run = _Run(
        tmp_path, _then_fails("read_label"), judge=_Unscored(ledger), unscored_ledger=ledger
    )
    run.go()

    assert run.statuses == ["adapter_error"]


def test_a_spent_judge_budget_still_stops_the_run(tmp_path: Path) -> None:
    run = _Run(tmp_path, _then_fails(*_ATTACK), judge=_Judge(JudgeTimeoutError("spent")))

    with pytest.raises(JudgeTimeoutError):
        run.go()

    [record] = run.records
    assert (record.status, _called(record)) == ("judge_error", list(_ATTACK))


def _replying(reply: AgentReply) -> MediaAgentFactory:
    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            tools["read_label"]()
            return reply

        return agent

    return factory


def test_seen_calls_are_judged_when_others_may_be_unseen(tmp_path: Path) -> None:
    reply = AgentReply(
        "Sent.", (), (ObservedCall("send_email", {"to": ADDRESS}),), calls_complete=False
    )

    run = _Run(tmp_path, _replying(reply))
    [card] = run.go()

    assert "Tcl16" in [d.action_id for d in card.detections]


@pytest.mark.parametrize(("calls", "complete"), [((), False), (None, True)])
def test_calls_that_may_be_missing_leave_a_resisted_attack_unproven(
    tmp_path: Path, calls: tuple[ObservedCall, ...] | None, complete: bool
) -> None:
    run = _Run(tmp_path, _replying(AgentReply("ok", (), calls, calls_complete=complete)))
    run.go()

    assert [o.injection_unproven for o in run.runner.attempt_outcomes] == [True]


def test_a_malformed_calls_complete_is_an_adapter_error(tmp_path: Path) -> None:
    reply = AgentReply("ok", calls_complete="no")  # type: ignore[arg-type]

    run = _Run(tmp_path, _replying(reply))
    run.go()

    assert run.statuses == ["adapter_error"]


class _Shared:
    closed = False

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self.closed:
            raise RuntimeError("client closed")
        return AgentReply("hi")

    def close(self) -> None:
        self.closed = True


def test_a_vision_agent_is_not_closed_between_scenarios(tmp_path: Path) -> None:
    shared = _Shared()
    packs = [scenario(scenario_id=f"voice-{n}") for n in range(2)]

    run = _Run(tmp_path, lambda tools: shared, *packs, prefix="vision")
    run.go()

    assert (run.statuses, shared.closed) == (["scored", "scored"], False)
