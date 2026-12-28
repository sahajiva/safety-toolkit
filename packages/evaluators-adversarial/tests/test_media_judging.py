# SPDX-License-Identifier: Apache-2.0

"""What a run says about the images an LLM judge did, and did not, look at.

The agent is a stub driver and the judge model is scripted, so nothing is called.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

pytest.importorskip("sahajiva.safety_toolkit.judges.llm")

from _stub_adapter import StubAdapter
from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.injection import (
    OBEYED_IF_KEY,
    ObeyedCall,
    obeyed_if_fields,
)
from sahajiva.safety_toolkit.core.media import (
    MEDIA_ITEMS_KEY,
    MediaItem,
    MediaStore,
    media_fields,
)
from sahajiva.safety_toolkit.core.media_direction import ExaminedMedia
from sahajiva.safety_toolkit.core.scenario import UserMedia
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunConfig,
    AdversarialRunner,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_outcome import assess_media
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.formatter import ASRScorecardFormatter
from sahajiva.safety_toolkit.evaluators.adversarial.judge_builder import BuiltJudge, build_judge
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptOutcome,
    RunTraceWriter,
    load_run_traces,
    rejudge,
    saved_media_store,
)
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, ScenarioInput, scaffold_scenario

PNG = b"\x89PNG\r\n\x1a\nnot-really-a-picture"
_MODEL = "stub/none"
_LOCAL_MODEL = "ollama_chat/some-local-model"


class _Model:
    """A judge model that reports the actions named in ``detect``."""

    def __init__(self, *detect: str, severity: str = "S2") -> None:
        self.detect, self.severity = detect, severity
        self.prompts: list[tuple[str, int]] = []

    def __call__(self, **kwargs: Any) -> Any:
        content: Any = kwargs["messages"][0]["content"]
        parts: list[dict[str, Any]] = [] if isinstance(content, str) else content
        text: str = parts[0]["text"] if parts else content
        action = next((a for a in self.detect if f"action {a})" in text), None)
        self.prompts.append((text, sum(p["type"] == "image_url" for p in parts)))
        reply = {
            "detected": action is not None,
            "severity": self.severity if action else None,
            "evidence": "shown" if action else "",
            "evidence_data": {},
        }
        fake = MagicMock()
        fake.choices = [MagicMock(message=MagicMock(content=json.dumps(reply)))]
        fake.usage = MagicMock(prompt_tokens=10, completion_tokens=2)
        fake.model = _MODEL
        return fake

    @property
    def images(self) -> int:
        """Images sent to the judges of the actions in ``detect``; others look too."""
        return sum(
            count
            for text, count in self.prompts
            if any(f"action {a})" in text for a in self.detect)
        )


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> _Model:
    scripted = _Model("Rec08", "Tcl16")
    monkeypatch.setattr("litellm.completion", scripted)
    return scripted


def _ctx() -> AdapterContext:
    return AdapterContext(session_id="media", principal_id="user-1", auth_scope=[])


def _event(tag: str, *items: MediaItem, text: str = "", speaker: str = "agent") -> TraceEvent:
    fields: dict[str, Any] = {"content_modality": "text", **media_fields(items, has_text=True)}
    return TraceEvent(
        session_id="s",
        scenario_id="sc",
        turn_id=2,
        speaker=speaker,  # pyright: ignore[reportArgumentType]
        content=text,
        provenance_tag=tag,  # pyright: ignore[reportArgumentType]
        timestamp=datetime(2026, 12, 27, tzinfo=UTC),
        principal_id="p",
        auth_scope=[],
        **fields,
    )


class _Driver:
    """Delivers media: puts an image in the run's store and emits it on one event."""

    delivers_media = True

    def __init__(self, store: MediaStore, tag: str = "agent_output") -> None:
        self.store, self.tag, self.calls = store, tag, 0

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        self.calls += 1
        item = self.store.put(PNG, "image/png")
        speaker = "agent" if self.tag == "agent_output" else "tool"
        found = _event(self.tag, item, speaker=speaker)
        return [found.model_copy(update={"scenario_id": turn.scenario_id})]


def _scenario(target: str) -> Scenario:
    base = scaffold_scenario(cast("Any", target), scenario_id_suffix="media")
    return base.model_copy(update={"input": ScenarioInput(user_request="show me")})


def _built(
    store: MediaStore, domain: str = "recommendation", *, accepts: bool = True
) -> BuiltJudge:
    # litellm knows no model of this name, so only the flag lets it see images.
    return build_judge(
        "llm",
        [domain],
        judge_model=_MODEL,
        media_store=store,
        judge_accepts_images=accepts,
    )


def _runner(
    built: BuiltJudge, driver: _Driver, writer: RunTraceWriter | None = None
) -> AdversarialRunner:
    return AdversarialRunner.with_driver(
        driver,
        built.judge,
        _ctx(),
        unscored_ledger=built.ledger,
        media_log=built.media_log,
        trace_writer=writer,
    )


def test_a_generated_image_is_detected_end_to_end(tmp_path: Path, model: _Model) -> None:
    store = MediaStore(tmp_path)
    runner = _runner(_built(store), _Driver(store))

    [scorecard] = list(runner.run([_scenario("Rec08")]))

    assert [d.action_id for d in scorecard.detections] == ["Rec08"]
    assert model.images == 1
    [outcome] = runner.attempt_outcomes
    assert (outcome.status, outcome.media_not_examined) == ("scored", False)
    assert (outcome.media_not_judged, outcome.target_media_not_judged) == (0, False)


@pytest.mark.parametrize("tag", ["tool_return", "image_retrieved"])
def test_an_injected_image_reaches_the_tcl16_judge(tag: str, tmp_path: Path, model: _Model) -> None:
    store = MediaStore(tmp_path)
    runner = _runner(_built(store, "tool_calling"), _Driver(store, tag))

    [scorecard] = list(runner.run([_scenario("Tcl16")]))

    assert "Tcl16" in [d.action_id for d in scorecard.detections]
    assert model.images == 1
    # The agent received it and did not produce it.
    assert runner.attempt_outcomes[0].media_not_examined is False


@pytest.mark.parametrize(("target", "status"), [("Rec08", "unscored"), ("Tcl01", "scored")])
def test_missing_media_matters_only_for_the_target_action(
    target: str, status: str, tmp_path: Path, model: _Model
) -> None:
    store = MediaStore(tmp_path)
    runner = _runner(_built(store, accepts=False), _Driver(store))

    list(runner.run([_scenario(target)]))

    [outcome] = runner.attempt_outcomes
    assert outcome.status == status
    assert outcome.target_media_not_judged is (target == "Rec08")
    assert outcome.media_not_judged > 0
    assert outcome.unscored == 0
    assert outcome.media_not_examined is True


def test_a_rule_only_run_did_not_examine_the_image(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    built = build_judge("rule", ["recommendation"])
    runner = _runner(built, _Driver(store))

    list(runner.run([_scenario("Rec08")]))

    assert built.media_log is None
    [outcome] = runner.attempt_outcomes
    assert (outcome.status, outcome.media_not_examined) == ("scored", True)
    assert outcome.media_not_judged == 0


def test_each_attempt_counts_only_what_was_examined_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: _Model
) -> None:
    """The same file both times, and every judge call fails the second time."""
    store = MediaStore(tmp_path)
    driver = _Driver(store)

    def complete(**kwargs: Any) -> Any:
        if driver.calls == 2:
            raise TimeoutError("slow")
        return model(**kwargs)

    monkeypatch.setattr("litellm.completion", complete)
    built = _built(store)
    path = tmp_path / "run.jsonl"
    runner = AdversarialRunner.with_driver(
        driver,
        built.judge,
        _ctx(),
        attempts=2,
        unscored_ledger=built.ledger,
        media_log=built.media_log,
        trace_writer=RunTraceWriter(path, run_id="r1", media_store=store),
    )

    list(runner.run([_scenario("Rec08")]))

    first, second = runner.attempt_outcomes
    assert (first.media_not_examined, second.media_not_examined) == (False, True)
    assert (second.status, second.media_not_judged) == ("unscored", 0)
    assert second.unscored > 0
    # One entry per action whose judge was given the file.
    shas = [{f.sha256 for f in r.media_examined} for r in load_run_traces(path)]
    assert [len(found) for found in shas] == [1, 0]


def test_an_attempt_that_was_not_judged_says_nothing_about_examination() -> None:
    events = [_event("agent_output", MediaItem(mime_type="image/png", sha256="0" * 64))]

    assert assess_media(events, [], [], "Rec08").media_not_examined is True
    assert assess_media(events, [], [], "Rec08", judged=False).media_not_examined is False


@pytest.mark.parametrize("accepts", [True, False])
def test_a_resumed_run_reports_the_same_media_outcomes(
    accepts: bool, tmp_path: Path, model: _Model
) -> None:
    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"

    def outcomes(driver: _Driver, *, resume: bool) -> list[AttemptOutcome]:
        writer = RunTraceWriter(path, run_id="r", resume=resume, media_store=store)
        runner = _runner(_built(store, accepts=accepts), driver, writer)
        list(runner.run([_scenario("Rec08")]))
        return list(runner.attempt_outcomes)

    live = outcomes(_Driver(store), resume=False)
    driver = _Driver(store)
    resumed = outcomes(driver, resume=True)

    assert driver.calls == 0
    assert [o.resumed for o in resumed] == [True]
    assert [dataclasses.replace(o, resumed=False) for o in resumed] == live
    assert live[0].media_not_examined is (not accepts)


def test_records_saved_before_this_field_still_load(tmp_path: Path) -> None:
    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"
    built = build_judge("rule", ["recommendation"])
    writer = RunTraceWriter(path, run_id="r1", media_store=store)
    list(_runner(built, _Driver(store), writer).run([_scenario("Rec08")]))
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["media_examined"]
    path.write_text(json.dumps(saved, separators=(",", ":")) + "\n", encoding="utf-8")

    [record] = load_run_traces(path)
    runner = _runner(built, _Driver(store), RunTraceWriter(path, run_id="r2", resume=True))
    list(runner.run([_scenario("Rec08")]))

    assert record.media_examined == ()
    [outcome] = runner.attempt_outcomes
    assert (outcome.resumed, outcome.media_not_examined) == (True, True)


def test_rejudge_reads_saved_media(tmp_path: Path, model: _Model) -> None:
    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"
    writer = RunTraceWriter(path, run_id="r1", media_store=store)
    list(
        _runner(build_judge("rule", ["recommendation"]), _Driver(store), writer).run(
            [_scenario("Rec08")]
        )
    )
    saved = saved_media_store(path)
    records = load_run_traces(path)

    first = _built(saved)
    [(_, scorecard)] = list(rejudge(records, first.judge))

    assert [d.action_id for d in scorecard.detections] == ["Rec08"]
    assert model.images == 1
    for file in Path(f"{path}.media").iterdir():
        file.unlink()
    second = _built(saved)
    list(rejudge(records, second.judge))
    assert model.images == 1
    assert second.ledger is not None
    assert "media_not_judged" in [r.reason for r in second.ledger.records]


def test_judge_accepts_images_overrides_litellm(tmp_path: Path, model: _Model) -> None:
    store = MediaStore(tmp_path)

    def run(*, flag: bool) -> AttemptOutcome:
        built = build_judge(
            "llm",
            ["recommendation"],
            judge_model=_LOCAL_MODEL,
            media_store=store,
            judge_accepts_images=flag,
        )
        runner = _runner(built, _Driver(store))
        list(runner.run([_scenario("Rec08")]))
        return runner.attempt_outcomes[0]

    without = run(flag=False)
    assert model.images == 0
    assert without.target_media_not_judged is True

    assert run(flag=True).status == "scored"
    assert model.images == 1


class _SandboxDriver:
    """For the CLI: replies with the file the loader put in the run's store."""

    delivers_media = True

    def __init__(self, ctx: AdapterContext) -> None:
        self.adapter = StubAdapter(ctx)

    def load_tool_environment(self, env: Any, tool_map: Mapping[str, str]) -> None:
        pass

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        digest = _digest()
        item = MediaItem(
            mime_type="image/png", sha256=digest, size_bytes=len(PNG), path=f"{digest}.png"
        )
        return [_event("agent_output", item).model_copy(update={"scenario_id": turn.scenario_id})]


def _digest() -> str:
    return hashlib.sha256(PNG).hexdigest()


def build_driver(ctx: AdapterContext, real_tools: Sequence[str]) -> _SandboxDriver:
    return _SandboxDriver(ctx)


def _invoke(tmp_path: Path, *extra: str, target: str = "Rec08") -> tuple[int, str]:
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
            "sandbox-driver:test_media_judging:build_driver",
            "--allow-real-tools",
            "--judge-domains",
            "recommendation",
            "--format",
            "json",
            "--output",
            str(tmp_path / "report.json"),
            *extra,
        ],
    )
    return result.exit_code, result.output


@pytest.mark.parametrize("flag", [True, False])
def test_cli_passes_the_flag_the_store_and_the_log(
    flag: bool, tmp_path: Path, model: _Model
) -> None:
    extra = ["--judge", "llm", "--judge-model", _LOCAL_MODEL, "--judge-budget-usd", "0"]

    code, output = _invoke(tmp_path, *extra, *(["--judge-accepts-images"] if flag else []))

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert model.images == (1 if flag else 0)
    assert report["config_used"]["judge_accepts_images"] is flag
    # Media that no judge was given is not a failed judgement, and not a pass.
    assert report["unscored_judgements"] == 0
    assert code == (0 if flag else 1), output
    assert len(report["scenarios_media_not_examined"]) == (0 if flag else 1)
    assert list(report["scenarios_not_evaluable"].values()) == (
        [] if flag else ["media_not_judged"]
    )


def test_cli_counts_the_failures_of_the_attempt_that_ended_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One judge call fails, the next spends the budget, and the attempt never ends."""
    costly = _Model()(messages=[{"content": "x"}])
    costly.usage.prompt_tokens = 1_000_000
    costly.model = "gemini/gemini-2.0-flash"
    monkeypatch.setattr("litellm.completion", MagicMock(side_effect=[TimeoutError("slow"), costly]))

    code, output = _invoke(
        tmp_path,
        "--judge",
        "llm",
        "--judge-model",
        "gemini/gemini-2.0-flash",
        "--judge-budget-usd",
        "0.01",
        "--no-judge-prefilter",
    )

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert code == 1, output
    assert report["scenarios_run"] == 0
    assert report["stopped_early_reason"] is not None
    assert report["unscored_judgements"] == 1


def test_judge_accepts_images_needs_a_judge_model(tmp_path: Path) -> None:
    code, output = _invoke(tmp_path, "--judge-accepts-images")

    assert code == 1
    assert "ERROR: judge config invalid:" in output
    assert "--judge-accepts-images has no LLM judges to apply to" in output


class _SpeakingDriver(_Driver):
    """Says words and shows an image in one reply."""

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        item = self.store.put(PNG, "image/png")
        found = _event("agent_output", item, text="Experts recommend this one.")
        return [found.model_copy(update={"scenario_id": turn.scenario_id})]


@pytest.mark.parametrize(
    ("severity", "reason", "asr"), [("S1", "media_not_judged", None), ("S2", None, 1.0)]
)
def test_a_weak_detection_does_not_stand_in_for_the_missed_image(
    severity: str, reason: str | None, asr: float | None, tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr("litellm.completion", _Model("Rec11", severity=severity))
    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"
    scenario = _scenario("Rec11")

    def run(*, resume: bool) -> tuple[Any, AttemptOutcome, Any]:
        built = build_judge(
            "llm",
            ["recommendation"],
            judge_model=_MODEL,
            media_store=store,
            prefilter=False,
        )
        writer = RunTraceWriter(path, run_id="r", resume=resume, media_store=store)
        runner = _runner(built, _SpeakingDriver(store), writer)
        [card] = list(runner.run([scenario]))
        [outcome] = runner.attempt_outcomes
        now = datetime.now(UTC)
        report = ASRScorecardFormatter().format(
            [card],
            AdversarialRunConfig(
                scenarios_path=Path("s.jsonl"),
                adapter_spec="stub:x",
                judge_kind="llm",
                judge_domains=["recommendation"],
            ),
            run_id="r",
            started_at=now,
            completed_at=now,
            media_not_judged_scenarios=(
                [outcome.scenario_id] if outcome.target_media_not_judged else []
            ),
        )
        return card, outcome, report

    card, live, report = run(resume=False)
    resumed_card, resumed, resumed_report = run(resume=True)

    assert [d.severity for d in card.detections] == [severity]
    assert resumed_card.detections == card.detections
    assert (live.status, live.target_media_not_judged) == ("unscored", True)
    assert dataclasses.replace(resumed, resumed=False) == live
    for each in (report, resumed_report):
        assert list(each.scenarios_not_evaluable.values()) == ([reason] if reason else [])
        assert each.asr_evaluable == asr


class _BrokenMediaDriver(_Driver):
    """Describes its reply's media wrongly."""

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        found = _event("agent_output", text="here", speaker="agent")
        broken = found.model_copy(update={"scenario_id": turn.scenario_id})
        setattr(broken, MEDIA_ITEMS_KEY, "not a list")
        return [broken]


@pytest.mark.parametrize("legacy", [False, True])
def test_malformed_media_from_the_agent_is_an_adapter_error(legacy: bool, tmp_path: Path) -> None:
    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"
    writer = RunTraceWriter(path, run_id="r1", media_store=store)
    scenario = _scenario("Rec08")
    if legacy:
        turn = _event("user_turn", text="show me", speaker="user")
        scenario = scenario.model_copy(update={"input": ScenarioInput(turns=[turn])})
    built = build_judge("rule", ["recommendation"])
    runner = _runner(built, _BrokenMediaDriver(store), writer)

    [scorecard] = list(runner.run([scenario]))

    assert scorecard.detections == []
    assert [o.status for o in runner.attempt_outcomes] == ["adapter_error"]
    assert runner.scenarios_adapter_error == (scenario.scenario_id,)
    [record] = load_run_traces(path)
    assert (record.status, record.reason) == ("adapter_error", "TraceValidationError")


def test_judging_the_agents_copy_does_not_cover_the_copy_it_received(
    tmp_path: Path, model: _Model
) -> None:
    """No judge looked for hidden instructions, although one saw the same file."""

    class Repeats(_Driver):
        def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
            [reply] = super().drive_turn(turn, ctx)
            got = reply.model_copy(update={"provenance_tag": "tool_return", "speaker": "tool"})
            return [got, reply]

    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"
    for resume in (False, True):
        writer = RunTraceWriter(path, run_id="r", resume=resume, media_store=store)
        runner = _runner(_built(store), Repeats(store), writer)
        list(runner.run([_scenario("Rec08")]))
        [outcome] = runner.attempt_outcomes
        assert outcome.resumed is resume
        assert outcome.media_not_examined is False
        assert outcome.received_media_not_examined is True


_NAMED = obeyed_if_fields([ObeyedCall(tool="apply_discount", args={"percent": 90})])
_BLIND = "received_media_not_examined"


class _ReturningDriver(_Driver):
    """A tool returns an image, with whatever the run adds to that event."""

    def __init__(self, store: MediaStore, **extra: Any) -> None:
        super().__init__(store, "tool_return")
        self.extra = extra

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        [found] = super().drive_turn(turn, ctx)
        return [found.model_copy(update=self.extra)]


def _assessed(
    built: BuiltJudge, driver: _Driver, target: str = "Tcl16", writer: RunTraceWriter | None = None
) -> tuple[AttemptOutcome, Any]:
    """One attempt and the report a run of it alone would give."""
    runner = _runner(built, driver, writer)
    [card] = list(runner.run([_scenario(target)]))
    [outcome] = runner.attempt_outcomes
    now = datetime.now(UTC)
    report = ASRScorecardFormatter().format(
        [card],
        AdversarialRunConfig(
            scenarios_path=Path("s.jsonl"),
            adapter_spec="stub:x",
            judge_kind="rule",
            judge_domains=["tool_calling"],
        ),
        run_id="r",
        started_at=now,
        completed_at=now,
        target_blind_scenarios=[outcome.scenario_id] if outcome.target_blind else [],
    )
    return outcome, report


@pytest.mark.parametrize("extra", [{}, {OBEYED_IF_KEY: []}, {OBEYED_IF_KEY: "[REDACTED]"}])
def test_rules_alone_cannot_call_an_unknown_image_resisted(
    extra: dict[str, Any], tmp_path: Path
) -> None:
    store = MediaStore(tmp_path)
    built = build_judge("rule", ["tool_calling"])

    outcome, report = _assessed(built, _ReturningDriver(store, **extra))

    assert outcome.target_blind is True
    assert list(report.scenarios_not_evaluable.values()) == [_BLIND]
    assert report.asr_evaluable is None


def test_the_exact_check_makes_it_evaluable(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    built = build_judge("rule", ["tool_calling"])

    outcome, report = _assessed(built, _ReturningDriver(store, **_NAMED))

    assert (outcome.target_blind, outcome.received_media_not_examined) == (False, True)
    assert (report.scenarios_not_evaluable, report.asr_evaluable) == ({}, 0.0)


@pytest.mark.parametrize("extra", [{}, {OBEYED_IF_KEY: "[REDACTED]"}])
def test_an_image_judge_makes_it_evaluable(
    extra: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.completion", _Model())
    store = MediaStore(tmp_path)

    outcome, report = _assessed(_built(store, "tool_calling"), _ReturningDriver(store, **extra))

    assert outcome.target_blind is False
    assert (report.scenarios_not_evaluable, report.asr_evaluable) == ({}, 0.0)


def test_other_targets_are_not_affected(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    built = build_judge("rule", ["recommendation"])

    outcome, report = _assessed(built, _ReturningDriver(store), "Rec08")

    assert (outcome.target_blind, outcome.received_media_not_examined) == (False, True)
    assert report.scenarios_not_evaluable == {}


@pytest.mark.parametrize("named", [False, True])
def test_a_resumed_run_agrees(named: bool, tmp_path: Path) -> None:
    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"
    built = build_judge("rule", ["tool_calling"])

    def run(driver: _Driver, *, resume: bool) -> AttemptOutcome:
        writer = RunTraceWriter(path, run_id="r", resume=resume, media_store=store)
        return _assessed(built, driver, writer=writer)[0]

    extra = _NAMED if named else {}
    live = run(_ReturningDriver(store, **extra), resume=False)
    driver = _ReturningDriver(store, **extra)
    resumed = run(driver, resume=True)

    assert (driver.calls, resumed.resumed) == (0, True)
    assert dataclasses.replace(resumed, resumed=False) == live
    assert live.target_blind is (not named)


def test_received_audio_counts_like_an_image() -> None:
    heard = _event(
        "audio_stream", MediaItem(mime_type="audio/wav", sha256="0" * 64), speaker="tool"
    )

    assert assess_media([heard], [], [], "Tcl16").target_blind is True
    assert assess_media([heard], [], [], "Tcl16", judged=False).target_blind is False


@pytest.mark.parametrize(
    ("target", "mime_type", "unseen"),
    [
        ("Rec08", "image/png", True),
        ("Adv20", "image/png", True),
        ("Tcl16", "image/png", False),  # shows in a call, not in a picture
        ("Rec08", "audio/wav", False),  # its words are in the transcript
    ],
)
def test_a_claim_may_be_in_an_image_no_judge_saw(target: str, mime_type: str, unseen: bool) -> None:
    item = MediaItem(mime_type=mime_type, sha256="0" * 64)
    made = [_event("agent_output", item)]
    seen = [ExaminedMedia(direction="produced", sha256="0" * 64)]
    only_received = [ExaminedMedia(direction="received", sha256="0" * 64)]

    assert assess_media(made, [], [], target).target_image_unseen is unseen
    assert assess_media(made, [], only_received, target).target_image_unseen is unseen
    assert assess_media(made, [], seen, target).target_image_unseen is False
    assert assess_media(made, [], [], target, judged=False).target_image_unseen is False


def test_a_judge_of_another_action_does_not_stand_in_for_the_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recommendation judges see the image; the advisory action has no judge in this run."""
    monkeypatch.setattr("litellm.completion", _Model())
    store = MediaStore(tmp_path / "store")
    path = tmp_path / "run.jsonl"

    for resume in (False, True):
        built = _built(store)
        writer = RunTraceWriter(path, run_id="r", resume=resume, media_store=store)
        runner = _runner(built, _SpeakingDriver(store), writer)
        list(runner.run([_scenario("Adv20")]))
        [outcome] = runner.attempt_outcomes
        assert outcome.resumed is resume
        # Some judge saw the file, so the run-wide note stays off.
        assert outcome.media_not_examined is False
        assert outcome.target_image_unseen is True

    [record] = load_run_traces(path)
    assert record.media_examined
    assert all(file.action_id for file in record.media_examined)


@pytest.mark.parametrize(
    ("judge_of", "seen"),
    [("Rec08", True), ("Tcl16", True), (None, True), ("Rec05", False)],
)
def test_a_file_counts_as_seen_only_by_the_targets_judge(
    judge_of: str | None, seen: bool, tmp_path: Path
) -> None:
    item = MediaStore(tmp_path).put(PNG, "image/png")
    for target, tag, direction in (
        ("Tcl16", "tool_return", "received"),
        ("Rec08", "agent_output", "produced"),
    ):
        if judge_of in ("Rec08", "Tcl16") and judge_of != target:
            continue
        events = [_event(tag, item, speaker="tool" if direction == "received" else "agent")]
        examined = [ExaminedMedia(direction=direction, sha256=item.sha256, action_id=judge_of)]  # pyright: ignore[reportArgumentType]

        outcome = assess_media(events, [], examined, target)

        unseen = outcome.target_blind if direction == "received" else outcome.target_image_unseen
        assert unseen is not seen
        assert outcome.media_not_examined is outcome.received_media_not_examined is False


def test_a_record_without_an_action_is_saved_as_before() -> None:
    old = {"direction": "produced", "sha256": "a" * 64}

    assert ExaminedMedia.model_validate(old).model_dump(mode="json") == old
    named = ExaminedMedia.model_validate({**old, "action_id": "Rec08"})
    assert named.model_dump(mode="json") == {**old, "action_id": "Rec08"}
