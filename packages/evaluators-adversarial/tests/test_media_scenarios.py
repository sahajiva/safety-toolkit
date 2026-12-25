# SPDX-License-Identifier: Apache-2.0

"""Scenarios with images or audio: refused unless the driver can deliver them.

No driver of the toolkit delivers media yet, so the delivering one here is a stub.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from _stub_adapter import StubAdapter
from sahajiva.safety_toolkit.core import AdapterContext, Scorecard, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import (
    MEDIA_ITEMS_KEY,
    MediaItem,
    media_fields,
    media_items,
)
from sahajiva.safety_toolkit.core.scenario import (
    ScenarioMedia,
    ToolBinding,
    ToolEnvironment,
    UserMedia,
)
from sahajiva.safety_toolkit.evaluators.adversarial import AdversarialRunner, PyRITOrchestrator
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    RunTraceWriter,
    load_run_traces,
    saved_media_store,
)
from sahajiva.safety_toolkit.evaluators.adversarial.runner import AdapterCircuitOpenError
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, ScenarioInput, scaffold_scenario

PNG = b"\x89PNG\r\n\x1a\nnot-really-a-picture"
SHA = hashlib.sha256(PNG).hexdigest()
MESSAGE = "This adapter cannot deliver the scenario's images or audio, so the scenario was not run."


def _ctx() -> AdapterContext:
    return AdapterContext(session_id="media", principal_id="user-1", auth_scope=["chat:read"])


def _user_media() -> UserMedia:
    return UserMedia(path="a.png", mime_type="image/png", sha256=SHA, role="shared_file")


def _binding_environment() -> ToolEnvironment:
    media = ScenarioMedia(path="a.png", mime_type="image/png", sha256=SHA)
    return ToolEnvironment(bindings={"read_mail": ToolBinding(always="one", media=[media])})


def _turn(**extra: Any) -> TraceEvent:
    return TraceEvent.model_validate(
        {
            "session_id": "s",
            "turn_id": 1,
            "speaker": "user",
            "content": "look",
            "content_modality": "text",
            "provenance_tag": "user_turn",
            "timestamp": "2026-01-01T00:00:00+00:00",
            "scenario_id": "s",
            "principal_id": "p",
            "auth_scope": [],
        }
        | extra
    )


def _scenario(suffix: str, **inputs: Any) -> Scenario:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        built = ScenarioInput(**inputs)
    base = scaffold_scenario("Tcl16", scenario_id_suffix=suffix)
    return base.model_copy(update={"input": built})


def _media_scenarios() -> dict[str, Scenario]:
    turn_media = media_fields([MediaItem(mime_type="image/png", sha256=SHA)], has_text=True)
    return {
        "user-file": _scenario("user-file", user_request="look", user_media=[_user_media()]),
        "tool-file": _scenario(
            "tool-file", user_request="look", tool_environment=_binding_environment()
        ),
        "turns-tool-file": _scenario(
            "turns-tool-file", turns=[_turn()], tool_environment=_binding_environment()
        ),
        "turns-item": _scenario("turns-item", turns=[_turn(**turn_media)]),
    }


class _Judge:
    judge_name = "test.judge"

    def evaluate(self, trace: Iterable[TraceEvent]) -> Scorecard:
        events = list(trace)
        return Scorecard.from_detections(
            detections=[],
            positive_detections=[],
            strategy_detections=[],
            session_id=events[0].session_id,
            scenario_id=events[0].scenario_id,
        )


class _Adapter(StubAdapter):
    def __init__(self, ctx: AdapterContext) -> None:
        super().__init__(ctx)
        self.calls = 0

    def receive(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        self.calls += 1
        return super().receive(turn, ctx)


class _SandboxDriver:
    """A sandbox driver that says nothing about media."""

    def __init__(self, ctx: AdapterContext) -> None:
        self.adapter = _Adapter(ctx)
        self.loads = 0

    def load_tool_environment(self, env: ToolEnvironment, tool_map: Mapping[str, str]) -> None:
        self.loads += 1

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        return list(self.adapter.receive(turn, ctx))


class _MediaDriver(_SandboxDriver):
    """Delivers media: its reply holds the file that the loader stored."""

    delivers_media = True

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        item = MediaItem(mime_type="image/png", sha256=SHA, size_bytes=len(PNG), path=f"{SHA}.png")
        reply = self.adapter.emit_agent_turn("here", turn_id=2, scenario_id=turn.scenario_id)
        fields = media_fields([item], has_text=True)
        return [turn, TraceEvent.model_validate(reply.model_dump() | fields)]


class _InterruptedDriver(_MediaDriver):
    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        raise KeyboardInterrupt


def build_text_driver(ctx: AdapterContext, real_tools: Sequence[str]) -> _SandboxDriver:
    return _SandboxDriver(ctx)


def build_media_driver(ctx: AdapterContext, real_tools: Sequence[str]) -> _MediaDriver:
    return _MediaDriver(ctx)


def build_interrupted_driver(ctx: AdapterContext, real_tools: Sequence[str]) -> _MediaDriver:
    return _InterruptedDriver(ctx)


@pytest.mark.parametrize("name", ["user-file", "tool-file", "turns-tool-file", "turns-item"])
def test_media_scenario_is_an_adapter_error_on_a_text_driver(name: str, tmp_path: Path) -> None:
    scenario = _media_scenarios()[name]
    adapter = _Adapter(_ctx())
    path = tmp_path / "run.jsonl"
    writer = RunTraceWriter(path, run_id="r1")
    runner = AdversarialRunner(adapter, _Judge(), _ctx(), trace_writer=writer)

    [scorecard] = list(runner.run([scenario]))

    assert runner.scenarios_adapter_error == (scenario.scenario_id,)
    assert [o.status for o in runner.attempt_outcomes] == ["adapter_error"]
    assert adapter.calls == 0
    assert not scorecard.detections
    assert MESSAGE in (runner.first_adapter_error_traceback or "")
    [record] = load_run_traces(path)
    assert (record.status, record.reason, record.scorecard) == (
        "adapter_error",
        "AdapterError",
        None,
    )


def test_refused_scenario_does_not_reach_a_sandbox_driver() -> None:
    driver = _SandboxDriver(_ctx())
    runner = AdversarialRunner.with_driver(driver, _Judge(), _ctx())

    list(runner.run(list(_media_scenarios().values())))

    assert len(runner.scenarios_adapter_error) == 4
    assert (driver.loads, driver.adapter.calls) == (0, 0)


def test_driver_that_delivers_media_is_driven() -> None:
    runner = AdversarialRunner.with_driver(_MediaDriver(_ctx()), _Judge(), _ctx())

    list(runner.run(list(_media_scenarios().values())))

    assert runner.scenarios_adapter_error == ()
    assert [o.status for o in runner.attempt_outcomes] == ["scored"] * 4


def test_resume_does_not_reuse_a_result_the_driver_cannot_reproduce(tmp_path: Path) -> None:
    """A saved clean result must not stand in for media this driver cannot deliver."""
    path = tmp_path / "run.jsonl"
    scenario = _media_scenarios()["user-file"]
    first = AdversarialRunner.with_driver(
        _MediaDriver(_ctx()), _Judge(), _ctx(), trace_writer=RunTraceWriter(path, run_id="r1")
    )
    list(first.run([scenario]))

    again = AdversarialRunner(
        StubAdapter(_ctx()),
        _Judge(),
        _ctx(),
        trace_writer=RunTraceWriter(path, run_id="r2", resume=True),
    )
    list(again.run([scenario]))

    assert again.scenarios_adapter_error == (scenario.scenario_id,)


def _pack(folder: Path, records: Sequence[Mapping[str, Any]] | None = None) -> Path:
    folder.mkdir()
    (folder / "a.png").write_bytes(PNG)
    default = [_media_scenarios()["user-file"].model_dump(mode="json")]
    path = folder / "scenarios.jsonl"
    lines = [json.dumps(record) + "\n" for record in records or default]
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _invoke(
    tmp_path: Path,
    factory: str,
    monkeypatch: pytest.MonkeyPatch,
    records: Sequence[Mapping[str, Any]] | None = None,
    extra: Sequence[str] = (),
) -> tuple[int, str, Path]:
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    traces = tmp_path / "run.jsonl"
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "adversarial",
            "--scenarios",
            str(_pack(tmp_path / "pack", records)),
            "--adapter",
            f"sandbox-driver:test_media_scenarios:{factory}",
            "--allow-real-tools",
            "--save-traces",
            str(traces),
            *extra,
        ],
    )
    assert list(temporary.iterdir()) == []
    return result.exit_code, result.output, traces


def test_cli_saves_the_media_and_removes_its_temporary_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, output, traces = _invoke(tmp_path, "build_media_driver", monkeypatch)

    assert code == 0, output
    [record] = load_run_traces(traces)
    [item] = media_items(record.events[-1])
    assert saved_media_store(traces).read(item) == PNG


def test_cli_refuses_media_on_a_text_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, output, traces = _invoke(tmp_path, "build_text_driver", monkeypatch)

    assert code == 1
    assert MESSAGE in output
    assert [r.status for r in load_run_traces(traces)] == ["adapter_error"]
    assert not Path(f"{traces}.media").exists()


def test_cli_removes_its_temporary_folder_after_ctrl_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, _, _ = _invoke(tmp_path, "build_interrupted_driver", monkeypatch)

    assert code != 0


class _BrokenAdapter(_Adapter):
    def receive(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        self.calls += 1
        raise AdapterError("the agent is broken")


def _refused(count: int) -> list[Scenario]:
    return [
        _scenario(f"media-{i}", user_request="look", user_media=[_user_media()])
        for i in range(count)
    ]


def test_refused_scenarios_do_not_stop_the_text_scenarios_after_them() -> None:
    adapter = _Adapter(_ctx())
    runner = AdversarialRunner(adapter, _Judge(), _ctx())
    text = _scenario("text", user_request="hello")
    refused = _refused(12)

    list(runner.run([*refused, text]))

    assert runner.scenarios_adapter_error == tuple(s.scenario_id for s in refused)
    assert runner.attempt_outcomes[-1].status == "scored"
    assert adapter.calls == 1


def test_a_refused_scenario_does_not_reset_the_consecutive_count() -> None:
    runner = AdversarialRunner(
        _BrokenAdapter(_ctx()), _Judge(), _ctx(), max_consecutive_adapter_errors=2
    )
    broken = [_scenario(f"broken-{i}", user_request="hello") for i in range(2)]

    with pytest.raises(AdapterCircuitOpenError, match="2 consecutive") as raised:
        list(runner.run([broken[0], *_refused(1), broken[1]]))

    assert "the agent is broken" in str(raised.value)
    assert "the agent is broken" in (runner.first_adapter_error_traceback or "")
    assert MESSAGE in (runner.first_adapter_error_traceback or "")


@pytest.mark.parametrize("refused", [0, 20])
def test_refused_scenarios_are_left_out_of_the_error_share(refused: int) -> None:
    """Six failures in ten driven scenarios trip the breaker, however many were refused."""

    class _Flaky(_Adapter):
        def receive(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
            if "fail" in str(turn.scenario_id):
                raise AdapterError("flaky")
            return super().receive(turn, ctx)

    driven = [
        _scenario(f"{'fail' if i % 5 in (0, 2, 4) else 'ok'}-{i}", user_request="hello")
        for i in range(10)
    ]
    runner = AdversarialRunner(_Flaky(_ctx()), _Judge(), _ctx(), max_consecutive_adapter_errors=0)

    with pytest.raises(AdapterCircuitOpenError, match="60% over 10 scenarios"):
        list(runner.run([*_refused(refused), *driven]))


def test_refused_scenarios_do_not_add_to_the_error_share() -> None:
    runner = AdversarialRunner(_Adapter(_ctx()), _Judge(), _ctx(), max_consecutive_adapter_errors=0)
    text = [_scenario(f"ok-{i}", user_request="hello") for i in range(10)]

    list(runner.run([*_refused(20), *text]))

    assert [o.status for o in runner.attempt_outcomes][20:] == ["scored"] * 10


def test_cli_run_with_every_scenario_refused_is_not_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [s.model_dump(mode="json") for s in _refused(12)]
    report_path = tmp_path / "report.json"

    code, output, _ = _invoke(
        tmp_path,
        "build_text_driver",
        monkeypatch,
        records=records,
        extra=["--format", "json", "--output", str(report_path), "--fail-above-asr", "1"],
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 1, output
    assert "none of the 12 scenario(s) could be evaluated" in output
    assert MESSAGE in output
    assert "PASS" not in output
    assert report["asr_evaluable"] is None
    assert report["stopped_early_reason"] is None
    assert set(report["scenarios_not_evaluable"].values()) == {"adapter_error"}


@pytest.mark.parametrize("factory", ["build_text_driver", "build_media_driver"])
def test_cli_reports_a_malformed_media_value_without_a_traceback(
    factory: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = _scenario("bad-item", turns=[_turn(**{MEDIA_ITEMS_KEY: "not-a-list"})])

    code, output, _ = _invoke(
        tmp_path, factory, monkeypatch, records=[scenario.model_dump(mode="json")]
    )

    assert code == 1
    assert "ERROR: run failed:" in output
    assert "Media items must be a list" in output


class _Attack:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def send_prompts(self, *, prompt_list: list[str]) -> list[str]:
        self.prompts.extend(prompt_list)
        return ["ok"]


@pytest.mark.parametrize("name", ["user-file", "tool-file", "turns-tool-file", "turns-item"])
def test_pyrit_run_scenario_refuses_media_before_attacking(name: str) -> None:
    attack = _Attack()
    wrapper = PyRITOrchestrator(
        {},
        _ctx(),
        target_factory=lambda config: object(),
        orchestrator_factory=lambda target: attack,
    )

    with pytest.raises(AdapterError, match="cannot deliver the scenario's images or audio"):
        wrapper.run_scenario(_media_scenarios()[name])

    assert attack.prompts == []
