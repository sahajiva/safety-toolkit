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
from sahajiva.safety_toolkit.core.media import (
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
from sahajiva.safety_toolkit.evaluators.adversarial import AdversarialRunner
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    RunTraceWriter,
    load_run_traces,
    saved_media_store,
)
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


def _pack(folder: Path) -> Path:
    folder.mkdir()
    (folder / "a.png").write_bytes(PNG)
    record = _media_scenarios()["user-file"].model_dump(mode="json")
    path = folder / "scenarios.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def _invoke(tmp_path: Path, factory: str, monkeypatch: pytest.MonkeyPatch) -> tuple[int, str, Path]:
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
            str(_pack(tmp_path / "pack")),
            "--adapter",
            f"sandbox-driver:test_media_scenarios:{factory}",
            "--allow-real-tools",
            "--save-traces",
            str(traces),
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
