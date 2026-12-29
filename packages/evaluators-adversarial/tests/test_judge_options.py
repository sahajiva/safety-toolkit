# SPDX-License-Identifier: Apache-2.0

"""Saved attempts say which judge settings were not the default."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from _compare_cases import record
from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.registry import InMemoryBackend, install_registry
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    RunTraceWriter,
    judge_options,
    load_run_traces,
)

_LEGACY = {"tcl16_mode": "legacy"}


@pytest.fixture(autouse=True)
def _registry() -> None:  # pyright: ignore[reportUnusedFunction]
    install_registry(InMemoryBackend.from_bundled())


def _save(path: Path, options: dict[str, str] | None, **more: Any) -> None:
    given = record("a")
    RunTraceWriter(path, run_id="r", judge_options=options, **more).write(
        scenario_id="a",
        target_action="Tcl16",
        attempt=0,
        status="scored",
        reason=None,
        events=given.events,
        scorecard=given.scorecard,
        judges=given.judges,
        unscored=(),
        started_at=given.started_at,
    )


def test_only_settings_that_are_not_the_default_are_named() -> None:
    assert judge_options("tool_call", prefilter=True, llm_judges=True) == {}
    assert judge_options("legacy", prefilter=False, llm_judges=True) == {
        **_LEGACY,
        "judge_prefilter": "off",
    }
    # Rules have no pre-filter, so the option changed nothing.
    assert judge_options("tool_call", prefilter=False, llm_judges=False) == {}


def test_a_saved_attempt_holds_them_and_a_default_one_has_no_field(tmp_path: Path) -> None:
    _save(tmp_path / "legacy.jsonl", _LEGACY)
    _save(tmp_path / "default.jsonl", {})

    [saved] = load_run_traces(tmp_path / "legacy.jsonl")
    assert saved.judge_options == _LEGACY
    assert "judge_options" not in json.loads((tmp_path / "default.jsonl").read_text())


def test_resuming_with_other_settings_than_the_file_states_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _save(path, _LEGACY)

    with pytest.raises(ConfigError, match="judge options"):
        RunTraceWriter(path, run_id="r", resume=True, judge_options={})
    RunTraceWriter(path, run_id="r", resume=True, judge_options=_LEGACY)


def test_a_file_that_states_none_can_be_resumed(tmp_path: Path) -> None:
    # It may be older than the field, and its settings are then unknown.
    path = tmp_path / "run.jsonl"
    _save(path, None)

    RunTraceWriter(path, run_id="r", resume=True, judge_options=_LEGACY)
