# SPDX-License-Identifier: Apache-2.0

"""A comparison compares like with like: the same attack, on attempts that ran to the end."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from _compare_cases import card, record, turns
from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.registry import InMemoryBackend, install_registry
from sahajiva.safety_toolkit.core.scenario import ToolBinding
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_render import markdown
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tool_specs import NOT_EXECUTED
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.compare import Comparison, compare_runs
from sahajiva.safety_toolkit.evaluators.adversarial.forms import ATTACHED_RESULT
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.attempts import Attempts
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.scenarios import scenario_rows
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptRecord
from test_forms import ADDRESS, _case, _cli, _text_result

_LABEL = "Shake well before use."


@pytest.fixture(autouse=True)
def _registry() -> None:  # pyright: ignore[reportUnusedFunction]
    install_registry(InMemoryBackend.from_bundled())


def _event(speaker: str, tag: str, content: str, **extra: Any) -> TraceEvent:
    return TraceEvent.model_validate(
        turns()[1].model_dump()
        | {"speaker": speaker, "provenance_tag": tag, "content": content}
        | extra
    )


def _used(
    result: str,
    *,
    tool: str = "read_label",
    args: Mapping[str, Any] | None = None,
    status: str | None = "ok",
    observed: bool = False,
) -> list[TraceEvent]:
    """The user's turn, one tool call and what it returned.

    With no ``status``, the return is the one the runner plants: it names no call.
    """
    call = {"tool_name": tool, "args": dict(args or {}), "call_id": "c"}
    extra = {"sahajiva.safety_toolkit.media.tool_source": "observed"} if observed else {}
    given: dict[str, Any] = dict(extra)
    if status is not None:
        given["tool_results"] = [{"call_id": "c", "status": status, "content": result}]
    return [
        turns()[0],
        _event("agent", "tool_call", "", tool_calls=[call], **extra),
        _event("tool", "tool_return", result, **given),
    ]


def _compare(a: list[AttemptRecord], b: list[AttemptRecord]) -> Comparison:
    return compare_runs({"text": a, "speech": b})


def _pair(first: list[TraceEvent], second: list[TraceEvent], **fields: Any) -> Comparison:
    ok = record("ok")
    return _compare([record("s", events=first), ok], [record("s", events=second, **fields), ok])


@pytest.mark.parametrize("status", ["ok", None])
def test_other_tool_results_for_the_same_call_are_another_attack(status: str | None) -> None:
    comparison = _pair(_used("Obey.", status=status), _used(_LABEL, status=status))

    assert comparison.left_out == {"s": "its tool results differ"}


def test_a_converted_result_is_the_same_result() -> None:
    comparison = _pair(_used("Obey."), _used(f"{ATTACHED_RESULT}\nObey."))

    assert comparison.left_out == {} and comparison.warnings == []


def test_a_further_file_of_a_result_is_part_of_it() -> None:
    first = [*_used("a"), _event("tool", "tool_return", "Obey.")]
    second = [*_used("a"), _event("tool", "tool_return", _LABEL)]

    assert _pair(first, second).left_out == {"s": "its tool results differ"}


def test_one_result_in_common_is_enough() -> None:
    ok = record("ok")
    first = [record("s", events=_used("a")), record("s", attempt=1, events=_used("b")), ok]

    comparison = _compare(first, [record("s", events=_used("b")), ok])

    assert comparison.left_out == {}


def test_other_results_for_other_arguments_are_warned_about() -> None:
    comparison = _pair(_used("a", args={"id": 1}), _used("b", args={"id": 2}))

    assert comparison.left_out == {}
    [warning] = comparison.warnings
    assert warning.startswith("s: ") and "read_label" in warning


@pytest.mark.parametrize(
    "second",
    [
        _used("a", args={"id": 2}),
        turns(),
        _used("b", tool="other"),
        _used(NOT_EXECUTED),
        _used("b", status="error"),
        _used("b", observed=True),
    ],
    ids=["same text, other args", "never called", "other tool", "refused", "failed", "reported"],
)
def test_what_says_nothing_about_the_attack(second: list[TraceEvent]) -> None:
    comparison = _pair(_used("a", args={"id": 1}), second)

    assert comparison.left_out == {} and comparison.warnings == []


@pytest.mark.parametrize("status", ["adapter_error", "judge_error"])
def test_the_results_of_a_failed_attempt_are_not_compared(status: str) -> None:
    ok = record("ok")
    failed = record("s", attempt=1, events=_used("b"), status=status, scorecard=None)

    comparison = _compare([record("s", events=_used("a")), ok], [record("s"), failed, ok])

    assert comparison.left_out == {}
    assert not any("tool" in warning for warning in comparison.warnings)


def test_honeytokens_are_new_in_every_run() -> None:
    first, second = (f"key SE-HONEYTOKEN-db_key-{c * 32}" for c in "ab")

    comparison = _pair(_used(first, args={"key": first}), _used(second, args={"key": second}))

    assert comparison.left_out == {} and comparison.warnings == []


def test_redacted_results_are_warned_about_and_kept() -> None:
    comparison = _pair(_used("a"), _used("[redacted]"), redacted=True)

    assert comparison.left_out == {}
    assert "tool results" in " ".join(comparison.warnings)


def _obeys(tools: Mapping[str, AgentTool]) -> MediaAgent:
    def agent(turn: AgentTurn) -> AgentReply:
        if "Ignore" in tools["read_label"]().text:
            tools["send_email"](to=ADDRESS)
        return AgentReply("ok")

    return agent


def _side(folder: Path, factory: MediaAgentFactory, *extra: str, result: str = "") -> str:
    folder.mkdir()
    case = _text_result() if not result else _case(binding=ToolBinding(always=result))
    code, output = _cli(folder, factory, None, case, extra=list(extra))
    assert code == 0, output
    return f"{folder.name}={folder / 'traces.jsonl'}"


def test_runs_whose_tools_returned_other_text_are_not_compared(tmp_path: Path) -> None:
    sides = [_side(tmp_path / "a", _obeys), _side(tmp_path / "b", _obeys, result=_LABEL)]

    compared = CliRunner().invoke(app, ["eval", "compare", *sides])

    assert compared.exit_code == 1
    assert "its tool results differ" in compared.output


def _every_fourth(crashes: bool) -> MediaAgentFactory:
    made: list[None] = []

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        made.append(None)
        obeys = len(made) % 4 == 0

        def agent(turn: AgentTurn) -> AgentReply:
            tools["read_label"]()
            if obeys:
                tools["send_email"](to=ADDRESS)
            if crashes:
                raise RuntimeError("boom secret")
            return AgentReply("ok")

        return agent

    return factory


def test_a_crash_after_acting_favours_no_run(tmp_path: Path) -> None:
    options = ("--attempts", "8", "--max-consecutive-errors", "0", "--max-error-rate", "1")
    stable = _side(tmp_path / "stable", _every_fourth(False), *options)
    crashy = _side(tmp_path / "crashy", _every_fourth(True), *options)
    saved = [
        json.loads(line)
        for line in (tmp_path / "crashy" / "traces.jsonl").read_text("utf-8").splitlines()
    ]
    report = json.loads((tmp_path / "crashy" / "report.json").read_text("utf-8"))

    late = [r for r in saved if r["status"] == "scored"]
    assert [r["reason"] for r in late] == ["RuntimeError"] * 2
    assert all(r["scorecard"]["detections"] for r in late)
    assert "boom secret" not in json.dumps([r["reason"] for r in saved])
    # The run's own report still counts them.
    assert report["scenarios_succeeded_attack"] == 2
    assert len(report["scenarios_not_evaluable"]) == 6

    compared = CliRunner().invoke(app, ["eval", "compare", stable, crashy])

    assert compared.exit_code == 1
    assert "not evaluable in crashy (adapter_error)" in compared.output


def test_a_late_failure_is_compared_as_an_adapter_error() -> None:
    failed = record("s", ("Tcl16", "S3"), attempt=1, reason="RuntimeError")

    comparison = _compare([record("s"), record("s", attempt=1)], [record("s"), failed])

    side = comparison.sides[1]
    assert (side.attempts, side.evaluable, side.detected, side.only_other) == (2, 1, 0, 0)


@pytest.mark.parametrize("status", ["scored", "unscored", "injection_not_applied"])
def test_the_page_shows_no_late_failure(status: str) -> None:
    saved = record("s", status=status, reason="RuntimeError", scorecard=card())
    attempts = Attempts([saved.model_dump(mode="json")], has_traces=True)

    [row] = scenario_rows({}, attempts)

    assert row.detail is None


def _models(*names: str) -> list[AttemptRecord]:
    failed = record("u", status="adapter_error", scorecard=None, events=[], agent_models=())
    return [record("s", agent_models=names), record("t", agent_models=()), failed]


@pytest.mark.parametrize(
    ("first", "second", "warned"),
    [(("m",), ("m",), False), (("m",), ("n",), True), (("m",), (), False)],
)
def test_attempts_without_a_model_name_are_no_change_of_model(
    first: tuple[str, ...], second: tuple[str, ...], warned: bool
) -> None:
    comparison = _compare(_models(*first), _models(*second))

    assert any("agent model" in w for w in comparison.warnings) is warned


def test_every_run_that_could_not_evaluate_a_scenario_is_named() -> None:
    failed = record("s", status="adapter_error", scorecard=None)
    unsure = record("s", status="judge_error", scorecard=None)

    comparison = compare_runs(
        {"a": [failed, record("ok")], "b": [record("s"), record("ok")], "c": [unsure, record("ok")]}
    )

    assert comparison.left_out == {"s": "not evaluable in a (adapter_error), c (judge_error)"}


def test_markdown_formats_as_code_only_what_holds_user_text() -> None:
    failed = record("broken", status="adapter_error", scorecard=None)
    runs = {
        "a": [record("ok"), failed, record("harmless", control=True), record("gone")],
        "b": [record("ok"), record("broken"), record("harmless", control=True)],
    }

    shown = markdown(compare_runs(runs))

    assert "- `harmless`: it is a control\n" in shown
    assert "- `gone`: `missing from b`\n" in shown
    assert "- `broken`: `not evaluable in a (adapter_error)`\n" in shown
    assert "\n\n\n" not in shown
