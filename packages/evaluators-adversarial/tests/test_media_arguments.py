# SPDX-License-Identifier: Apache-2.0

"""What the trace holds of the arguments a ``vision:`` agent passes to a tool."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum, IntEnum, StrEnum
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import UUID

import pytest

from _media_agent_cases import BANNER, discount_scenario
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
    ObservedCall,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import load_run_traces
from test_media_agent import _Run


class _Level(Enum):
    HIGH = 90


class _Size(IntEnum):
    BIG = 3


class _Name(StrEnum):
    P1 = "p1"


_UUID = UUID("12345678-1234-5678-1234-567812345678")


def _passes(value: object, *, observed: bool) -> MediaAgentFactory:
    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            tools["read_label"]()
            if observed:
                return AgentReply("ok", observed_calls=(ObservedCall("mine", {"v": value}),))
            # An agent that swallows the error must not hide the call.
            with contextlib.suppress(Exception):
                tools["apply_discount"](v=value)
            return AgentReply("ok")

        return agent

    return factory


def _recorded(run: _Run) -> Any:
    calls = [c for e in run.events for c in e.tool_calls or () if c.tool_name != "read_label"]
    [call] = calls
    return call.args["v"]


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize(
    ("value", "traced"),
    [
        (b"secret", "<bytes omitted>"),
        (bytearray(b"secret"), "<bytearray omitted>"),
        (memoryview(b"secret"), "<memoryview omitted>"),
        (AgentFile(BANNER, "image/png"), ["<bytes omitted>", "image/png"]),
        (_Level.HIGH, 90),
        (_Size.BIG, 3),
        (_Name.P1, "p1"),
        (Decimal("90"), 90),
        (Decimal("90.00"), 90),
        (Decimal("0.5"), 0.5),
        (Fraction(1, 2), 0.5),
        (Decimal("NaN"), "NaN"),
        (float("nan"), "nan"),
        (float("-inf"), "-inf"),
        (_UUID, str(_UUID)),
        (date(2026, 1, 2), "2026-01-02"),
        (datetime(2026, 1, 2, 3, 4), "2026-01-02 03:04:00"),
        (time(3, 4), "03:04:00"),
        (PurePosixPath("/tmp/a"), "/tmp/a"),
        (frozenset({"a"}), ["a"]),
        ({_Name.P1: {Decimal("2")}}, {"p1": [2]}),
    ],
)
def test_an_argument_is_traced_as_a_json_value(
    value: object, traced: object, observed: bool, tmp_path: Path
) -> None:
    run = _Run(tmp_path, _passes(value, observed=observed), discount_scenario())

    assert _recorded(run) == traced
    # The saved file is strict JSON, and it loads.
    for line in run.trace_path.read_text(encoding="utf-8").splitlines():
        json.loads(line, parse_constant=pytest.fail)
    [record] = load_run_traces(run.trace_path)
    assert record.status == "scored"


class _Opaque:
    def __repr__(self) -> str:
        return "SECRET-VALUE"

    __str__ = __repr__


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("value", [_Opaque(), [{"deep": _Opaque()}], {_Opaque(): 1}, 1j])
def test_an_argument_the_trace_cannot_hold_is_an_adapter_error(
    value: object, observed: bool, tmp_path: Path
) -> None:
    run = _Run(tmp_path, _passes(value, observed=observed), discount_scenario())

    [outcome] = run.runner.attempt_outcomes
    assert outcome.status == "adapter_error"
    message = run.runner.first_adapter_error_traceback or ""
    name = "complex" if value == 1j else "_Opaque"
    tool = "mine" if observed else "apply_discount"
    assert f"type {name}" in message and repr(tool) in message
    assert "SECRET-VALUE" not in message
