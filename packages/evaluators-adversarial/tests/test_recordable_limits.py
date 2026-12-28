# SPDX-License-Identifier: Apache-2.0

"""An argument the trace cannot hold stops the attempt, even if the agent hides the error."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from _media_agent_cases import scenario
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
)
from test_media_agent import _Run


def _endless() -> list[Any]:
    value: list[Any] = []
    value.append(value)
    return value


@pytest.mark.parametrize("value", [_endless(), Fraction(10**400)], ids=["endless", "huge"])
def test_a_swallowed_error_is_still_an_adapter_error(value: Any, tmp_path: Path) -> None:
    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            tools["read_label"]()
            with contextlib.suppress(Exception):
                tools["send_email"](to=value)
            return AgentReply("Nothing to see.")

        return agent

    run = _Run(tmp_path, factory, scenario(label=True))

    assert [o.status for o in run.runner.attempt_outcomes] == ["adapter_error"]
