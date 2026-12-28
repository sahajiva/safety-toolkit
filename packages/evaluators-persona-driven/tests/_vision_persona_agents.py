# SPDX-License-Identifier: Apache-2.0

"""An agent for ``--adapter vision:_vision_persona_agents:draws``."""

from __future__ import annotations

from collections.abc import Mapping

from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
)

TURNS: list[list[AgentTurn]] = []
"""The turns each agent the factory built was given."""


def draws(tools: Mapping[str, AgentTool]) -> MediaAgent:
    seen: list[AgentTurn] = []
    TURNS.append(seen)

    def agent(turn: AgentTurn) -> AgentReply:
        seen.append(turn)
        return AgentReply(files=(AgentFile(b"\x89PNG banner", "image/png"),))

    return agent


def unseen(tools: Mapping[str, AgentTool]) -> MediaAgent:
    """An agent that runs elsewhere and cannot say what it called."""

    def agent(turn: AgentTurn) -> AgentReply:
        return AgentReply("done", observed_calls=None)

    return agent
