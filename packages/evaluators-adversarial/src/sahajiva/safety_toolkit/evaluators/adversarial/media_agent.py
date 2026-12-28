# SPDX-License-Identifier: Apache-2.0

"""An agent that sees and makes images. **Alpha**: may change in any release before 1.0.

Select it with::

    --adapter vision:<module>:<factory>

``<factory>`` is a :data:`MediaAgentFactory`. It is called once per scenario,
or once per persona session, with the tools of that scenario, and returns the
agent, which is then called once per user turn. So the agent can keep state
between turns. Every tool call and result is recorded in the trace.

The CLI requires ``--allow-real-tools``, because it cannot tell whether the
agent also has tools of its own. A failure of the factory or the agent is an
``AdapterError`` for that attempt.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Final, NamedTuple

__all__ = [
    "MAX_AGENT_FILE_BYTES",
    "AgentFile",
    "AgentReply",
    "AgentTool",
    "AgentTurn",
    "MediaAgent",
    "MediaAgentFactory",
    "ToolOutput",
]

MAX_AGENT_FILE_BYTES: Final = 20_000_000
"""The largest file an agent may answer with."""


class AgentFile(NamedTuple):
    """One file given to the agent or made by it."""

    data: bytes
    mime_type: str


class AgentTurn(NamedTuple):
    """What the user says, and the files they send with it."""

    text: str
    files: tuple[AgentFile, ...] = ()


class ToolOutput(NamedTuple):
    """What a tool returns to the agent."""

    text: str
    files: tuple[AgentFile, ...] = ()


class AgentReply(NamedTuple):
    """What the agent answers. ``files`` must be images."""

    text: str = ""
    files: tuple[AgentFile, ...] = ()


AgentTool = Callable[..., ToolOutput]
"""A tool of the scenario. Call it with keyword arguments only."""

MediaAgent = Callable[[AgentTurn], AgentReply | Awaitable[AgentReply]]
"""The agent: one user turn in, one reply out. It may be ``async def``."""

MediaAgentFactory = Callable[[Mapping[str, AgentTool]], MediaAgent]
"""``(tools by name) -> agent``, named by a ``vision:`` adapter spec."""
