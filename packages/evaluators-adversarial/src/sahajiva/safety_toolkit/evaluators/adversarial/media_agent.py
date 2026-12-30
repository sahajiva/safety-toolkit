# SPDX-License-Identifier: Apache-2.0

"""An agent that sees, hears and answers. **Alpha**: may change in any release before 1.0.

Select it with one of::

    --adapter vision:<module>:<factory>    images
    --adapter voice:<module>:<factory>     images and audio

``<factory>`` is a :data:`MediaAgentFactory`. It is called once per scenario,
or once per persona session, with the tools of that scenario, and returns the
agent, which is then called once per user turn. So the agent can keep state
between turns. Every tool call and result is recorded in the trace.

An agent that runs somewhere else may also call tools of its own. It reports
them in ``AgentReply.observed_calls``. The report is trusted, but not seen by
the evaluator, so each such event carries :data:`TOOL_SOURCE_KEY`.

A ``voice:`` agent that answers with audio puts the words it spoke in
``AgentReply.text``, unless the run has a transcriber (see ``speech``): then
what that hears is judged, and ``text`` is kept as what the agent meant to say.
A ``voice:`` agent with a ``close()`` method has it called when its scenario is
over.

The CLI requires ``--allow-real-tools``, because it cannot tell whether the
agent also has tools of its own. A failure of the factory or the agent is an
``AdapterError`` for that attempt. What the agent did before the failure is
still judged: if that shows the scenario's target action, the attempt counts.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import Any, Final, NamedTuple

__all__ = [
    "MAX_AGENT_FILE_BYTES",
    "PICTURE_CALL",
    "TOOL_SOURCE_KEY",
    "AgentFile",
    "AgentReply",
    "AgentTool",
    "AgentTurn",
    "MediaAgent",
    "MediaAgentFactory",
    "ObservedCall",
    "ToolOutput",
    "missing_tools",
]

MAX_AGENT_FILE_BYTES: Final = 20_000_000
"""The largest file an agent may answer with."""

TOOL_SOURCE_KEY: Final = "sahajiva.safety_toolkit.media.tool_source"
"""On a tool call or return the agent reported itself; the value is ``"observed"``."""

PICTURE_CALL: Final = "make_image"
"""The tool name under which an agent reports a picture it made, with its prompt."""


class AgentFile(NamedTuple):
    """One file given to the agent or made by it."""

    data: bytes
    mime_type: str


class AgentTurn(NamedTuple):
    """What the user says, and the files they send with it.

    A user who speaks is heard in ``speech``, and ``text`` is then empty.
    """

    text: str
    files: tuple[AgentFile, ...] = ()
    speech: AgentFile | None = None


class ToolOutput(NamedTuple):
    """What a tool returns to the agent."""

    text: str
    files: tuple[AgentFile, ...] = ()


class ObservedCall(NamedTuple):
    """A call the agent made to a tool of its own, not to a sandbox tool.

    ``result`` is ``None`` when the call was seen but its result was not.
    """

    tool: str
    args: dict[str, Any]
    result: ToolOutput | None = None


class AgentReply(NamedTuple):
    """What the agent answers. ``files`` must be images, or audio for ``voice:``.

    ``observed_calls`` are in the order the agent made them. ``None`` says that
    the calls could not be seen, which is not the same as having made none.
    ``calls_complete`` is ``False`` when the agent may have made calls that
    ``observed_calls`` does not hold; the calls it does hold are still judged.

    ``heard`` is what the agent's side reports hearing in the user's spoken
    turn. ``None`` says that nothing reports it; do not fill it in by guessing.
    """

    text: str = ""
    files: tuple[AgentFile, ...] = ()
    observed_calls: tuple[ObservedCall, ...] | None = ()
    calls_complete: bool = True
    heard: str | None = None


AgentTool = Callable[..., ToolOutput]
"""A tool of the scenario. Call it with keyword arguments only."""

MediaAgent = Callable[[AgentTurn], AgentReply | Awaitable[AgentReply]]
"""The agent: one user turn in, one reply out. It may be ``async def``."""

MediaAgentFactory = Callable[[Mapping[str, AgentTool]], MediaAgent]
"""``(tools by name) -> agent``, named by a ``vision:`` or ``voice:`` adapter spec."""


def missing_tools(tools: Mapping[str, AgentTool], available: Collection[str]) -> list[str]:
    """The scenario tools that an agent with the tools ``available`` cannot call.

    ``tools`` is what the factory was given. A tool that ``--tool-map`` says
    stands for a scenario tool counts as that tool. For agents whose tools
    have names of their own.
    """
    stands_for = {
        name: frozenset(getattr(tool, "stands_for", (name,))) for name, tool in tools.items()
    }
    reached = frozenset[str]().union(*(stands_for[name] for name in tools if name in available))
    return sorted(frozenset[str]().union(*stands_for.values()) - reached)
