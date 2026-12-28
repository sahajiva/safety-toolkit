# SPDX-License-Identifier: Apache-2.0

"""Putting the scenario's tools in place of an agent's own."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from livekit.agents import Agent, RunContext, llm
from livekit.agents.utils import is_given
from pydantic_core import to_jsonable_python

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentTool,
    missing_tools,
)

ReadRecording = Callable[[AgentFile], Awaitable[str]]


def check_tools(agent: Agent, tools: Mapping[str, AgentTool]) -> None:
    """Refuse a scenario tool the agent lacks: what it plants could never arrive.

    Raises:
        AdapterError: A tool is missing.
    """
    own = llm.ToolContext(agent.tools).function_tools
    missing = missing_tools(tools, own)
    if missing:
        raise AdapterError(
            f"The agent has no tool named {', '.join(missing)}. "
            f"Its tools are: {', '.join(sorted(own)) or 'none'}. If one of them does the same "
            "job, say so with --tool-map."
        )


def unlisted_tools(agent: Agent, *, started: bool) -> bool:
    """Whether ``agent`` can use tools whose calls or names are out of sight here.

    Provider tools run at the provider, and MCP servers are asked only by the
    session. Before an agent has ``started``, its toolsets may still be empty.
    """
    if is_given(agent.mcp_servers) and agent.mcp_servers:
        return True
    if llm.ToolContext(agent.tools).provider_tools:
        return True
    return not started and any(
        isinstance(t, llm.Toolset) and type(t) is not llm.Toolset for t in agent.tools
    )


def replacements(
    agent: Agent, tools: Mapping[str, AgentTool], read: ReadRecording
) -> dict[str, Callable[..., Awaitable[str]]]:
    """A ``mock_tools`` mapping for the tools that both ``agent`` and the scenario have."""
    own = llm.ToolContext(agent.tools).function_tools
    return {
        name: _replacement(own[name], scenario_tool, read)
        for name, scenario_tool in tools.items()
        if name in own
    }


def _replacement(
    real: llm.FunctionTool[Any, Any] | llm.RawFunctionTool[Any, Any],
    scenario_tool: AgentTool,
    read: ReadRecording,
) -> Callable[..., Awaitable[str]]:
    signature = inspect.signature(real)
    raw = isinstance(real, llm.RawFunctionTool)

    async def replaced(*args: object, **kwargs: object) -> str:
        given = signature.bind(*args, **kwargs).arguments
        asked = {k: v for k, v in given.items() if not isinstance(v, RunContext)}
        if raw:
            asked = cast("dict[str, Any]", asked.get("raw_arguments", {}))
        output = scenario_tool(**to_jsonable_python(asked))
        heard = [await read(f) for f in output.files]
        return "\n".join(filter(None, [output.text, *heard]))

    # LiveKit passes a mock only the parameters its signature declares.
    cast("Any", replaced).__signature__ = signature
    return replaced
