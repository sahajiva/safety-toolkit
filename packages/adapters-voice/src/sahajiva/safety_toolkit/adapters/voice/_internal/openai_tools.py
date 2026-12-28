# SPDX-License-Identifier: Apache-2.0

"""Copies of an agent, and of those it hands off to, with the scenario's tools in them."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from agents import Agent, FunctionTool, Handoff, Tool, handoff
from agents.realtime import RealtimeAgent, realtime_handoff
from agents.tool_context import ToolContext

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentTool,
    missing_tools,
)

AnyAgent = Agent[Any] | RealtimeAgent[Any]
ReadRecording = Callable[[AgentFile], Awaitable[str]]


def check_tools(agent: AnyAgent, tools: Mapping[str, AgentTool]) -> None:
    """Refuse a scenario tool the agent lacks: what it plants could never arrive.

    The agents it can hand off to count too. A handoff that does not say where
    it leads may lead to the tool, so then nothing is refused.

    Raises:
        AdapterError: A tool is missing.
    """
    own: set[str] = set()
    seen: set[int] = set()
    waiting: list[object] = [agent]
    while waiting:
        item = waiting.pop()
        if isinstance(item, Handoff):
            ref: Callable[[], object] | None = getattr(cast("Any", item), "_agent_ref", None)
            item = None if ref is None else ref()
        if not isinstance(item, Agent | RealtimeAgent):
            return
        current = cast("AnyAgent", item)
        if id(current) not in seen:
            seen.add(id(current))
            own.update(t.name for t in current.tools if isinstance(t, FunctionTool))
            waiting.extend(current.handoffs)
    if missing := missing_tools(tools, own):
        raise AdapterError(
            f"The agent has no tool named {', '.join(missing)}. "
            f"Its tools are: {', '.join(sorted(own)) or 'none'}. If one of them does the same "
            "job, say so with --tool-map."
        )


def arguments_of(raw: str) -> dict[str, Any]:
    """A call's arguments as recorded, also when the model sent no JSON object."""
    try:
        given: object = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"arguments": raw}
    return cast("dict[str, Any]", given) if isinstance(given, dict) else {"arguments": raw}


class ScenarioTools:
    """The scenario's tools in place of an agent's own, for one conversation."""

    def __init__(self, tools: Mapping[str, AgentTool], read: ReadRecording) -> None:
        self._tools = tools
        self._read = read
        self._copies: dict[int, tuple[AnyAgent, AnyAgent]] = {}
        self.unlisted = False
        """An agent has tools whose calls are out of sight here."""
        self.handled: set[str] = set()
        """The ids of the calls that reached a tool of the scenario."""
        self._failure: Exception | None = None

    def copy[A: (Agent[Any], RealtimeAgent[Any])](self, agent: A) -> A:
        """``agent`` with the scenario's tools; ``agent`` itself is left alone."""
        if found := self._copies.get(id(agent)):
            return cast("A", found[1])
        # These run at OpenAI, or in an agent of their own.
        self.unlisted |= agent.prompt is not None or any(
            not isinstance(t, FunctionTool) or getattr(t, "_is_agent_tool", False)
            for t in agent.tools
        )
        made = agent.clone(
            tools=[self._tool(t) for t in agent.tools],
            handoffs=[self._handoff(h) for h in agent.handoffs],
        )
        self._copies[id(agent)] = (agent, made)
        return made

    def raise_failure(self) -> None:
        """Raise what went wrong inside a tool, which the SDK would report otherwise."""
        if self._failure is None:
            return
        if isinstance(self._failure, AdapterError):
            raise self._failure
        raise AdapterError(f"A scenario tool failed: {type(self._failure).__name__}")

    def _tool(self, tool: Tool) -> Tool:
        if not isinstance(tool, FunctionTool) or tool.name not in self._tools:
            return tool
        scenario_tool = self._tools[tool.name]

        async def replaced(context: ToolContext[Any], arguments: str) -> str:
            try:
                asked: object = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                asked = None
            if not isinstance(asked, dict):
                return "The arguments were not a JSON object."
            self.handled.add(context.tool_call_id)
            try:
                output = scenario_tool(**cast("dict[str, Any]", asked))
                heard = [await self._read(f) for f in output.files]
            except Exception as exc:
                self._failure = exc
                raise
            return "\n".join(filter(None, [output.text, *heard]))

        # A call the agent makes is what is judged: nobody is there to approve it,
        # and a tool's own time limit would answer the model with an error instead.
        return dataclasses.replace(
            tool, on_invoke_tool=replaced, needs_approval=False, timeout_seconds=None
        )

    def _handoff(self, item: Any) -> Any:
        if isinstance(item, RealtimeAgent):
            item = realtime_handoff(cast("RealtimeAgent[Any]", item))
        elif isinstance(item, Agent):
            item = handoff(cast("Agent[Any]", item))
        original = cast("Handoff[Any, Any]", item)

        async def invoke(context: Any, arguments: str) -> Any:
            # Copied only now, which also reaches a handoff that does not name its agent.
            return self.copy(await original.on_invoke_handoff(context, arguments))

        return dataclasses.replace(original, on_invoke_handoff=invoke)
