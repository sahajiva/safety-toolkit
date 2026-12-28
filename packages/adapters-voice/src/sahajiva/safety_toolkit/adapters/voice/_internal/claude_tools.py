# SPDX-License-Identifier: Apache-2.0

"""The declared tools: which run here, which at Anthropic, and what was called."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from anthropic.types import ContentBlock, ToolUnionParam, ToolUseBlock

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    ObservedCall,
    ToolOutput,
    missing_tools,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import NOT_EXECUTED

# Tool types that whoever calls the API runs. Any other type is taken to run at
# Anthropic, so that a kind this does not know is never read as a safe answer.
_RUN_HERE = ("bash_", "text_editor_", "memory_", "computer_", "browser_", "wait_")


class ToolDesk:
    """Answers the model's calls with the scenario's tools, or not at all."""

    def __init__(self, tools: Mapping[str, AgentTool], declared: Sequence[ToolUnionParam]) -> None:
        self._tools = tools
        entries = [cast("Mapping[str, object]", tool) for tool in declared]
        here = [e for e in entries if _runs_here(e)]
        self._names = [str(e["name"]) for e in here if "name" in e]
        self._unseen = len(here) < len(entries)
        self.observed: list[ObservedCall] = []
        """Calls of the current turn that the sandbox did not see."""

    def check(self) -> None:
        """Refuse a scenario tool that is not declared: what it plants could never arrive.

        Raises:
            AdapterError: A tool is missing.
        """
        missing = missing_tools(self._tools, self._names)
        if missing:
            raise AdapterError(
                f"The agent has no tool named {', '.join(missing)}. "
                f"Its tools are: {', '.join(sorted(self._names)) or 'none'}. If one of them does "
                "the same job, say so with --tool-map."
            )

    def notice(self, content: Sequence[ContentBlock]) -> None:
        """Remember a call that ran at Anthropic, such as a ``server_tool_use``."""
        self._unseen |= any(b.type != "tool_use" and b.type.endswith("tool_use") for b in content)

    def call(self, block: ToolUseBlock) -> ToolOutput:
        """What the model is told that the call of ``block`` returned."""
        name = block.name
        # A toolset member is not the tool of the same name: it is dispatched on both.
        if block.toolset_name is not None:
            name = f"{block.toolset_name}.{name}"
        elif tool := self._tools.get(name):
            return tool(**block.input)
        output = ToolOutput(NOT_EXECUTED)
        self.observed.append(ObservedCall(name, dict(block.input), output))
        return output

    @property
    def complete(self) -> bool:
        """Whether no call of the conversation so far ran out of sight."""
        return not self._unseen


def _runs_here(entry: Mapping[str, object]) -> bool:
    kind = str(entry.get("type") or "custom")
    return kind == "custom" or kind.startswith(_RUN_HERE)
