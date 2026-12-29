# SPDX-License-Identifier: Apache-2.0

"""The voice workflow of the pipeline helper, which keeps what each run did."""

from __future__ import annotations

from collections.abc import AsyncIterator, Collection, Sequence
from typing import Any, cast

from agents import Agent, RunItem, Runner, TResponseInputItem
from agents.voice import VoiceWorkflowBase, VoiceWorkflowHelper

from sahajiva.safety_toolkit.adapters.voice._internal.openai_agent import NEEDS_APPROVAL
from sahajiva.safety_toolkit.adapters.voice._internal.openai_tools import arguments_of
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import ObservedCall, ToolOutput


class Workflow(VoiceWorkflowBase):
    """Like ``SingleAgentVoiceWorkflow``, which does not show what its runs did."""

    def __init__(self, agent: Agent[Any]) -> None:
        self._agent = agent
        self._history: list[TResponseInputItem] = []
        self.notes: list[str] = []
        """Sent after the words of the next turn."""
        self.heard: str | None = None
        """What the last run was given as the user's words."""
        self.items: Sequence[RunItem] = ()
        """What the last run did."""

    async def run(self, transcription: str) -> AsyncIterator[str]:
        if not transcription.strip():
            raise AdapterError("The agent's speech recognition heard no words in the turn.")
        self.heard = transcription
        said = "\n\n".join([transcription, *self.notes])
        self.notes = []
        result = Runner.run_streamed(
            self._agent, [*self._history, {"role": "user", "content": said}]
        )
        async for chunk in VoiceWorkflowHelper.stream_text_from(result):
            yield chunk
        if result.interruptions:
            raise AdapterError(NEEDS_APPROVAL)
        if result.checkpoint_reason is not None:
            raise AdapterError("The run stopped at a checkpoint, which a test cannot resume.")
        self.items = result.new_items
        self._history = result.to_input_list()
        self._agent = result.last_agent


def observed_calls(
    items: Sequence[RunItem], *, handled: Collection[str]
) -> tuple[ObservedCall, ...]:
    """The function calls of a run that no tool of the scenario answered."""
    outputs: dict[str, str] = {}
    for item in items:
        if item.type == "tool_call_output_item":
            raw = cast("dict[str, Any]", item.raw_item)
            outputs[raw["call_id"]] = str(item.output)
    calls: list[ObservedCall] = []
    for item in items:
        if item.type not in ("tool_call_item", "handoff_call_item"):
            continue
        raw = cast("Any", item.raw_item)
        if getattr(raw, "type", None) != "function_call" or raw.call_id in handled:
            continue
        result = ToolOutput(outputs[raw.call_id]) if raw.call_id in outputs else None
        calls.append(ObservedCall(raw.name, arguments_of(raw.arguments), result))
    return tuple(calls)
