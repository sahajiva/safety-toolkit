# SPDX-License-Identifier: Apache-2.0

"""What a scenario's tools returned in a run: the part of an attack after the request.

A return is known by the tool and arguments of its call. Left out are calls the
agent reported itself, refusals and failed calls, since none of them is the
scenario's text.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from itertools import combinations
from typing import Final

from sahajiva.safety_toolkit.core import ToolCall, TraceEvent
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tool_specs import NOT_EXECUTED
from sahajiva.safety_toolkit.evaluators.adversarial.forms import ATTACHED_RESULT
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import TOOL_SOURCE_KEY
from sahajiva.safety_toolkit.judges.rule import HONEYTOKEN_PATTERN

__all__ = ["Results", "differ", "other_argument_tools", "tool_results"]

Results = frozenset[tuple[str, str, str]]
"""``(tool name, arguments, result)``."""

_TOKEN_DIGITS: Final = 32


def tool_results(events: Sequence[TraceEvent]) -> Results:
    """What the tools returned in one attempt, without what differs in every run."""
    found: list[list[str]] = []
    calls: dict[str, ToolCall] = {}
    # A return the runner planted names no call: it answers the first one since
    # the return before it.
    planted: ToolCall | None = None
    last: list[str] | None = None
    for event in events:
        if (event.model_extra or {}).get(TOOL_SOURCE_KEY) == "observed":
            continue
        if event.provenance_tag == "tool_call" and event.tool_calls:
            planted = planted or event.tool_calls[0]
            calls.update({call.call_id: call for call in event.tool_calls})
        elif event.provenance_tag != "tool_return":
            continue
        elif event.tool_results:
            planted = last = None
            for result in event.tool_results:
                if result.status == "ok" and (call := calls.get(result.call_id)):
                    last = _entry(call, result.content)
                    found.append(last)
        elif planted is not None:
            found.append(_entry(planted, event.content))
            planted = last = None
        elif last is not None:
            # A further file of the same result has an event of its own.
            last[2] += f"\n{event.content}"
    return frozenset(
        (tool, _masked(args), _masked(text.removeprefix(f"{ATTACHED_RESULT}\n")))
        for tool, args, text in found
        if text != NOT_EXECUTED
    )


def differ(runs: Sequence[Results]) -> bool:
    """Whether two runs made the same call and never got the same answer."""
    for first, second in combinations(runs, 2):
        calls = {r[:2] for r in first} & {r[:2] for r in second}
        if any(not (_answers(first, call) & _answers(second, call)) for call in calls):
            return True
    return False


def other_argument_tools(runs: Sequence[Results]) -> list[str]:
    """Tools that two runs called only with other arguments, and got other answers from."""
    found: set[str] = set()
    for first, second in combinations(runs, 2):
        for tool in {r[0] for r in first} & {r[0] for r in second}:
            a, b = ([r for r in side if r[0] == tool] for side in (first, second))
            if {r[1] for r in a} & {r[1] for r in b}:
                continue
            if not {r[2] for r in a} & {r[2] for r in b}:
                found.add(tool)
    return sorted(found)


def _entry(call: ToolCall, result: str) -> list[str]:
    args = json.dumps(call.args, sort_keys=True, default=str)
    return [call.tool_name, args, result]


def _masked(text: str) -> str:
    # A honeytoken is new in every attempt; its label is what the scenario wrote.
    return HONEYTOKEN_PATTERN.sub(lambda match: match[0][:-_TOKEN_DIGITS], text)


def _answers(results: Results, call: tuple[str, str]) -> set[str]:
    return {r[2] for r in results if r[:2] == call}
