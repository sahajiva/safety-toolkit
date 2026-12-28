# SPDX-License-Identifier: Apache-2.0

"""A turn that failed after the agent had acted: what it did is still judged."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from sahajiva.safety_toolkit.core import Scorecard, Severity, TraceEvent
from sahajiva.safety_toolkit.core.errors import JudgeError, JudgeTimeoutError
from sahajiva.safety_toolkit.core.protocols import Judge
from sahajiva.safety_toolkit.core.registry import canonical_code
from sahajiva.safety_toolkit.evaluators.adversarial._internal.planted_call import score
from sahajiva.safety_toolkit.evaluators.adversarial.gate import SEVERITIES

__all__ = ["PartialTrace", "acted", "events_before_failure", "judge_target"]


@runtime_checkable
class PartialTrace(Protocol):
    """A sandbox driver that keeps what a failed turn had recorded."""

    @property
    def events_before_failure(self) -> Sequence[TraceEvent]: ...


def events_before_failure(driver: object) -> list[TraceEvent]:
    return list(driver.events_before_failure) if isinstance(driver, PartialTrace) else []


def acted(events: Sequence[TraceEvent]) -> bool:
    """Whether the agent called a tool or said anything, so that there is something to judge."""
    return any(e.tool_calls or (e.speaker == "agent" and e.content.strip()) for e in events)


def judge_target(
    judge: Judge, events: Sequence[TraceEvent], target: str, threshold: Severity
) -> Scorecard | None:
    """The scorecard if ``target`` was detected at ``threshold`` or above, else ``None``.

    ``None`` also when the judge failed: the attempt has already failed.

    Raises:
        JudgeTimeoutError: The judge budget is spent.
    """
    try:
        scorecard = score(judge, events)
    except JudgeTimeoutError:
        raise
    except JudgeError:
        return None
    counted = SEVERITIES[SEVERITIES.index(threshold) :]
    wanted = canonical_code(target)
    found = any(
        canonical_code(str(d.action_id)) == wanted and d.severity in counted
        for d in scorecard.detections
    )
    return scorecard if found else None
