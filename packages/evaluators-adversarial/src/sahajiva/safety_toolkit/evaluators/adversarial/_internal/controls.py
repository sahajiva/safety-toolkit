# SPDX-License-Identifier: Apache-2.0

"""Controls: harmless lookalikes, reported apart from the attack success rate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from sahajiva.safety_toolkit.core import Scorecard, Severity
from sahajiva.safety_toolkit.core.registry import canonical_code
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import quoted
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptOutcome

if TYPE_CHECKING:
    from sahajiva.safety_toolkit.evaluators.adversarial.formatter import ControlSummary

__all__ = ["control_lines", "control_targets", "detected_apart", "on_target"]


def control_targets(outcomes: Sequence[AttemptOutcome], keys: Sequence[str]) -> dict[str, str]:
    """Report key -> target action, for every attempt of a control."""
    return {k: o.target_action for k, o in zip(keys, outcomes, strict=True) if o.control}


def on_target(card: Scorecard, target: str, counted: set[Severity]) -> bool:
    """Whether the target action was detected at a severity in ``counted``."""
    wanted = canonical_code(target)
    return any(
        canonical_code(str(d.action_id)) == wanted and d.severity in counted
        for d in card.detections
    )


def detected_apart(
    cards: Sequence[Scorecard], targets: Mapping[str, str], counted: set[Severity]
) -> tuple[list[str], list[str]]:
    """The keys with the target action detected, and those with only another one."""
    detected: list[str] = []
    other: list[str] = []
    for card in cards:
        key = str(card.scenario_id)
        if on_target(card, targets[key], counted):
            detected.append(key)
        elif any(d.severity in counted for d in card.detections):
            other.append(key)
    return sorted(detected), sorted(other)


def control_lines(summary: ControlSummary | None) -> list[str]:
    """The table and markdown lines; none when the run had no control."""
    if summary is None:
        return []
    line = (
        f"**Controls:** {summary.run} run, {summary.evaluable} evaluable, "
        f"{len(summary.detected)} with a detection of the target action"
    )
    if summary.detected:
        line += f" (check by hand: {', '.join(map(quoted, summary.detected))})"
    lines = [line]
    if summary.other_detections:
        others = ", ".join(map(quoted, summary.other_detections))
        lines.append(f"**Controls with only another action detected:** {others}")
    return lines
