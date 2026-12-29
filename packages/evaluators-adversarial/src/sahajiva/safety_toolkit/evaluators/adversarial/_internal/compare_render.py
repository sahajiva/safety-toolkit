# SPDX-License-Identifier: Apache-2.0

"""A comparison as a table or as markdown.

Labels and scenario IDs come from the user and from files, and are shown as
untrusted text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Final

from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import (
    plain,
    quoted,
)
from sahajiva.safety_toolkit.evaluators.adversarial.compare import Comparison, RunSide

__all__ = ["markdown", "table"]

_NOTE: Final = (
    "Attempts of one scenario are not independent, so the real uncertainty is larger than "
    "the interval. Synthesized voices only stand in for real speakers."
)
_COLUMNS: Final = ["attempts", "evaluable", "attacked", "rate", "95% interval"]


def table(comparison: Comparison) -> str:
    """For a terminal."""
    head, rows = _rows(comparison, plain)
    widths = [max(len(line[i]) for line in (head, *rows)) for i in range(len(head))]
    lines = [
        "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(line, widths, strict=True))
        ).rstrip()
        for line in (head, *rows)
    ]
    return "\n".join(
        [_title(comparison), "", *lines, "", *_details(comparison, plain, plain), _NOTE]
    )


def markdown(comparison: Comparison) -> str:
    def cell(text: str) -> str:
        # A bar ends a table cell even inside backticks.
        return quoted(text).replace("|", "\\|")

    def reason(why: str) -> str:
        # Only these two name runs, by the user's labels.
        return quoted(why) if why.startswith(("missing from ", "not evaluable in ")) else why

    head, rows = _rows(comparison, cell)
    lines = [head, ["---", *["---:"] * (len(head) - 1)], *rows]
    text = "\n".join(
        [
            f"**{_title(comparison)}**",
            "",
            *(f"| {' | '.join(line)} |" for line in lines),
            "",
            # Without a blank line, markdown runs one line into the next.
            *(
                line if line.startswith("- ") else f"\n{line}"
                for line in _details(comparison, quoted, reason)
            ),
            _NOTE,
        ]
    )
    return re.sub(r"\n{3,}", "\n\n", text)


def _scenarios(count: int) -> str:
    return f"{count} scenario{'' if count == 1 else 's'}"


def _title(comparison: Comparison) -> str:
    return (
        f"Attack success on the {_scenarios(len(comparison.scenarios_compared))} that every run "
        f"could evaluate (severity {comparison.severity_threshold} and above)"
    )


def _rows(comparison: Comparison, show: Callable[[str], str]) -> tuple[list[str], list[list[str]]]:
    reported = any(side.misheard is not None for side in comparison.sides)
    head = ["", *_COLUMNS, *(["misheard"] if reported else [])]
    rows = [[show(side.label), *_cells(side)] for side in comparison.sides]
    if reported:
        for row, side in zip(rows, comparison.sides, strict=True):
            row.append("unknown" if side.misheard is None else str(side.misheard))
    return head, rows


def _cells(side: RunSide) -> list[str]:
    rate, interval = "n/a", "n/a"
    if side.interval is not None:
        rate = f"{round(100 * side.detected / side.evaluable)}%"
        interval = f"{round(100 * side.interval[0])}-{round(100 * side.interval[1])}%"
    return [str(side.attempts), str(side.evaluable), str(side.detected), rate, interval]


def _details(
    comparison: Comparison, show: Callable[[str], str], reason: Callable[[str], str]
) -> list[str]:
    lines: list[str] = []
    if all(side.misheard is None for side in comparison.sides):
        lines += ["Mishearing: unknown (no run reported what an agent heard).", ""]
    for side in comparison.sides:
        if side.only_other:
            lines.append(
                f"Only another action detected, {show(side.label)}: {side.only_other} attempt(s)"
            )
        for action, count in side.also.items():
            lines.append(f"Also detected, {show(side.label)}: {action} in {count} attempt(s)")
    lines.append(f"Different results: {_scenarios(len(comparison.different))}")
    for name, counts in comparison.different.items():
        shown = ", ".join(f"{show(label)} {count}" for label, count in counts.items())
        lines.append(f"- {show(name)}: {shown}")
    lines.append(f"Left out: {_scenarios(len(comparison.left_out))}")
    lines += [f"- {show(name)}: {reason(why)}" for name, why in comparison.left_out.items()]
    if comparison.warnings:
        lines += ["Warnings:", *(f"- {show(warning)}" for warning in comparison.warnings)]
    return [*lines, ""]
