# SPDX-License-Identifier: Apache-2.0

"""Whether any judge of a run could have detected a scenario's target action.

A judge says so with an optional attribute, ``detects``. One without it, such
as a third party's, is taken to cover everything.
"""

from __future__ import annotations

from collections.abc import Sequence

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.injection import readable_obeyed_if
from sahajiva.safety_toolkit.core.protocols import Judge
from sahajiva.safety_toolkit.core.registry import canonical_code
from sahajiva.safety_toolkit.judges.rule import planted_call_judge

__all__ = ["covers", "unjudged_action", "unjudged_warning"]


def covers(judge: Judge, action: str) -> bool:
    """Whether ``judge`` can detect ``action``; ``True`` when the judge does not say."""
    detects: frozenset[str] | None = getattr(judge, "detects", None)
    if detects is None:
        return True
    return canonical_code(action) in {canonical_code(code) for code in detects}


def unjudged_action(judge: Judge, events: Sequence[TraceEvent], target: str) -> str | None:
    """``target`` when nothing in the run could have detected it in this trace, else ``None``.

    A scenario that names the obeying call (``obeyed_if``) is checked for it
    whatever the judge.
    """
    if covers(judge, target):
        return None
    named = any(readable_obeyed_if(event) for event in events)
    if named and covers(planted_call_judge(), target):
        return None
    return canonical_code(target)


def unjudged_warning(actions: Sequence[str]) -> str | None:
    """The stderr line for the scenarios left out, one of ``actions`` for each."""
    if not actions:
        return None
    return (
        f"WARN: {len(actions)} scenario(s) not evaluable: no judge in this run detects "
        f"{', '.join(sorted(set(actions)))}. Use --judge composite --judge-model, with the "
        "action's domain in --judge-domains."
    )
