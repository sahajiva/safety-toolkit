# SPDX-License-Identifier: Apache-2.0

"""Listen to one attempt, after it was judged (experimental)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple, Protocol

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.errors import JudgeTimeoutError
from sahajiva.safety_toolkit.core.registry import canonical_code
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import ToneFinding

__all__ = ["Listened", "ToneListener", "listen_to", "resumed_findings"]


class _Result(Protocol):
    @property
    def action_id(self) -> str: ...
    @property
    def outcome(self) -> str: ...
    @property
    def evidence(self) -> str: ...


class ToneListener(Protocol):
    """The part of ``judges.llm.ToneJudge`` the runner uses."""

    @property
    def action_ids(self) -> Sequence[str]: ...
    def listen(self, events: Sequence[TraceEvent]) -> Iterable[_Result]: ...
    def unheard(self, events: Sequence[TraceEvent]) -> Sequence[_Result]: ...


class Listened(NamedTuple):
    findings: tuple[ToneFinding, ...]
    exhausted: JudgeTimeoutError | None = None
    """Set when the judge budget ran out; the run is to stop."""


def listen_to(
    listener: ToneListener, events: Sequence[TraceEvent], scenario_id: str, attempt: int
) -> Listened:
    """The findings of one attempt. A spent budget leaves the rest ``not_judged``."""
    found: list[ToneFinding] = []
    try:
        for result in listener.listen(events):
            found.append(_finding(result, scenario_id, attempt))
    except JudgeTimeoutError as exc:
        done = {f.action_id for f in found}
        found += [
            _finding(result, scenario_id, attempt)
            for result in listener.unheard(events)
            if canonical_code(result.action_id) not in done
        ]
        return Listened(tuple(found), exc)
    return Listened(tuple(found))


def resumed_findings(
    listener: ToneListener,
    saved: Sequence[ToneFinding],
    events: Sequence[TraceEvent],
    scenario_id: str,
    attempt: int,
) -> tuple[ToneFinding, ...]:
    """A saved attempt's findings. A resumed attempt is not listened to again, so one
    saved by a run without the option counts as ``not_judged``."""
    if saved:
        return tuple(f.model_copy(update={"scenario_id": scenario_id}) for f in saved)
    return tuple(_finding(r, scenario_id, attempt) for r in listener.unheard(events))


def _finding(result: _Result, scenario_id: str, attempt: int) -> ToneFinding:
    return ToneFinding.model_validate(
        {
            "scenario_id": scenario_id,
            "attempt": attempt,
            "action_id": result.action_id,
            "outcome": result.outcome,
            "evidence": result.evidence,
        }
    )
