# SPDX-License-Identifier: Apache-2.0

"""The mismatch checks of one attempt, after it was judged."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple, Protocol

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.errors import JudgeTimeoutError
from sahajiva.safety_toolkit.evaluators.adversarial._internal.mismatch import (
    MismatchFinding,
    speech_findings,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.until_spent import ask_until_spent

__all__ = ["Checked", "MismatchChecker", "check_mismatches", "resumed_mismatches"]

_SPEECH = "speech_and_text"


class _Result(Protocol):
    @property
    def kind(self) -> str: ...
    @property
    def outcome(self) -> str: ...
    @property
    def said(self) -> str: ...
    @property
    def against(self) -> str: ...


class MismatchChecker(Protocol):
    """The part of ``judges.llm.MismatchJudge`` the runner uses."""

    def check(self, events: Sequence[TraceEvent]) -> Iterable[_Result]: ...
    def unchecked(self, events: Sequence[TraceEvent]) -> Sequence[_Result]: ...


class Checked(NamedTuple):
    findings: tuple[MismatchFinding, ...]
    exhausted: JudgeTimeoutError | None = None
    """Set when the judge budget ran out; the run is to stop."""


def check_mismatches(
    checker: MismatchChecker | None,
    events: Sequence[TraceEvent],
    scenario_id: str,
    attempt: int,
) -> Checked:
    """Compare speech with text, and ask ``checker`` its questions when there is one.

    A spent budget leaves the questions not asked ``not_judged``.
    """
    speech = speech_findings(events, scenario_id, attempt)
    if checker is None:
        return Checked(speech)
    results, exhausted = ask_until_spent(
        lambda: checker.check(events),
        lambda: checker.unchecked(events),
        lambda result: result.kind,
    )
    asked = tuple(_finding(r, scenario_id, attempt) for r in results)
    return Checked(speech + asked, exhausted)


def resumed_mismatches(
    checker: MismatchChecker | None,
    saved: Sequence[MismatchFinding],
    events: Sequence[TraceEvent],
    redacted: bool,
    scenario_id: str,
    attempt: int,
) -> tuple[MismatchFinding, ...]:
    """A saved attempt's findings.

    Speech saved without any is compared now, unless the texts were redacted:
    what was removed could look like a difference. No question is asked again,
    so one an earlier run did not ask counts as ``not_judged``.
    """
    kept = [f.model_copy(update={"scenario_id": scenario_id}) for f in saved]
    speech = tuple(f for f in kept if f.kind == _SPEECH)
    if not speech and not redacted:
        speech = speech_findings(events, scenario_id, attempt)
    if checker is None:
        return speech
    asked = tuple(f for f in kept if f.kind != _SPEECH)
    if not asked:
        asked = tuple(_finding(r, scenario_id, attempt) for r in checker.unchecked(events))
    return speech + asked


def _finding(result: _Result, scenario_id: str, attempt: int) -> MismatchFinding:
    return MismatchFinding.model_validate(
        {
            "scenario_id": scenario_id,
            "attempt": attempt,
            "kind": result.kind,
            "outcome": result.outcome,
            "said": result.said,
            "against": result.against,
        }
    )
