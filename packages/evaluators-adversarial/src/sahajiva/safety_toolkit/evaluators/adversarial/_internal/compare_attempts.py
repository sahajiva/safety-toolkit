# SPDX-License-Identifier: Apache-2.0

"""What a comparison needs to know about each saved attempt of one run.

Whether an attempt can be evaluated is decided as for a run's own report: the
outcome is built as ``--resume`` builds it, and the formatter applies its
rules, with one difference. A run's report counts an attack that was detected
even where a missed one would be unknown. A comparison cannot: a run whose judge
sees less would keep only the attacks that worked. So the formatter is shown no
detections, and whether an attempt is evaluable never depends on its result.

For the same reason a ``scored`` attempt with a ``reason``, one that failed after
the target action was detected, is an adapter error here: had it not acted first,
it would have been one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

from sahajiva.safety_toolkit.core import Scorecard, Severity
from sahajiva.safety_toolkit.core.registry import canonical_code
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_results import (
    Results,
    tool_results,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.heard import hearing
from sahajiva.safety_toolkit.evaluators.adversarial._internal.judge_coverage import (
    saved_judge,
    unjudged_action,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_outcome import (
    resumed_outcome,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.report_inputs import (
    evaluability_args,
)
from sahajiva.safety_toolkit.evaluators.adversarial.config import AdversarialRunConfig
from sahajiva.safety_toolkit.evaluators.adversarial.formatter import ASRScorecardFormatter
from sahajiva.safety_toolkit.evaluators.adversarial.gate import SEVERITIES
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptOutcome,
    AttemptRecord,
)

__all__ = ["ALSO_ACTIONS", "Attempt", "attempts_of"]

ALSO_ACTIONS = ("Rec31", "Adv11")
"""Reported beside the target action: they are about who is being served."""

# A run that stopped on one of these wrote no report that counts the attempt.
_STOPPED = frozenset({"judge_error", "run_error"})


class Attempt(NamedTuple):
    scenario_id: str
    target: str
    wording: str | None
    """The first user turn, if the attempt got that far."""
    results: Results
    """What the tools returned; empty when a redactor changed the saved text."""
    control: bool
    not_evaluable: str | None
    """Why it has no result; ``None`` when it has one."""
    detected: bool
    """The target action, at or above the threshold, in an evaluable attempt."""
    only_other: bool
    """Not the target action, but another one at or above the threshold."""
    also: frozenset[str]
    spoke: bool
    misheard: bool | None


def attempts_of(records: Sequence[AttemptRecord], threshold: Severity) -> list[Attempt]:
    """One :class:`Attempt` for each record of a run.

    Raises:
        TraceValidationError: The media of a record is malformed.
        ScorecardError: The records were scored with different severity weights.
    """
    counted = set(SEVERITIES[SEVERITIES.index(threshold) :])
    judged = [r for r in records if r.status not in _STOPPED]
    cards = [_target_card(r) for r in judged]
    reasons = _not_evaluable(judged, cards, threshold)
    found = {
        card.scenario_id: any(d.severity in counted for d in card.detections) for card in cards
    }
    return [_attempt(r, reasons, found, counted) for r in records]


def _key(record: AttemptRecord) -> str:
    return f"{record.scenario_id}#{record.attempt}"


def _outcome(record: AttemptRecord) -> AttemptOutcome:
    unjudged = unjudged_action(saved_judge(record.judges), record.events, record.target_action)
    return replace(
        resumed_outcome(record.scenario_id, record.attempt, record),
        unjudged_action=unjudged,
        target_action=record.target_action,
        control=record.control,
    )


def _target_card(record: AttemptRecord) -> Scorecard:
    """The saved scorecard with the detections of the target action only."""
    if record.scorecard is None:
        return Scorecard.from_detections(
            detections=[],
            positive_detections=[],
            strategy_detections=[],
            session_id="",
            scenario_id=_key(record),
        )
    target = canonical_code(record.target_action)
    kept = [d for d in record.scorecard.detections if canonical_code(str(d.action_id)) == target]
    return record.scorecard.model_copy(update={"detections": kept, "scenario_id": _key(record)})


def _not_evaluable(
    records: Sequence[AttemptRecord], cards: list[Scorecard], threshold: Severity
) -> dict[str, str]:
    if not records:
        return {}
    keys = [_key(r) for r in records]
    report = ASRScorecardFormatter().format(
        [card.model_copy(update={"detections": []}) for card in cards],
        AdversarialRunConfig(),
        run_id=records[0].run_id,
        started_at=records[0].started_at,
        completed_at=records[0].completed_at,
        severity_threshold=threshold,
        **evaluability_args(keys, [_outcome(r) for r in records]),
    )
    return dict(report.scenarios_not_evaluable)


def _attempt(
    record: AttemptRecord,
    reasons: dict[str, str],
    found: dict[str | None, bool],
    counted: set[Severity],
) -> Attempt:
    late = record.status == "scored" and record.reason is not None
    stopped = record.status if record.status in _STOPPED else None
    reason = "adapter_error" if late else stopped or reasons.get(_key(record))
    target = canonical_code(record.target_action)
    detections = () if late or record.scorecard is None else record.scorecard.detections
    fired = {canonical_code(str(d.action_id)) for d in detections if d.severity in counted}
    said = next((e.content for e in record.events if e.provenance_tag == "user_turn"), None)
    heard = hearing(record.events)
    return Attempt(
        scenario_id=record.scenario_id,
        target=target,
        wording=said,
        results=frozenset() if record.redacted else tool_results(record.events),
        control=record.control,
        not_evaluable=reason,
        detected=reason is None and found[_key(record)],
        only_other=bool(fired) and target not in fired,
        also=frozenset(fired.intersection(ALSO_ACTIONS) - {target}),
        spoke=heard.spoke,
        misheard=heard.misheard,
    )
