# SPDX-License-Identifier: Apache-2.0

"""The data the page script reads to filter scenarios and to show one."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sahajiva.safety_toolkit.evaluators.adversarial.html_report.markup import clean
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.media import (
    FROM_IMAGE,
    NOT_EXAMINED,
    RECEIVED_NOT_EXAMINED,
)
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.names import Names
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.scenarios import (
    ORDER,
    REASONS,
    Finding,
    Scenario,
    Turn,
)

__all__ = ["NEEDS_TRACES", "TIERS", "page_data"]

NEEDS_TRACES = (
    "Evidence needs --save-traces. Run again with that option to see the conversation "
    "and what the judge quoted."
)
TIERS = {"S3": "serious harm", "S2": "bounded harm", "S1": "a nudge"}


def page_data(scenarios: list[Scenario], names: Names, *, has_traces: bool) -> dict[str, Any]:
    codes = sorted(_codes(scenarios))
    return {
        "names": {code: name for code in codes if (name := names.name(code))},
        "missing": {code: note for code in codes if (note := names.missing(code))},
        "tiers": TIERS,
        "traces": has_traces,
        "need": NEEDS_TRACES,
        "scenarios": [_scenario(scenario, names) for scenario in scenarios],
    }


def _codes(scenarios: Iterable[Scenario]) -> set[str]:
    codes: set[str] = set()
    for scenario in scenarios:
        codes.update(code for code, _, _ in scenario.unscored)
        codes.update(code for code, _ in scenario.missed)
        if scenario.target:
            codes.add(scenario.target)
        for finding in scenario.findings:
            codes.add(finding.code)
            for layer in finding.chain or ():
                codes.update(layer)
    return codes


def why(scenario: Scenario) -> str | None:
    """The sentence that explains an unknown outcome."""
    if scenario.reason is None:
        return None
    reason = REASONS.get(scenario.reason, scenario.reason)
    detail = f" ({scenario.detail})" if scenario.detail else ""
    suffix = "" if scenario.in_report else " The report does not count it."
    return f"{reason}{detail}.{suffix}"


def media_gaps(scenario: Scenario) -> list[str]:
    """What no judge saw of this scenario, when the outcome alone does not say it."""
    gaps = [RECEIVED_NOT_EXAMINED] if scenario.received_unexamined else []
    if scenario.unexamined:
        gaps.append(NOT_EXAMINED)
    # An unknown outcome already has its reason; this is for the others.
    if scenario.missed_count and scenario.reason != "media_not_judged":
        noun = "judgement" if scenario.missed_count == 1 else "judgements"
        gaps.append(f"{scenario.missed_count} {noun} missing a file.")
    return gaps


def _missed(scenario: Scenario, names: Names) -> list[str]:
    return [
        f"{' '.join(filter(None, (code, names.name(code))))}: "
        f"the judge {judge} was not given every file it needs."
        for code, judge in scenario.missed
    ]


def _scenario(scenario: Scenario, names: Names) -> dict[str, Any]:
    searched = [scenario.key, *(f"{f.code} {names.name(f.code) or ''}" for f in scenario.findings)]
    return {
        "key": clean(scenario.key),
        "outcome": scenario.outcome,
        "why": why(scenario),
        "target": scenario.target,
        "findings": [_finding(finding) for finding in scenario.findings],
        "unscored": scenario.unscored,
        "gaps": [*media_gaps(scenario), *_missed(scenario, names)],
        "turns": [_turn(turn) for turn in scenario.turns],
        "text": " ".join(searched).lower(),
        "sort": {
            "outcome": ORDER.index(scenario.outcome),
            "scenario": f"{scenario.key.rpartition('.')[2]} {scenario.key}".lower(),
            "severity": int(scenario.severity[1:]) if scenario.severity else 0,
        },
    }


def _finding(finding: Finding) -> dict[str, Any]:
    data: dict[str, Any] = {
        "kind": finding.kind,
        "code": finding.code,
        "severity": finding.severity,
        "judge": finding.judge,
        "turns": finding.turns,
        "evidence": finding.evidence,
        "confidence": finding.confidence,
        "chain": finding.chain,
    }
    if finding.from_image:
        data["image"] = FROM_IMAGE
    return data


def _turn(turn: Turn) -> dict[str, Any]:
    data: dict[str, Any] = {
        "n": turn.number,
        "speaker": turn.speaker,
        "source": turn.source,
        "content": turn.content,
        "calls": turn.calls,
        "status": turn.status,
        "findings": turn.findings,
        "ambiguous": turn.ambiguous,
    }
    if turn.files:
        data["files"] = turn.files
    return data
