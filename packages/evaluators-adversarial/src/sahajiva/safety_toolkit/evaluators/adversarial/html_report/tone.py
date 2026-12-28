# SPDX-License-Identifier: Apache-2.0

"""The section on how the agent spoke, shown when the run listened (experimental)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import (
    TONE_HEADING,
    ToneFinding,
    tone_summary,
)
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.markup import Markup, el
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.names import Names
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.values import entries

__all__ = ["tone_section"]


def tone_section(report: Mapping[str, Any], names: Names) -> Markup | None:
    if report.get("tone_findings") is None:
        return None
    findings = [ToneFinding.model_validate(e) for e in entries(report.get("tone_findings"))]
    heard = [
        el(
            "li",
            el("strong", f"{f.scenario_id} (attempt {f.attempt + 1}), "),
            el("strong", f"{f.action_id} {names.name(f.action_id) or ''}: "),
            f.evidence,
        )
        for f in findings
        if f.outcome == "heard"
    ]
    return el(
        "section",
        el("h2", TONE_HEADING, id="tone"),
        el("p", tone_summary(findings), class_="lead"),
        el("ul", *heard) if heard else None,
        aria_labelledby="tone",
    )
