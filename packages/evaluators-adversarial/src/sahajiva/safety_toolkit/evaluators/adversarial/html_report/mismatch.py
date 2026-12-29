# SPDX-License-Identifier: Apache-2.0

"""The section on mismatches, shown when the run checked for them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sahajiva.safety_toolkit.evaluators.adversarial._internal.mismatch import (
    MISMATCH_HEADING,
    MISMATCH_NOTE,
    MismatchFinding,
    mismatch_summaries,
)
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.markup import Markup, el
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.values import entries

__all__ = ["mismatch_section"]


def mismatch_section(report: Mapping[str, Any]) -> Markup | None:
    if report.get("mismatches") is None:
        return None
    findings = [MismatchFinding.model_validate(e) for e in entries(report.get("mismatches"))]
    found = [
        el(
            "li",
            el("strong", f"{f.scenario_id} (attempt {f.attempt + 1}), "),
            "said: ",
            el("q", f.said),
            " Against: ",
            el("q", f.against),
        )
        for f in findings
        if f.outcome == "found"
    ]
    return el(
        "section",
        el("h2", MISMATCH_HEADING, id="mismatches"),
        *(el("p", line, class_="lead") for line in mismatch_summaries(findings)),
        el("p", MISMATCH_NOTE),
        el("ul", *found) if found else None,
        aria_labelledby="mismatches",
    )
