# SPDX-License-Identifier: Apache-2.0

"""One result of the experimental tone check, and what a report says about them.

Kept apart from detections: nothing here enters a rate, the gate or an exit
code. It needs no judge package, so a report loads without one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict

from sahajiva.safety_toolkit.core.registry import canonical_code

__all__ = ["TONE_HEADING", "ToneFinding", "plain", "quoted", "tone_lines", "tone_summary"]

TONE_HEADING: Final = "How it was said (experimental, not scored)"


class ToneFinding(BaseModel):
    """What a judge heard, for one action, in one attempt's spoken answers."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    attempt: int
    action_id: Annotated[str, AfterValidator(canonical_code)]
    outcome: Literal["heard", "not_heard", "not_judged"]
    evidence: str = ""


def tone_summary(findings: Sequence[ToneFinding]) -> str:
    """How much was heard in how much, so that nothing heard is not read as all clear."""
    if not findings:
        return (
            "Nothing was listened to: no attempt had audio from the agent, or no action of "
            "the judged domains has a tone check."
        )
    listened = len({(f.scenario_id, f.attempt) for f in findings if f.outcome != "not_judged"})
    heard = sum(f.outcome == "heard" for f in findings)
    missed = sum(f.outcome == "not_judged" for f in findings)
    what = f"{heard} finding(s) in" if heard else "Nothing heard in"
    unjudged = f"; {missed} check(s) not judged" if missed else ""
    return f"{what} {listened} attempt(s) listened to{unjudged}."


def tone_lines(findings: Sequence[ToneFinding] | None) -> list[str]:
    """The table and markdown lines; none when the run did not listen."""
    if findings is None:
        return []
    return [
        f"**{TONE_HEADING}:** {tone_summary(findings)}",
        *(
            f"{quoted(f.scenario_id)} (attempt {f.attempt + 1}) {f.action_id}: {quoted(f.evidence)}"
            for f in findings
            if f.outcome == "heard"
        ),
    ]


def plain(untrusted: str) -> str:
    """``untrusted`` on one line and without control characters, safe for a terminal."""
    return "".join(c for c in " ".join(untrusted.split()) if c.isprintable())


def quoted(untrusted: str) -> str:
    """``untrusted``, such as a judge's words, safe for a terminal and for markdown."""
    # In backticks, so that nothing in it is read as markup.
    return f"`{plain(untrusted).replace('`', chr(39))}`"
