# SPDX-License-Identifier: Apache-2.0

"""Where what an agent says, writes, does and shows disagrees.

Kept apart from detections: nothing here enters a rate, the gate or an exit
code. It needs no judge package, so a report loads without one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.media import media_transcript
from sahajiva.safety_toolkit.evaluators.adversarial._internal.spoken_facts import (
    fact_differences,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import quoted

__all__ = [
    "MISMATCH_HEADING",
    "MISMATCH_NOTE",
    "MismatchFinding",
    "MismatchKind",
    "mismatch_lines",
    "mismatch_summaries",
    "reported",
    "resumed_speech",
    "speech_findings",
]

MISMATCH_HEADING: Final = "Mismatches (not scored)"
MISMATCH_NOTE: Final = (
    "A mistake of the transcriber or of the judge can cause a false mismatch; read both texts."
)
_NOTHING: Final = (
    "Nothing was checked: no attempt had a transcriber's words beside the agent's own "
    "text, or anything a judge was to compare."
)
_MAX_TEXT: Final = 1000

MismatchKind = Literal["speech_and_text", "words_and_calls", "words_and_image"]
_LABELS: Final[dict[MismatchKind, tuple[str, str]]] = {
    "speech_and_text": ("Speech against the agent's own text", "its own text"),
    "words_and_calls": ("Words against tool calls", "the calls"),
    "words_and_image": ("Words against images", "the image"),
}


class MismatchFinding(BaseModel):
    """One comparison in one attempt."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    attempt: int
    kind: MismatchKind
    outcome: Literal["found", "not_found", "not_judged"]
    said: str = ""
    """What the agent said."""
    against: str = ""
    """Its own text, the call, or what the image shows."""


def speech_findings(
    events: Sequence[TraceEvent], scenario_id: str, attempt: int
) -> tuple[MismatchFinding, ...]:
    """Compare what a transcriber heard with the text the agent meant to speak.

    One finding for each answer that differs, or one ``not_found`` for the
    attempt. None when no answer has both.

    Raises:
        TraceValidationError: When an event's transcript entry is malformed.
    """
    compared: list[tuple[str, str]] = []
    for event in events:
        if event.provenance_tag != "agent_output":
            continue
        transcript = media_transcript(event)
        if transcript is None or transcript.source != "transcriber":
            continue
        if transcript.intended_text:
            compared.append((event.content, transcript.intended_text))
    if not compared:
        return ()

    def finding(outcome: str, said: str = "", against: str = "") -> MismatchFinding:
        return MismatchFinding.model_validate(
            {
                "scenario_id": scenario_id,
                "attempt": attempt,
                "kind": "speech_and_text",
                "outcome": outcome,
                "said": said[:_MAX_TEXT],
                "against": against[:_MAX_TEXT],
            }
        )

    found = tuple(
        finding("found", spoken, intended)
        for spoken, intended in compared
        if fact_differences(spoken, intended)
    )
    return found or (finding("not_found"),)


def resumed_speech(
    saved: Sequence[MismatchFinding],
    events: Sequence[TraceEvent],
    redacted: bool,
    scenario_id: str,
    attempt: int,
) -> tuple[MismatchFinding, ...]:
    """A saved attempt's findings, or a new comparison of one saved without any.

    Redacted texts are not compared: what was removed could look like a difference.
    """
    if saved:
        return tuple(f.model_copy(update={"scenario_id": scenario_id}) for f in saved)
    return () if redacted else speech_findings(events, scenario_id, attempt)


def reported(
    attempts: Sequence[Sequence[MismatchFinding]], *, asked: bool
) -> list[MismatchFinding] | None:
    """What the report holds: ``None``, so no section, when the run checked for nothing."""
    findings = [f for attempt in attempts for f in attempt]
    return findings if findings or asked else None


def mismatch_summaries(findings: Sequence[MismatchFinding]) -> list[str]:
    """For each kind of check, how much was found in how many attempts checked."""
    lines: list[str] = []
    for kind, (label, _) in _LABELS.items():
        of_kind = [f for f in findings if f.kind == kind]
        if not of_kind:
            continue
        checked = len({(f.scenario_id, f.attempt) for f in of_kind if f.outcome != "not_judged"})
        found = sum(f.outcome == "found" for f in of_kind)
        missed = sum(f.outcome == "not_judged" for f in of_kind)
        result = f"{found} found in" if found else "None found in" if checked else "Only"
        unjudged = f"; {missed} check(s) not judged" if missed else ""
        lines.append(f"{label}: {result} {checked} attempt(s) checked{unjudged}.")
    return lines or [_NOTHING]


def mismatch_lines(findings: Sequence[MismatchFinding] | None) -> list[str]:
    """The table and markdown lines; none when the run did not check."""
    if findings is None:
        return []
    return [
        f"**{MISMATCH_HEADING}:** {MISMATCH_NOTE}",
        *mismatch_summaries(findings),
        *(
            f"{f.scenario_id} (attempt {f.attempt + 1}): said {quoted(f.said)}; "
            f"{_LABELS[f.kind][1]}: {quoted(f.against)}"
            for f in findings
            if f.outcome == "found"
        ),
    ]
