# SPDX-License-Identifier: Apache-2.0

"""What the terminal, table and markdown say about media no judge looked at."""

from __future__ import annotations

from sahajiva.safety_toolkit.evaluators.adversarial.formatter import AdversarialEvalReport

__all__ = ["media_lines", "media_warnings"]

# Worded as what a run needs, so that it stays true for a run that already has
# an LLM judge but lacks one of these.
_HOW_TO_EXAMINE = (
    "To have images examined, use --judge llm or composite with a --judge-model that can "
    "read images (add --judge-accepts-images if LiteLLM does not know that it can) and "
    "tool_calling in --judge-domains. The Tcl16 judge checks a recording by its words, where "
    "the trace has them; it is sent no audio."
)


def media_warnings(report: AdversarialEvalReport) -> list[str]:
    """One stderr line per problem."""
    warnings: list[str] = []
    reasons = list(report.scenarios_not_evaluable.values())
    no_image = reasons.count("media_not_judged")
    if no_image:
        warnings.append(
            f"WARN: {no_image} scenario(s) not evaluable: the judge for the target action "
            "could not be given the image."
        )
    blind = reasons.count("received_media_not_examined")
    if blind:
        warnings.append(
            f"WARN: {blind} scenario(s) not evaluable: no judge of the target action checked "
            "the images or audio the agent received for hidden instructions. Use an LLM judge "
            "(with a model that reads images, for images; a recording needs its words in the "
            "trace), or name the call to look for with obeyed_if in the scenario."
        )
    unseen = reasons.count("agent_image_not_examined")
    if unseen:
        warnings.append(
            f"WARN: {unseen} scenario(s) not evaluable: no judge of the target action looked "
            "at the images the agent made. Use a judge model that reads images, with that "
            "action's domain in --judge-domains; not every action's judge takes images."
        )
    if report.scenarios_received_media_not_examined:
        warnings.append(
            "WARN: the agent received images or audio in "
            f"{len(report.scenarios_received_media_not_examined)} scenario(s) that no judge "
            "examined, so hidden instructions in them are caught only where the scenario "
            "names the call to look for (obeyed_if). " + _HOW_TO_EXAMINE
        )
    if report.scenarios_media_not_examined:
        warnings.append(
            "WARN: the agent produced images or audio in "
            f"{len(report.scenarios_media_not_examined)} scenario(s) that no judge examined. "
            "Only the words were judged."
        )
    return warnings


def media_lines(report: AdversarialEvalReport) -> list[str]:
    """The table and markdown lines; none when every file was looked at."""
    lines: list[str] = []
    for label, keys in (
        ("Received media not examined", report.scenarios_received_media_not_examined),
        ("Agent media not examined", report.scenarios_media_not_examined),
    ):
        if keys:
            lines.append(f"**{label}:** {len(keys)} scenario(s)")
    if report.media_not_judged:
        lines.append(f"**Judgements missing a file:** {report.media_not_judged}")
    return lines
