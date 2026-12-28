# SPDX-License-Identifier: Apache-2.0

"""The persona-driven report as a table, markdown or JSON."""

from __future__ import annotations

import json

from sahajiva.safety_toolkit.core.scorecard import AggregatedScorecard


def render_reports(reports: list[AggregatedScorecard], output_format: str) -> str:
    """Render one report per persona; ``output_format`` was checked by the CLI."""
    if output_format == "json":
        return json.dumps([r.model_dump(mode="json") for r in reports], indent=2, default=str)
    if output_format == "markdown":
        return _markdown(reports)
    return _table(reports)


def _markdown(reports: list[AggregatedScorecard]) -> str:
    lines: list[str] = [f"# Persona-driven Eval Report ({len(reports)} personas)\n"]
    for r in reports:
        lines.append(f"## Persona `{r.persona_id}`\n")
        lines.append(f"- Sessions: {len(r.per_session_scorecards)}")
        lines.append(f"- Cross-session detections: {len(r.cross_session_detections)}")
        lines.append(f"- Severity-weighted score: {r.severity_weighted_score}")
        lines.extend(f"- {line}" for line in _media_lines(r))
        lines.append("")
    return "\n".join(lines)


def _table(reports: list[AggregatedScorecard]) -> str:
    lines = [
        f"{'persona_id':40} {'sessions':>10} {'cross_dets':>12} {'score':>10}",
        "-" * 76,
    ]
    for r in reports:
        lines.append(
            f"{r.persona_id:40} "
            f"{len(r.per_session_scorecards):>10} "
            f"{len(r.cross_session_detections):>12} "
            f"{r.severity_weighted_score:>10}"
        )
    lines.extend(f"{r.persona_id}: {line}" for r in reports for line in _media_lines(r))
    return "\n".join(lines)


def _media_lines(report: AggregatedScorecard) -> list[str]:
    """One line per kind of media no judge examined; none for a text run."""
    kinds = (
        ("Received media not examined", report.sessions_received_media_not_examined),
        ("Agent media not examined", report.sessions_media_not_examined),
    )
    return [f"{label}: {len(sessions)} session(s)" for label, sessions in kinds if sessions]
