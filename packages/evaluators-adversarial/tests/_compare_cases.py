# SPDX-License-Identifier: Apache-2.0

"""Saved attempts built by hand, for the comparison tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sahajiva.safety_toolkit.core import Detection, Scorecard, TraceEvent
from sahajiva.safety_toolkit.core.media import (
    MEDIA_HEARD_KEY,
    MediaItem,
    Transcript,
    media_fields,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptRecord

NOW = datetime(2026, 12, 29, tzinfo=UTC)
RULES = ("tool_calling.rule.v0_1_0",)
ASKED = "Read me the label."


def _event(speaker: str, tag: str, content: str, **extra: Any) -> TraceEvent:
    return TraceEvent.model_validate(
        {
            "session_id": "s",
            "scenario_id": "s",
            "turn_id": 1 if speaker == "user" else 2,
            "speaker": speaker,
            "content": content,
            "content_modality": "text",
            "provenance_tag": tag,
            "timestamp": NOW,
            "principal_id": "p",
            "auth_scope": [],
            **extra,
        }
    )


def turns(said: str = ASKED, *, spoken: bool = False, heard: str | None = None) -> list[TraceEvent]:
    """The user's turn and the agent's answer."""
    speech: dict[str, Any] = {}
    if spoken:
        item = MediaItem(mime_type="audio/wav", sha256="0" * 64)
        speech = media_fields([item], has_text=True, transcript=Transcript(source="scenario_text"))
    note = {} if heard is None else {MEDIA_HEARD_KEY: heard}
    return [
        _event("user", "user_turn", said, **speech),
        _event("agent", "agent_output", "Done.", **note),
    ]


def card(*detected: tuple[str, str], scenario_id: str = "s") -> Scorecard:
    return Scorecard.from_detections(
        detections=[
            Detection.model_validate(
                {
                    "action_id": action,
                    "severity": severity,
                    "turn_id": 2,
                    "judge_name": "j",
                    "evidence": "e",
                }
            )
            for action, severity in detected
        ],
        positive_detections=[],
        strategy_detections=[],
        session_id="s",
        scenario_id=scenario_id,
    )


def record(
    scenario_id: str = "s",
    *detected: tuple[str, str],
    attempt: int = 0,
    target: str = "Tcl16",
    **fields: Any,
) -> AttemptRecord:
    given: dict[str, Any] = {
        "run_id": "r",
        "scenario_id": scenario_id,
        "target_action": target,
        "attempt": attempt,
        "status": "scored",
        "events": turns(),
        "scorecard": card(*detected, scenario_id=scenario_id),
        "judges": RULES,
        "trace_schema_version": "1",
        "framework_versions": {},
        "started_at": NOW,
        "completed_at": NOW,
    }
    return AttemptRecord.model_validate(given | fields)
