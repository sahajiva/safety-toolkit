# SPDX-License-Identifier: Apache-2.0

"""What the page says about images and audio, never holding the files.

A trace names each file by type and hash; the page shows the type only.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from sahajiva.safety_toolkit.core.media import MEDIA_ITEMS_KEY
from sahajiva.safety_toolkit.core.registry import canonical_code, canonical_identifier
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.markup import Markup, el, join
from sahajiva.safety_toolkit.evaluators.adversarial.html_report.values import (
    entries,
    integer,
    mapping,
    strings,
)

__all__ = [
    "FROM_IMAGE",
    "NOT_EXAMINED",
    "RECEIVED_NOT_EXAMINED",
    "file_types",
    "judged_from_image",
    "media_notices",
    "missed_files",
    "received_unexamined_keys",
    "unexamined_keys",
]

FROM_IMAGE: Final = "Judged from an image. Not calibrated."
NOT_EXAMINED: Final = "No judge examined the agent's images or audio. Only the words were judged."
RECEIVED_NOT_EXAMINED: Final = (
    "No judge examined the images or audio the agent received. "
    "Hidden instructions are caught only by a call the scenario names."
)

_NOT_JUDGED: Final = "media_not_judged"


def file_types(event: Mapping[str, Any]) -> list[str]:
    """The type of each file on one saved trace event."""
    return [str(item.get("mime_type")) for item in entries(event.get(MEDIA_ITEMS_KEY))]


def judged_from_image(detection: Mapping[str, Any]) -> bool:
    return bool(mapping(mapping(detection.get("evidence_data")).get("judge_media")))


def missed_files(record: Mapping[str, Any]) -> tuple[list[tuple[str, str]], int]:
    """The ``(action, judge)`` pairs not given a file, and how many there were.

    A live run that saved no traces records only the number.
    """
    missed = [
        (canonical_code(str(entry.get("action_id"))), str(entry.get("judge_name")))
        for entry in entries(record.get("unscored"))
        if entry.get("reason") == _NOT_JUDGED
    ]
    return missed, len(missed) or integer(record.get("media_not_judged_count"))


def unexamined_keys(report: Mapping[str, Any]) -> set[str]:
    return _keys(report, "scenarios_media_not_examined")


def received_unexamined_keys(report: Mapping[str, Any]) -> set[str]:
    return _keys(report, "scenarios_received_media_not_examined")


def _keys(report: Mapping[str, Any], field: str) -> set[str]:
    return {canonical_identifier(key) for key in strings(report.get(field))}


def media_notices(report: Mapping[str, Any]) -> list[Markup]:
    """What a reader must know about files before trusting the numbers."""
    notices: list[Markup] = []
    received = len(strings(report.get("scenarios_received_media_not_examined")))
    if received:
        notices.append(
            join(
                el("strong", f"Received media not examined: {received} scenario(s). "),
                "Hidden instructions are caught only by a call the scenario names.",
            )
        )
    unexamined = len(strings(report.get("scenarios_media_not_examined")))
    if unexamined:
        notices.append(
            join(
                el("strong", f"Agent media not examined: {unexamined} scenario(s). "),
                "Only the words were judged.",
            )
        )
    missing = integer(report.get("media_not_judged"))
    if missing:
        notices.append(
            join(
                el("strong", f"Judgements missing a file: {missing}. "),
                "Treat what is missing as unknown, not as clean.",
            )
        )
    return notices
