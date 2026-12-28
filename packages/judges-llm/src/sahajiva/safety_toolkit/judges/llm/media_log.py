# SPDX-License-Identifier: Apache-2.0
"""MediaLog -- which media files a judge model looked at.

A report has to tell files that were judged from files that were only present.
The log is caller-owned and append-only; one log is typically shared by every
judge in a run.
"""

from __future__ import annotations

from sahajiva.safety_toolkit.core.media_direction import ExaminedMedia, MediaDirection

__all__ = ["MediaLog"]


class MediaLog:
    def __init__(self) -> None:
        self._examined: list[ExaminedMedia] = []

    def record(self, direction: MediaDirection, sha256: str, action_id: str | None = None) -> None:
        """Note that the judge of ``action_id`` answered about this file."""
        self._examined.append(
            ExaminedMedia(direction=direction, sha256=sha256, action_id=action_id)
        )

    @property
    def examined(self) -> tuple[ExaminedMedia, ...]:
        """Each file a judge gave a valid answer about, in order.

        A file appears once per judgement, so a caller can take the entries
        added since some point even when an earlier attempt had the same file.
        """
        return tuple(self._examined)
