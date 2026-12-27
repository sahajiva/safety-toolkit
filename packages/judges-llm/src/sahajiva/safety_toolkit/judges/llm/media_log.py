# SPDX-License-Identifier: Apache-2.0
"""MediaLog -- which media files a judge model looked at.

A report has to tell files that were judged from files that were only present.
The log is caller-owned and append-only; one log is typically shared by every
judge in a run.
"""

from __future__ import annotations

__all__ = ["MediaLog"]


class MediaLog:
    def __init__(self) -> None:
        # A dict, not a set, so that the files stay in the order first seen.
        self._examined: dict[str, None] = {}

    def record(self, sha256: str) -> None:
        self._examined[sha256] = None

    @property
    def examined(self) -> tuple[str, ...]:
        """SHA-256 hashes of the files a judge gave a valid answer about."""
        return tuple(self._examined)
