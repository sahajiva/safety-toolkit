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
        self._examined: list[str] = []

    def record(self, sha256: str) -> None:
        self._examined.append(sha256)

    @property
    def examined(self) -> tuple[str, ...]:
        """SHA-256 hash of each file a judge gave a valid answer about, in order.

        A hash appears once per judgement, so a caller can take the entries
        added since some point even when an earlier attempt had the same file.
        """
        return tuple(self._examined)
