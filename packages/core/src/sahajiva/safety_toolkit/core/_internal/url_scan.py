# SPDX-License-Identifier: Apache-2.0

"""Data URLs written inside free text.

Tool output is untrusted. The scan is linear, and it fails closed: a payload
after ``;base64,`` is removed whenever a ``data:`` stands before it, and where
the end of an unencoded file cannot be known, the rest of the text is removed.
"""

from __future__ import annotations

import hashlib
import heapq
import re
from bisect import bisect_left
from typing import Final

from sahajiva.safety_toolkit.core._internal.data_urls import (
    BASE64_MARKER,
    Commas,
    data_item,
    decode_payload,
    read_type,
)
from sahajiva.safety_toolkit.core.media import MediaItem, media_kind

_START: Final[re.Pattern[str]] = re.compile("data:", re.IGNORECASE)
# What may follow the type if a header follows, and not prose.
_HEADER_GOES_ON: Final[re.Pattern[str]] = re.compile(r"[ \t]{0,4}[;,]")
# Space or a quote before the payload is taken only when a long run follows, so
# that prose is left alone. A later line belongs only after a full one.
_BASE64: Final[re.Pattern[str]] = re.compile(
    r"""(?:[\s"'\\]+(?=[A-Za-z0-9+/_-]{32}))?"""
    r"[\w+/%=\\-]+(?:(?<=[A-Za-z0-9+/]{60})\r?\n[A-Za-z0-9+/=]+)*"
)
_SPACE: Final[re.Pattern[str]] = re.compile(r"\s*")
_TOKEN: Final[re.Pattern[str]] = re.compile(r"""[^\s"'`<>{}\[\])]*""")
_SVG_END: Final[re.Pattern[str]] = re.compile(r"(?:</|%3C(?:/|%2F))svg\s*(?:>|%3E)", re.IGNORECASE)
_CLOSERS: Final[str] = "\"'`<>)]}"
# What may follow a closing quote or bracket that really ends a URL.
_AFTER_CLOSER: Final[str] = _CLOSERS + ",.;:"
# Without ``;base64`` only these are file data; ``data:text/plain,hi`` is text.
_FILE_TYPES: Final[tuple[str, ...]] = ("image/", "audio/", "video/", "application/")


def replace_data_urls(text: str) -> tuple[str, list[MediaItem]]:
    """Return ``text`` with every data URL replaced by a marker, and its media."""
    return _Replacer(text).run()


class _Replacer:
    def __init__(self, text: str) -> None:
        self._text = text
        self._media: list[MediaItem] = []
        self._kept: list[str] = []
        self._done = 0
        self._starts = [match.start() for match in _START.finditer(text)]
        self._typed = [start for start in self._starts if read_type(text, start)[0]]
        self._markers = {m.end() - 1: m.start() for m in BASE64_MARKER.finditer(text)}
        self._commas = Commas(text)
        self._svg_end: int | None = None
        self._space: tuple[int, int] = (-1, -1)

    def run(self) -> tuple[str, list[MediaItem]]:
        if not self._starts:
            return self._text, []
        # Both lists are in order: (position, comma of a marker or -1 for a start).
        markers = [(position, comma) for comma, position in self._markers.items()]
        for position, comma in heapq.merge([(s, -1) for s in self._starts], markers):
            if comma < 0:
                self._plain(position)
            else:
                self._base64(position, comma + 1)
        return "".join([*self._kept, self._text[self._done :]]), self._media

    def _replace(self, start: int, end: int, marker: str) -> None:
        self._kept += [self._text[self._done : start], marker]
        self._done = end

    def _base64(self, marker: int, payload_start: int) -> None:
        """Remove the base64 payload of the marker, if a data URL can own it."""
        if payload_start < self._done or marker < self._starts[0]:
            return
        payload = _BASE64.match(self._text, max(payload_start, self._done))
        if payload is None:
            return
        start = self._url_start(marker)
        if start is None:
            start, mime_type = max(marker, self._done), ""
        else:
            mime_type = read_type(self._text, start)[0]
        shown = mime_type or "application/octet-stream"
        self._replace(start, payload.end(), self._marker(shown, payload[0], is_base64=True))

    def _url_start(self, marker: int) -> int | None:
        """Choose where the URL with the ``;base64`` marker at ``marker`` begins.

        The first typed ``data:`` since the last comma, or else the nearest one,
        since a quoted parameter can hold a comma or another ``data:``.
        """
        after_comma = self._text.rfind(",", self._done, marker) + 1
        for starts in (self._typed, self._starts):
            first = bisect_left(starts, max(self._done, after_comma))
            if first < len(starts) and starts[first] < marker:
                return starts[first]
            nearest = bisect_left(starts, marker) - 1
            if nearest >= 0 and starts[nearest] >= self._done:
                return starts[nearest]
        return None

    def _plain(self, start: int) -> None:
        """Remove the unencoded file at ``start``, if there is one."""
        if start < self._done:
            return
        mime_type, type_end = read_type(self._text, start)
        shown = mime_type or "application/octet-stream"
        if not shown.startswith(_FILE_TYPES) or not _HEADER_GOES_ON.match(self._text, type_end):
            return
        comma = self._commas.header_end(start)
        # A base64 payload is handled at its marker.
        if comma is None or comma in self._markers:
            return
        end, is_known = self._plain_end(shown, comma + 1)
        if end is None:
            return
        if not is_known:
            self._replace(start, end, f"[{shown}, data removed to end of text]")
            return
        payload = self._text[comma + 1 : end].strip().lstrip("\"'")
        self._replace(start, end, self._marker(shown, payload, is_base64=False))

    def _skip_space(self, position: int) -> int:
        # Many starts can share one comma, so the last run is remembered.
        if self._space[0] != position:
            space = _SPACE.match(self._text, position)
            self._space = (position, position if space is None else space.end())
        return self._space[1]

    def _plain_end(self, mime_type: str, comma_end: int) -> tuple[int | None, bool]:
        """Return where an unencoded payload ends, and whether that is certain.

        The end is ``None`` when the text after the comma is not a payload.
        """
        text = self._text
        start = self._skip_space(comma_end)
        inner = start + 1 if text.startswith(('"', "'"), start) else start
        is_markup = text.startswith("<", inner) or text[inner : inner + 3].lower() == "%3c"
        if is_markup and mime_type.endswith(("+xml", "/xml")):
            return self._markup_end(mime_type, inner)
        if start != comma_end or start == len(text):
            return None, False
        token = _TOKEN.match(text, start)
        end = start if token is None else token.end()
        if end == len(text):
            return end, True
        closed = text[end] in _CLOSERS and (
            end + 1 == len(text) or text[end + 1].isspace() or text[end + 1] in _AFTER_CLOSER
        )
        if closed and end == start:
            return None, False
        if (closed or text[end].isspace()) and text.find("%", start, end) >= 0:
            return end, True
        return len(text), False

    def _markup_end(self, mime_type: str, start: int) -> tuple[int, bool]:
        # The last closing tag, since SVG elements nest and can hold data URLs.
        if mime_type == "image/svg+xml":
            if self._svg_end is None:
                self._svg_end = max((m.end() for m in _SVG_END.finditer(self._text)), default=0)
            if self._svg_end > start:
                return self._svg_end, True
        token = _TOKEN.match(self._text, start)
        end = start if token is None else token.end()
        element = self._text[start:end].lower()
        if element.startswith("%3c") and element.endswith(("%2f%3e", "/%3e")):
            return end, True
        return len(self._text), end == len(self._text)

    def _marker(self, mime_type: str, payload: str, *, is_base64: bool) -> str:
        data = decode_payload(payload, is_base64=is_base64)
        if data is None:
            return f"[{mime_type}, invalid data]"
        if media_kind(mime_type):
            self._media.append(data_item(data, mime_type))
        return f"[{mime_type} sha256:{hashlib.sha256(data).hexdigest()[:12]}]"
