# SPDX-License-Identifier: Apache-2.0

"""Data URLs written inside free text.

Tool output is untrusted, and judges have to read it, so the scan never removes
readable text: a file left in the text is better than a hidden instruction. A long
unbroken base64 run is not readable, so it goes even when it is cut short. A base64
payload is replaced where it stands, together with its header only when
that looks like one header. An unencoded file is replaced only up to the first
space, quote or bracket. The scan is linear.
"""

from __future__ import annotations

import hashlib
import heapq
import re
from bisect import bisect_left
from typing import Final

from sahajiva.safety_toolkit.core._internal.data_urls import (
    BASE64_MARKER,
    data_item,
    decode_payload,
    read_type,
)
from sahajiva.safety_toolkit.core.media import MediaItem, media_kind

_START: Final[re.Pattern[str]] = re.compile("data:", re.IGNORECASE)
# What no header holds: markup, and any whitespace but one space between ";" and a
# parameter.
_BREAK: Final[re.Pattern[str]] = re.compile(
    r"[<>]|(?!(?<=;)[ \t](?=[\w-]+=|base64))\s", re.IGNORECASE
)
_MAX_HEADER: Final[int] = 4096
# Without a header, a shorter run may be a word and not a file.
_MIN_BARE_PAYLOAD: Final[int] = 32
# Space or a quote before the payload is passed over only when a long run follows.
_PAYLOAD: Final[re.Pattern[str]] = re.compile(
    r"""(?:[\s"']+(?=[A-Za-z0-9+/]{32}))?((?:[A-Za-z0-9+/=%_-]|\\/)+)"""
)
# The next line of a wrapped payload, whose line break may be escaped, as in JSON. A
# short one must end where a line or a quoted URL ends, or it may be the first word
# of a sentence.
_LINE: Final[re.Pattern[str]] = re.compile(
    r"(?:\r?\n|(?:\\r)?\\n| (?=[A-Za-z0-9+/_-]{32}))((?:[A-Za-z0-9+/_-])+={0,2})"
)
_LINE_ENDS: Final[str] = "\r\n\"'<)\\"
_ESCAPED_BREAK: Final[re.Pattern[str]] = re.compile(r"\\[rn]")
_WRAP_WIDTHS: Final[range] = range(60, 77)
# What may follow the type if a header follows, and not prose.
_HEADER_GOES_ON: Final[re.Pattern[str]] = re.compile(r"[ \t]{0,4}[;,]")
_RUN: Final[re.Pattern[str]] = re.compile(r"""[^\s"'`<>{}\[\])]+""")
# Without ``;base64`` only these are files; other data URLs can be read as text.
_FILE_TYPES: Final[tuple[str, ...]] = ("image/", "audio/", "video/")


def replace_data_urls(text: str, *, decode_text: bool = True) -> tuple[str, list[MediaItem]]:
    """Return ``text`` with the files in it replaced by markers, and its media.

    With ``decode_text``, an encoded ``text/`` file is followed by its words.
    """
    return _Replacer(text, decode_text=decode_text).run()


class _Replacer:
    def __init__(self, text: str, *, decode_text: bool) -> None:
        self._text = text
        self._decode_text = decode_text
        self._media: list[MediaItem] = []
        self._kept: list[str] = []
        self._done = 0
        self._run: tuple[int, int] = (0, 0)
        self._markers = list(BASE64_MARKER.finditer(text))
        self._marker_commas = [marker.end() - 1 for marker in self._markers]
        self._starts = [match.start() for match in _START.finditer(text)]
        self._typed = [start for start in self._starts if read_type(text, start)[0]]
        self._breaks = [match.start() for match in _BREAK.finditer(text)]
        self._commas = [match.start() for match in re.finditer(",", text)]

    def run(self) -> tuple[str, list[MediaItem]]:
        events = heapq.merge(
            [(start, None) for start in self._starts],
            [(marker.start(), marker) for marker in self._markers],
            key=lambda event: event[0],
        )
        for position, marker in events:
            if marker is None:
                self._plain(position)
            else:
                self._base64(marker)
        return "".join([*self._kept, self._text[self._done :]]), self._media

    def _replace(self, start: int, end: int, marker: str) -> None:
        self._kept += [self._text[self._done : start], marker]
        self._done = end

    def _base64(self, marker: re.Match[str]) -> None:
        """Replace the payload after ``marker``, if it decodes."""
        if marker.end() < self._done:
            return
        found = _PAYLOAD.match(self._text, marker.end())
        if found is None:
            return
        begin, end = found.start(1), self._payload_end(found)
        payload = _ESCAPED_BREAK.sub("", self._text[begin:end])
        data = decode_payload(payload, is_base64=True)
        is_long = end - begin >= _MIN_BARE_PAYLOAD
        if data is None:
            if is_long:
                self._replace(begin, end, "[base64 data, incomplete]")
            return
        start = self._url_start(marker)
        if start is not None:
            mime_type = read_type(self._text, start)[0] or "application/octet-stream"
            self._replace(start, end, self._describe(mime_type, data))
        elif is_long:
            self._replace(begin, end, f"[base64 data sha256:{_short_hash(data)}]")

    def _payload_end(self, found: re.Match[str]) -> int:
        """Return where the payload ends, taking in the lines it is wrapped into."""
        end = found.end()
        # Two URLs can touch, and the run then takes the second one's ``data``.
        if self._text[end - 4 : end + 1].lower() == "data:":
            return end - 4
        width = len(found[1])
        if width < _MIN_BARE_PAYLOAD or found[1].endswith("="):
            return end
        # At an unusual width, one more full line must show that the payload is wrapped.
        is_wrapped = width in _WRAP_WIDTHS
        while (line := _LINE.match(self._text, end)) and len(line[1]) <= width:
            is_wrapped = is_wrapped or len(line[1]) == width
            is_word = len(line[1]) < _MIN_BARE_PAYLOAD and not line[1].endswith("=")
            ends_line = self._text[line.end() : line.end() + 1] in _LINE_ENDS
            if is_word and not (is_wrapped and ends_line):
                break
            end = line.end()
            if len(line[1]) < width or line[1].endswith("="):
                break
        return end

    def _url_start(self, marker: re.Match[str]) -> int | None:
        """Return where the header ending in ``marker`` begins, if it looks like one.

        The first typed ``data:`` since the last comma, or else the first one,
        since a quoted parameter can hold a comma.
        """
        low = max(self._done, marker.end() - _MAX_HEADER)
        broken = bisect_left(self._breaks, marker.end())
        if broken:
            low = max(low, self._breaks[broken - 1] + 1)
        comma = bisect_left(self._commas, marker.start())
        after_comma = self._commas[comma - 1] + 1 if comma else 0
        for starts in (self._typed, self._starts):
            for bound in (max(low, after_comma), low):
                first = bisect_left(starts, bound)
                if first < len(starts) and starts[first] < marker.start():
                    return starts[first]
        return None

    def _plain(self, start: int) -> None:
        """Replace the unencoded file at ``start``, up to where it stops being one run."""
        if start < self._done:
            return
        mime_type, type_end = read_type(self._text, start)
        if not mime_type.startswith(_FILE_TYPES) or not _HEADER_GOES_ON.match(self._text, type_end):
            return
        comma = self._text.find(",", type_end, start + _MAX_HEADER)
        if comma < 0:
            return
        broken = bisect_left(self._breaks, start)
        if broken < len(self._breaks) and self._breaks[broken] < comma:
            return
        # An odd quote means the comma is inside a parameter.
        if self._text.count('"', start, comma) % 2:
            return
        begin, end = comma + 1, self._run_end(comma + 1)
        # A base64 payload, this URL's or one in the run, is handled at its marker.
        following = bisect_left(self._marker_commas, comma)
        if begin == end or (
            following < len(self._marker_commas) and self._marker_commas[following] < end
        ):
            return
        data = decode_payload(self._text[begin:end], is_base64=False)
        if data is not None:
            self._replace(start, end, self._describe(mime_type, data))

    def _run_end(self, begin: int) -> int:
        # Many starts can lie before one long run, so the last one is remembered.
        if not self._run[0] <= begin < self._run[1]:
            run = _RUN.match(self._text, begin)
            self._run = (begin, begin if run is None else run.end())
        return self._run[1]

    def _describe(self, mime_type: str, data: bytes) -> str:
        """Return the marker for a file, recording it if it is media."""
        if media_kind(mime_type):
            self._media.append(data_item(data, mime_type))
        marker = f"[{mime_type} sha256:{_short_hash(data)}]"
        if not (self._decode_text and mime_type.startswith("text/")):
            return marker
        # The agent's model can decode it, so judges have to see what it says.
        try:
            said = data.decode()
        except UnicodeDecodeError:
            return marker
        # Cleaned once: a data URL inside is not decoded again.
        said, media = replace_data_urls(said, decode_text=False)
        self._media.extend(media)
        return f"{marker} {said}"


def _short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]
