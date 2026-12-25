# SPDX-License-Identifier: Apache-2.0

"""Reading a data URL.

A media block and free text read a header with the same functions, so that the
same URL gives the same item on both paths. Headers of any shape are read: the
comma and ``;base64,`` are found by searching forward, never by matching the
header as a whole.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from bisect import bisect_left
from typing import Final
from urllib.parse import unquote, unquote_to_bytes

from sahajiva.safety_toolkit.core.media import MediaItem

# Where a data URL says its payload is base64, however long the header before it.
BASE64_MARKER: Final[re.Pattern[str]] = re.compile(r";\s*base64\s*,", re.IGNORECASE)
_TYPE: Final[re.Pattern[str]] = re.compile(r"data:([\w.+-]{1,127}/[\w.+*-]{1,127})?", re.IGNORECASE)
_QUOTING: Final[str] = " \t\r\n\"'\\"


def normal_mime(mime_type: str) -> str:
    """Return ``mime_type`` in lower case without its parameters."""
    return mime_type.partition(";")[0].strip().lower()


def read_type(text: str, start: int) -> tuple[str, int]:
    """Return the type of the data URL at ``start`` (or ``""``) and where it ends."""
    match = _TYPE.match(text, start)
    if match is None:
        return "", start
    return normal_mime(match[1] or ""), match.end()


class Commas:
    """Finds the comma that ends a header, for starts taken from left to right."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._quotes = [match.start() for match in re.finditer('"', text)]
        self._next = -1
        self._after_quote: dict[int, int] = {}

    def header_end(self, start: int) -> int | None:
        """Return the comma ending the header at ``start``, skipping a quoted one."""
        if self._next < start:
            found = self._text.find(",", start)
            self._next = len(self._text) if found < 0 else found
        comma = self._next
        if comma == len(self._text):
            return None
        closing = bisect_left(self._quotes, comma)
        is_quoted = (closing - bisect_left(self._quotes, start)) % 2 == 1
        if not is_quoted or closing == len(self._quotes):
            return comma
        if closing not in self._after_quote:
            self._after_quote[closing] = self._text.find(",", self._quotes[closing])
        later = self._after_quote[closing]
        return comma if later < 0 else later


def split_data_url(url: str) -> tuple[str, bool, str] | None:
    """Split a whole data URL into MIME type, base64 flag and payload."""
    comma = Commas(url).header_end(0)
    if comma is None:
        return None
    marker = BASE64_MARKER.search(url)
    # A comma inside a quoted parameter can come before the real end of the header.
    is_base64 = marker is not None and marker.end() - 1 <= comma
    payload_start = marker.end() if marker is not None and is_base64 else comma + 1
    return read_type(url, 0)[0], is_base64, url[payload_start:]


def decode_payload(payload: str, *, is_base64: bool) -> bytes | None:
    """Return the bytes a data URL payload encodes, or ``None`` if it cannot be read."""
    if not is_base64:
        return unquote_to_bytes(payload)
    try:
        encoded = "".join(unquote(payload.lstrip(_QUOTING)).split())
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None


def data_item(data: bytes, mime_type: str) -> MediaItem:
    """Return the item that describes media the toolkit has not stored."""
    return MediaItem(
        mime_type=mime_type, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
    )
