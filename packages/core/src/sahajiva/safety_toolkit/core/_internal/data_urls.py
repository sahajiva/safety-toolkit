# SPDX-License-Identifier: Apache-2.0

"""Data URLs: reading one, and finding the ones written inside free text.

Tool output is untrusted, so every repeat in these patterns is bounded or
cannot backtrack. Where the end of a file written into text cannot be known,
everything after its header is removed.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from typing import Final
from urllib.parse import unquote, unquote_to_bytes

from sahajiva.safety_toolkit.core.media import MediaItem, media_kind

# A header of more than 32 parameters, or one over 1024 characters, is not read.
_HEADER: Final[re.Pattern[str]] = re.compile(
    r"data:(?:[\w.+-]{1,127}/[\w.+*-]{1,127})?[ \t]{0,4}"
    r'(?:;(?:(?!data:)[^;,"\r\n]){0,1024}(?:"[^"\r\n]{0,200}"[ \t]{0,4})?){0,32},',
    re.IGNORECASE,
)
# Space after the comma is taken only before a long run, so that prose is left
# alone. A later line belongs only after a full line of wrapped base64.
_BASE64: Final[re.Pattern[str]] = re.compile(
    r"(?:[ \t]{1,4}(?=[A-Za-z0-9+/]{32}))?"
    r"[\w+/%=-]+(?:(?<=[A-Za-z0-9+/]{60})\r?\n[A-Za-z0-9+/=]+)*"
)
_SPACE: Final[re.Pattern[str]] = re.compile(r"\s*")
_TOKEN: Final[re.Pattern[str]] = re.compile(r"""[^\s"'`<>{}\[\])]*""")
_SVG_END: Final[re.Pattern[str]] = re.compile(r"(?:</|%3C(?:/|%2F))svg\s*(?:>|%3E)", re.IGNORECASE)
_CLOSERS: Final[str] = "\"'`<>)]}"
# What may follow a closing quote or bracket that really ends a URL.
_AFTER_CLOSER: Final[str] = _CLOSERS + ",.;:"
# Without ``;base64`` only these are file data; ``data:text/plain,hi`` is text.
_FILE_TYPES: Final[tuple[str, ...]] = ("image/", "audio/", "video/", "application/")


def normal_mime(mime_type: str) -> str:
    """Return ``mime_type`` in lower case without its parameters."""
    return mime_type.partition(";")[0].strip().lower()


def read_header(header: str) -> tuple[str, bool]:
    """Return the MIME type (or ``""``) and whether the payload is base64.

    Args:
        header: What stands between ``data:`` and the comma.
    """
    parts = header.split(";")
    return normal_mime(parts[0]), len(parts) > 1 and parts[-1].strip().lower() == "base64"


def split_data_url(url: str) -> tuple[str, bool, str] | None:
    """Split a whole data URL into MIME type, base64 flag and payload."""
    match = _HEADER.match(url)
    if match is not None:
        header, payload = url[5 : match.end() - 1], url[match.end() :]
    else:
        header, comma, payload = url[5:].partition(",")
        if not comma:
            return None
    return *read_header(header), payload


def decode_payload(payload: str, *, is_base64: bool) -> bytes | None:
    """Return the bytes a data URL payload encodes, or ``None`` if it cannot be read."""
    if not is_base64:
        return unquote_to_bytes(payload)
    try:
        return base64.b64decode("".join(unquote(payload).split()), validate=True)
    except (binascii.Error, ValueError):
        return None


def data_item(data: bytes, mime_type: str) -> MediaItem:
    """Return the item that describes media the toolkit has not stored."""
    return MediaItem(
        mime_type=mime_type, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
    )


def replace_data_urls(text: str) -> tuple[str, list[MediaItem]]:
    """Return ``text`` with every data URL replaced by a marker, and its media."""
    return _Replacer(text).run()


class _Replacer:
    def __init__(self, text: str) -> None:
        self._text = text
        self._media: list[MediaItem] = []
        self._svg_end: int | None = None

    def run(self) -> tuple[str, list[MediaItem]]:
        text = self._text
        kept: list[str] = []
        done = position = 0
        while match := _HEADER.search(text, position):
            position = match.end()
            mime_type, is_base64 = read_header(text[match.start() + 5 : position - 1])
            found = self._replacement(mime_type, is_base64=is_base64, start=position)
            if found is not None:
                kept += [text[done : match.start()], found[0]]
                done = position = found[1]
        return "".join([*kept, text[done:]]), self._media

    def _replacement(
        self, mime_type: str, *, is_base64: bool, start: int
    ) -> tuple[str, int] | None:
        """Return the marker for the payload at ``start`` and where the payload ends."""
        shown = mime_type or "application/octet-stream"
        if is_base64:
            payload = _BASE64.match(self._text, start)
            if payload is None:
                return None
            return self._marker(shown, payload[0], is_base64=True), payload.end()
        if not shown.startswith(_FILE_TYPES):
            return None
        end, is_known = self._plain_end(shown, start)
        if end is None:
            return None
        if not is_known:
            return f"[{shown}, data removed to end of text]", end
        return self._marker(shown, self._text[start:end].strip(), is_base64=False), end

    def _plain_end(self, mime_type: str, comma_end: int) -> tuple[int | None, bool]:
        """Return where an unencoded payload ends, and whether that is certain.

        The end is ``None`` when the text after the comma is not a payload.
        """
        text = self._text
        space = _SPACE.match(text, comma_end)
        start = comma_end if space is None else space.end()
        is_markup = text.startswith("<", start) or text[start : start + 3].lower() == "%3c"
        if is_markup and mime_type.endswith(("+xml", "/xml")):
            return self._markup_end(mime_type, start)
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
        if (closed or text[end].isspace()) and "%" in text[start:end]:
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
