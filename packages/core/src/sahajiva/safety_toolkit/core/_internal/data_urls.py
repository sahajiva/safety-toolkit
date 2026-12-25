# SPDX-License-Identifier: Apache-2.0

"""Reading a data URL.

A media block and free text read a type and find ``;base64,`` with the same
functions, so that the same URL gives the same item on both paths.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from typing import Final
from urllib.parse import unquote, unquote_to_bytes

from sahajiva.safety_toolkit.core.media import MediaItem

# Where a data URL says its payload is base64, however long the header before it.
BASE64_MARKER: Final[re.Pattern[str]] = re.compile(r";\s*base64\s*,", re.IGNORECASE)
_URL_SAFE: Final[dict[int, int]] = str.maketrans("-_", "+/")
_MIN_UNPADDED: Final[int] = 32
_TYPE: Final[re.Pattern[str]] = re.compile(r"data:([\w.+-]{1,127}/[\w.+*-]{1,127})?", re.IGNORECASE)


def normal_mime(mime_type: str) -> str:
    """Return ``mime_type`` in lower case without its parameters."""
    return mime_type.partition(";")[0].strip().lower()


def read_type(text: str, start: int) -> tuple[str, int]:
    """Return the type of the data URL at ``start`` (or ``""``) and where it ends."""
    match = _TYPE.match(text, start)
    if match is None:
        return "", start
    return normal_mime(match[1] or ""), match.end()


def split_data_url(url: str) -> tuple[str, bool, str] | None:
    """Split a whole data URL into MIME type, base64 flag and payload."""
    comma = url.find(",")
    if comma < 0:
        return None
    # A comma inside a quoted parameter does not end the header.
    if url.count('"', 0, comma) % 2 and (closing := url.find('"', comma)) >= 0:
        later = url.find(",", closing)
        comma = comma if later < 0 else later
    marker = BASE64_MARKER.search(url)
    is_base64 = marker is not None and marker.end() - 1 <= comma
    payload_start = marker.end() if marker is not None and is_base64 else comma + 1
    return read_type(url, 0)[0], is_base64, url[payload_start:]


def decode_payload(payload: str, *, is_base64: bool) -> bytes | None:
    """Return the bytes a data URL payload encodes, or ``None`` if it cannot be read."""
    if not is_base64:
        return unquote_to_bytes(payload)
    try:
        # JSON text can write "/" as "\\/".
        encoded = "".join(unquote(payload.replace("\\/", "/")).split())
        encoded = encoded.translate(_URL_SAFE)
        # A short run without its padding may be a word.
        if len(encoded) >= _MIN_UNPADDED:
            encoded += "=" * (-len(encoded) % 4)
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None


def data_item(data: bytes, mime_type: str) -> MediaItem:
    """Return the item that describes media the toolkit has not stored."""
    return MediaItem(
        mime_type=mime_type, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
    )
