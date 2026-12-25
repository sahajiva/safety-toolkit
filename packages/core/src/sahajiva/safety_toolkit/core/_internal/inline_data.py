# SPDX-License-Identifier: Apache-2.0

"""File data held inside values: data URLs and raw bytes.

A :class:`Scrubber` writes a short marker where the data was and records an
item for each image, audio or video file it replaces.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import re
from collections.abc import Mapping
from typing import Any, Final, cast
from urllib.parse import unquote, unquote_to_bytes

from pydantic import BaseModel

from sahajiva.safety_toolkit.core.media import MediaItem, media_kind

# A later line belongs to the payload only after a full line of wrapped base64.
_DATA_URL: Final[re.Pattern[str]] = re.compile(
    r"data:(?P<mime>[\w.+-]+/[\w.+*-]+)?"
    r'(?P<params>(?:; ?(?:[^;,\s"]|"[^"\n]{0,200}")*)*),'
    r"(?:(?<=;base64,)(?P<base64>[\w+/%=-]+(?:(?<=[A-Za-z0-9+/]{60})\r?\n[A-Za-z0-9+/=]+)*)"
    r"""|(?<!;base64,)(?P<plain>[^\s"'`<>)\]]+))""",
    re.IGNORECASE,
)
# Without ``;base64`` only these are file data; ``data:text/plain,hi`` is text.
_FILE_TYPES: Final[tuple[str, ...]] = ("image/", "audio/", "video/", "application/")


def normal_mime(mime_type: str) -> str:
    """Return ``mime_type`` in lower case without its parameters."""
    return mime_type.partition(";")[0].strip().lower()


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


class Scrubber:
    """Replaces file data in values and collects the media it finds."""

    def __init__(self) -> None:
        self.media: list[MediaItem] = []

    def text(self, value: str) -> str:
        """Return ``value`` with every data URL replaced by a marker."""
        return _DATA_URL.sub(self._marker, value)

    def value(self, value: object) -> object:
        """Return ``value`` without file data, leaving the caller's object as it is.

        A value that holds none is returned itself, so that ``str`` of it does
        not change.
        """
        if isinstance(value, str):
            scrubbed = self.text(value)
            return value if scrubbed == value else scrubbed
        if isinstance(value, bytes | bytearray | memoryview):
            return f"[binary data, {len(bytes(cast('bytes', value)))} bytes]"
        if isinstance(value, Mapping):
            return self._mapping(cast("Mapping[object, object]", value), original=value)
        if isinstance(value, BaseModel):
            return self._mapping(dict(value), original=value)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
            return self._mapping(fields, original=value)
        if isinstance(value, list | tuple | set | frozenset):
            return self._collection(cast("list[object]", value))
        return value

    def _mapping(self, fields: Mapping[Any, object], *, original: object) -> object:
        pairs = [(self.value(k), self.value(v)) for k, v in fields.items()]
        same = all(
            key is new_key and value is new_value
            for (key, value), (new_key, new_value) in zip(fields.items(), pairs, strict=True)
        )
        return original if same else dict(pairs)

    def _collection(self, values: list[object]) -> object:
        items = [self.value(item) for item in values]
        if all(old is new for old, new in zip(values, items, strict=True)):
            return values
        # A set cannot hold every scrubbed value, so it reads as a list.
        return tuple(items) if isinstance(values, tuple) else items

    def _marker(self, match: re.Match[str]) -> str:
        mime_type = normal_mime(match["mime"] or "application/octet-stream")
        is_base64 = match["base64"] is not None
        if not is_base64 and not mime_type.startswith(_FILE_TYPES):
            return match[0]
        data = decode_payload(match["base64"] or match["plain"], is_base64=is_base64)
        if data is None:
            return f"[{mime_type}, invalid data]"
        item = data_item(data, mime_type) if media_kind(mime_type) else None
        if item is not None:
            self.media.append(item)
        return f"[{mime_type} sha256:{hashlib.sha256(data).hexdigest()[:12]}]"
