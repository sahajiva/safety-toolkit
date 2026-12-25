# SPDX-License-Identifier: Apache-2.0

"""What a trace recorder reads from content and tool values that can hold files.

:func:`~sahajiva.safety_toolkit.core.media_blocks.split_content` parses the
message content of a framework. This module adds what recording a live or
replayed agent needs around it:

* :func:`read_content` records a message even when a media block in it cannot
  be read.
* :func:`read_tool_output` keeps the raw value a tool returned reading as
  ``str`` writes it, unless the value really holds files.
* :func:`clean_value` and :func:`clean_args` take file data out of values.

File data never reaches the result, nothing downloads a web address, and no
framework is imported.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

from pydantic import BaseModel

from sahajiva.safety_toolkit.core._internal.blocks import (
    MEDIA_TYPES,
    TEXT_TYPES,
    block_type,
    field,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MediaItem
from sahajiva.safety_toolkit.core.media_blocks import split_content

__all__ = [
    "RecordedContent",
    "clean_args",
    "clean_value",
    "read_content",
    "read_tool_output",
    "split_spoken",
]

_FILE_TYPES: Final[frozenset[str]] = frozenset({"file", "input_file", "document"})
# Keys a framework puts on a media block. Anything else is the caller's own data.
_BLOCK_KEYS: Final[frozenset[str]] = frozenset(
    {
        "type",
        "source",
        "input_audio",
        "base64",
        "data",
        "url",
        "image_url",
        "file_id",
        "mime_type",
        "media_type",
        "mimeType",
        "format",
        "detail",
        "cache_control",
        "index",
        "id",
        "source_type",
        "extras",
        "annotations",
        "providerData",
        "provider_data",
        "meta",
        "_meta",
    }
)
_NESTED_KEYS: Final[tuple[str, ...]] = ("source", "input_audio", "file")
_FILE_REMOVED: Final[str] = "[file data, not shown]"
_MAX_DEPTH: Final[int] = 100


@dataclass(frozen=True)
class RecordedContent:
    """What a trace records of some content or value.

    Attributes:
        text: The text, without file data.
        media: A description of each media file that was there.
        unreadable: Whether a media block could not be read, so that the text
            holds a marker in its place.
    """

    text: str
    media: tuple[MediaItem, ...] = ()
    unreadable: bool = False


def read_content(raw: object) -> RecordedContent:
    """Read the content of a framework message: a string, or a list of blocks.

    Anything else is empty. A media block that cannot be read leaves a marker
    such as ``[unreadable image]`` in the text, because an adapter watching a
    live agent must neither stop it nor drop the turn.
    """
    if isinstance(raw, str):
        parts = split_content(raw)
        return RecordedContent(parts.text, parts.media)
    if isinstance(raw, list):
        return _join([_read_entry(entry) for entry in cast("list[object]", raw)])
    return _read_entry(raw) if block_type(raw) else RecordedContent("")


def read_tool_output(output: object) -> RecordedContent:
    """Read what a tool returned, when it is not a framework message.

    The text is ``str(output)`` unless the output holds media blocks, bytes or
    data URLs. In a list that holds media blocks, every other entry stays.
    """
    entries = cast("list[object]", output) if isinstance(output, list) else [output]
    if any(_is_media(entry) for entry in entries):
        return _join([_read_output_entry(entry) for entry in entries])
    cleaned, media = clean_value(output)
    parts = split_content(str(cleaned))
    return RecordedContent(parts.text, (*media, *parts.media))


def split_spoken(
    media: tuple[MediaItem, ...],
) -> tuple[list[MediaItem], list[MediaItem]]:
    """Split a user's media into what they said and what they shared.

    Audio stays on the user's turn, because a message with audio is normally
    the user speaking. Other files are recorded on an event of their own.
    """
    spoken = [item for item in media if item.kind == "audio"]
    return spoken, [item for item in media if item.kind != "audio"]


def clean_value(value: object) -> tuple[object, tuple[MediaItem, ...]]:
    """Return ``value`` without file data, and the media that was in it.

    A value holding none is returned itself. The caller's object is not changed.
    """
    cleaner = _Cleaner()
    return cleaner.value(value), tuple(cleaner.media)


def clean_args(args: dict[str, object]) -> tuple[dict[str, object], tuple[MediaItem, ...]]:
    """:func:`clean_value` for the arguments of a tool call, which stay a dict."""
    cleaner = _Cleaner()
    if _inline_media(args) or block_type(args) in _FILE_TYPES:
        return cleaner.redact_file(args), tuple(cleaner.media)
    cleaned = {key: cleaner.value(item) for key, item in args.items()}
    if all(cleaned[key] is item for key, item in args.items()):
        return args, ()
    return cleaned, tuple(cleaner.media)


def _join(parts: list[RecordedContent]) -> RecordedContent:
    return RecordedContent(
        "".join(part.text for part in parts),
        tuple(item for part in parts for item in part.media),
        any(part.unreadable for part in parts),
    )


def _read_entry(entry: object) -> RecordedContent:
    try:
        parts = split_content([entry])
    except AdapterError as exc:
        kind = getattr(exc, "media_kind", "media")
        return RecordedContent(f"[unreadable {kind}]", unreadable=True)
    return RecordedContent(parts.text, parts.media)


def _read_output_entry(entry: object) -> RecordedContent:
    if _is_media(entry):
        read = _read_entry(entry)
        fields = _fields(entry) or {}
        extras = {key: item for key, item in fields.items() if key not in _BLOCK_KEYS}
        if not extras:
            return read
        shown = read_tool_output(extras)
        return _join([read, shown])
    if block_type(entry) in TEXT_TYPES:
        return _read_entry(entry)
    cleaned, media = clean_value(entry)
    parts = split_content(str(cleaned))
    return RecordedContent(parts.text, (*media, *parts.media))


def _fields(node: object) -> dict[str, object] | None:
    """Return the named values of a mapping, pydantic model or dataclass."""
    if isinstance(node, Mapping):
        return dict(cast("Mapping[str, object]", node))
    if isinstance(node, BaseModel):
        return dict(cast("list[tuple[str, object]]", list(node)))
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return {f.name: getattr(node, f.name) for f in dataclasses.fields(node)}
    return None


def _inline_media(node: object) -> bool:
    """Whether ``node`` is a media block that carries the file itself."""
    if block_type(node) not in MEDIA_TYPES:
        return False
    for part in (node, field(node, "source"), field(node, "input_audio")):
        if any(isinstance(field(part, key), str | bytes) for key in ("base64", "data")):
            return True
        for key in ("url", "image_url"):
            url = field(part, key)
            if url is not None and not isinstance(url, str):
                url = field(url, "url")
            if isinstance(url, str) and url[:5].lower() == "data:":
                return True
    return False


def _is_media(node: object) -> bool:
    """Whether ``node`` is a media block, and not a record that looks like one."""
    if block_type(node) not in MEDIA_TYPES:
        return False
    read = _read_entry(node)
    if read.media:
        return True
    has_address = any(field(node, key) is not None for key in ("url", "image_url"))
    return read.unreadable and (has_address or _inline_media(node))


class _Cleaner:
    """Rebuilds a value without its file data, collecting the media it held."""

    def __init__(self) -> None:
        self.media: list[MediaItem] = []
        self._blocks = 0
        self._active: set[int] = set()

    def value(self, value: object) -> object:
        if isinstance(value, str):
            return self._string(value)
        if isinstance(value, bytes | bytearray | memoryview):
            return f"[binary data, {len(bytes(cast('bytes', value)))} bytes]"
        if id(value) in self._active or len(self._active) >= _MAX_DEPTH:
            # Never the value itself: it may hold the data being removed.
            return _NotShown("{...}" if isinstance(value, Mapping) else "[...]")
        self._active.add(id(value))
        try:
            return self._container(value)
        finally:
            self._active.discard(id(value))

    def _container(self, value: object) -> object:
        if _inline_media(value):
            return self._media_block(value)
        if block_type(value) in _FILE_TYPES:
            fields = _fields(value)
            if fields is not None:
                redacted = self.redact_file(fields)
                return value if redacted == fields else redacted
        if isinstance(value, list | tuple | set | frozenset):
            items = list(cast("list[object]", value))
            new = [self.value(item) for item in items]
            if all(a is b for a, b in zip(items, new, strict=True)):
                return cast("object", value)
            return tuple(new) if isinstance(value, tuple) else new
        fields = _fields(cast("object", value))
        if fields is None:
            return value
        cleaned = {self.value(key): self.value(item) for key, item in fields.items()}
        same = all(a is b and fields[a] is cleaned[b] for a, b in zip(fields, cleaned, strict=True))
        return value if same else cleaned

    def _media_block(self, block: object) -> object:
        read = _read_entry(block)
        self.media.extend(read.media)
        self._blocks += 1
        kind = block_type(block)
        marker = read.text if read.unreadable else f"[{kind}]"
        fields = _fields(block) or {}
        extras = {k: self.value(v) for k, v in fields.items() if k not in _BLOCK_KEYS}
        return {**extras, "type": kind, "data": marker} if extras else marker

    def redact_file(self, fields: dict[str, object]) -> dict[str, object]:
        """Return a file or media block with its inline data replaced."""
        if _inline_media(fields):
            self.media.extend(_read_entry(fields).media)
        is_text = "text" in (fields.get("type"), fields.get("source_type"))
        out: dict[str, object] = {}
        for key, item in fields.items():
            is_data = key in ("base64", "file_data") or (key == "data" and not is_text)
            if is_data and isinstance(item, str | bytes):
                self._blocks += 1
                out[key] = _FILE_REMOVED
            elif key in _NESTED_KEYS and isinstance(item, Mapping):
                out[key] = self.redact_file(dict(cast("Mapping[str, object]", item)))
            else:
                out[key] = self.value(item)
        return out

    def _string(self, value: str) -> str:
        parts = split_content(value)
        self.media.extend(parts.media)
        text = value if parts.text == value else parts.text
        # Tools often hand blocks over as JSON, where no data URL gives them away.
        if '"type"' not in text or not text.lstrip().startswith(("{", "[")):
            return text
        inner = _Cleaner()
        try:
            cleaned = inner.value(json.loads(text))
            if not inner._blocks:
                return text
            encoded = json.dumps(cleaned, default=str)
        except (ValueError, RecursionError):
            return text
        self.media.extend(inner.media)
        self._blocks += inner._blocks
        return encoded


class _NotShown:
    """Stands for a value that is not walked, and reads as ``str`` writes a cycle."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __repr__(self) -> str:
        return self._text
