# SPDX-License-Identifier: Apache-2.0

"""Finding the files inside a value, without changing it or writing it out.

What is found are the exact strings and bytes that are files. The caller
replaces them where they stand in the text the agent's model read, so nothing
here can add or remove any other word.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Final, cast

from pydantic import BaseModel

from sahajiva.safety_toolkit.core._internal.addresses import ADDRESS, marked_address
from sahajiva.safety_toolkit.core._internal.block_media import block_item
from sahajiva.safety_toolkit.core._internal.blocks import (
    MEDIA_TYPES,
    block_type,
    field,
    fields_of,
)
from sahajiva.safety_toolkit.core._internal.encoded import blob_marker, is_file
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MediaItem

_FILE_TYPES: Final[frozenset[str]] = frozenset({"file", "input_file", "document", "media"})
# Where a block keeps its file.
_PAYLOAD_KEYS: Final[tuple[str, ...]] = ("base64", "file_data", "data")
# Where a block keeps an address, which is sometimes given the file itself.
_ADDRESS_KEYS: Final[tuple[str, ...]] = ("url", "image_url", "video_url", "source")
# What shows that the ``data`` of a document is encoded, and not its words.
_DECLARATIONS: Final[tuple[str, ...]] = ("media_type", "mime_type", "mimeType", "format")
# A shorter run is no file, and could be used to take a word out of the text.
_MIN_PAYLOAD: Final[int] = 16
# A shorter run where an address belongs is likely a relative path.
_MIN_MISPLACED: Final[int] = 64
_NESTED_KEYS: Final[tuple[str, ...]] = ("source", "input_audio", "file")
# An untrusted object can make new children for ever.
_MAX_NODES: Final[int] = 1_000_000


class Files:
    """The files found in one value."""

    def __init__(self) -> None:
        self.payloads: set[str] = set()
        self.blobs: dict[str, str] = {}
        self.addresses: dict[str, str] = {}
        self.media: list[MediaItem] = []
        self.unreadable = False
        # Whether a field ``str`` leaves out holds a file. Its object still
        # holds it, so it cannot go into a trace as it is.
        self.hidden = False


def find_files(value: object) -> Files:
    """Walk ``value`` and collect its files. What cannot be read is skipped."""
    files = Files()
    waiting: list[object] = [value]
    # Holds each value too, so that the id of a temporary one is not used again.
    seen: dict[int, object] = {}
    visited = 0
    while waiting and visited < _MAX_NODES:
        node = waiting.pop()
        visited += 1
        if isinstance(node, str):
            waiting.extend(parsed_json(node))
        elif isinstance(node, bytes | bytearray | memoryview):
            _add_blob(cast("bytes | bytearray | memoryview", node), files)
        elif id(node) not in seen:
            seen[id(node)] = node
            if block_type(node) in MEDIA_TYPES or block_type(node) in _FILE_TYPES:
                _read_block(node, files)
            shown, hidden = _children(node)
            files.hidden = files.hidden or any(map(_is_inline_file, hidden))
            waiting.extend(reversed(shown))
    return files


def _children(node: object) -> tuple[list[object], list[object]]:
    """The values ``str`` of ``node`` may show, and those of fields hidden from it."""
    try:
        if isinstance(node, Mapping):
            pairs = cast("Mapping[object, object]", node).items()
            return [part for pair in pairs for part in pair], []
        if isinstance(node, list | tuple | set | frozenset):
            return list(cast("list[object]", node)), []
        if isinstance(node, BaseModel):
            declared = type(node).model_fields
            items = cast("list[tuple[str, object]]", list(node))
            named = [(k not in declared or declared[k].repr, v) for k, v in items]
        elif dataclasses.is_dataclass(node) and not isinstance(node, type):
            named = [(f.repr, getattr(node, f.name)) for f in dataclasses.fields(node)]
        else:
            return [], []
    except Exception:  # the watched agent's value; what cannot be read is skipped
        return [], []
    return [v for is_shown, v in named if is_shown], [v for is_shown, v in named if not is_shown]


def _is_inline_file(value: object) -> bool:
    if isinstance(value, str):
        return value[:5].lower() == "data:"
    return isinstance(value, bytes | bytearray | memoryview)


def parsed_json(text: str) -> list[object]:
    """What a JSON string holds: tools often hand blocks over that way."""
    if '"' not in text or not text.lstrip().startswith(("{", "[")):
        return []
    try:
        return [json.loads(text, object_pairs_hook=_keep_repeated)]
    except (ValueError, RecursionError):
        return []


def _keep_repeated(pairs: list[tuple[str, object]]) -> object:
    """Keep the values of a repeated key, which a dict would drop."""
    kept = dict(pairs)
    if len(kept) == len(pairs):
        return kept
    block = {k: kept[k] for k in ("type", "mime_type", "media_type") if k in kept}
    return [kept, *({**block, k: v} for k, v in pairs if kept[k] is not v)]


def _add_blob(data: bytes | bytearray | memoryview, files: Files) -> None:
    # A memoryview prints as its address, so there is nothing of it to replace.
    if isinstance(data, memoryview) or (marker := blob_marker(bytes(data))) is None:
        return
    files.blobs[repr(bytes(data))] = marker
    if isinstance(data, bytearray):
        # ``bytearray`` escapes quotes in its own way.
        files.blobs[repr(data).removeprefix("bytearray(").removesuffix(")")] = marker


def _read_block(block: object, files: Files) -> None:
    """Note the file of a media or file block, and describe it if it is media."""
    nested = (field(block, key) for key in _NESTED_KEYS)
    parts = [block, *(part for part in nested if part is not None)]
    inline = _note_payloads(block, parts, files)
    try:
        found = block_item(block)
    except AdapterError:
        has_address = any(field(block, k) is not None for k in ("url", "image_url", "video_url"))
        files.unreadable = files.unreadable or inline or has_address
        found = None
    # A ``file`` block that names a media type is a media block too.
    if found is not None or block_type(block) in MEDIA_TYPES:
        _note_addresses(parts, files)
    if found is not None:
        files.media.append(found)


def _note_payloads(block: object, parts: list[object], files: Files) -> bool:
    """Note the encoded files the block holds, and return whether it holds data."""
    declared = block_type(block) in MEDIA_TYPES or any(
        field(part, key) is not None for part in parts for key in _DECLARATIONS
    )
    inline = False
    for part in parts:
        kinds = (field(part, "type"), field(part, "source_type"))
        for key in _PAYLOAD_KEYS:
            item = field(part, key)
            inline = inline or isinstance(item, str | bytes)
            is_words = key == "data" and ("text" in kinds or not (declared or "base64" in kinds))
            if not is_words:
                _add_payload(item, _MIN_PAYLOAD, files)
        if block_type(block) in MEDIA_TYPES:
            for key in _ADDRESS_KEYS:
                item = field(part, key)
                inner = field(item, "url")
                _add_payload(item if inner is None else inner, _MIN_MISPLACED, files)
    return inline


def _add_payload(item: object, min_length: int, files: Files) -> None:
    if isinstance(item, str) and is_file(item, min_length=min_length):
        files.payloads.add("".join(item.split()).replace("\\/", "/"))


def _note_addresses(parts: list[object], files: Files) -> None:
    """Note the addresses in a media block that hold a user, a query or a fragment."""
    for part in parts:
        for name, item in (fields_of(part) or {}).items():
            inner = field(item, "url") if name.endswith("_url") else None
            value = item if inner is None else inner
            if not isinstance(value, str) or value[:5].lower() == "data:":
                continue
            found = [match[0] for match in ADDRESS.finditer(value)]
            if name in _ADDRESS_KEYS and len(value.split()) == 1:
                found.append(value)
            for address in found:
                public = marked_address(address)
                if public != address:
                    files.addresses[address] = public
