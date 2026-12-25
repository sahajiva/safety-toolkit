# SPDX-License-Identifier: Apache-2.0

"""The words a content block holds beside, or instead of, its file."""

from __future__ import annotations

import re
from typing import Final, cast

from sahajiva.safety_toolkit.core._internal.addresses import (
    ADDRESS,
    marked_address,
)
from sahajiva.safety_toolkit.core._internal.blocks import MEDIA_TYPES, block_type, fields_of
from sahajiva.safety_toolkit.core._internal.encoded import is_file, read_bytes
from sahajiva.safety_toolkit.core._internal.files import find_files
from sahajiva.safety_toolkit.core._internal.shown import media_of
from sahajiva.safety_toolkit.core._internal.url_scan import replace_data_urls
from sahajiva.safety_toolkit.core.media import MediaItem

# Fields whose short values are settings. Anything longer, or spaced, is words.
_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    [
        "type",
        "mime_type",
        "mimeType",
        "media_type",
        "format",
        "detail",
        "id",
        "index",
        "file_id",
        "source_type",
        "cache_control",
        "annotations",
        "meta",
        "_meta",
        "providerData",
        "provider_data",
    ]
)
_MAX_SETTING: Final[int] = 64
_CARRIER_TYPES: Final[frozenset[str]] = frozenset(MEDIA_TYPES) | {"file", "input_file", "document"}
_PAYLOAD_KEYS: Final[tuple[str, ...]] = ("base64", "data", "file_data")
_ADDRESS_KEYS: Final[tuple[str, ...]] = ("url", "image_url", "video_url", "source")
# A run this long with no break may be encoded data, whether or not it decodes.
_LONG_RUN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9+/_=-]{32,}")
_HIDDEN_RUN: Final[str] = "[encoded data, not shown]"


def block_words(block: object, *, is_read: bool) -> tuple[str, list[MediaItem]]:
    """Return the words the fields of a block hold, and any media in them.

    ``is_read`` says that the block's file was read, so that the fields it came
    from hold the file or its address, and not words.
    """
    files = find_files(block)
    # Addresses elsewhere than in a block that carries a file are left as written.
    carries_file = is_read or block_type(block) in _CARRIER_TYPES
    words: list[str] = []
    media: list[MediaItem] = []
    waiting: list[tuple[str, object]] = [("", block)]
    # Each container once, so that one that holds itself ends.
    seen: dict[int, object] = {}
    while waiting:
        key, node = waiting.pop()
        if isinstance(node, bytes):
            node = read_bytes(node)[1]
        if isinstance(node, str):
            # The files a tool output would lose are the files here too.
            if len(node.split(" ")) == 1 and "".join(node.split()) in files.payloads:
                continue
            text = _words_of(node, key, media, is_read=is_read, carries_file=carries_file)
            if any(char.isalnum() for char in text):
                words.append(text)
        elif id(node) not in seen:
            seen[id(node)] = node
            waiting.extend(reversed(_entries(key, node)))
    # A block that was not read may hold media further in.
    return " ".join(words), media if is_read else list(media_of(files, media))


def _entries(key: str, node: object) -> list[tuple[str, object]]:
    if isinstance(node, list | tuple):
        return [(key, item) for item in cast("list[object]", node)]
    entries: list[tuple[str, object]] = []
    for name, item in (fields_of(node) or {}).items():
        # A name with spaces is a sentence, not a name.
        if len(str(name).split()) > 1:
            entries.append(("", str(name)))
        entries.append((str(name), item))
    return entries


def _words_of(
    value: str, key: str, media: list[MediaItem], *, is_read: bool, carries_file: bool
) -> str:
    has_space = len(value.split()) > 1
    if key in _SETTING_KEYS and len(value) <= _MAX_SETTING and not has_space:
        return ""
    if key in _PAYLOAD_KEYS + _ADDRESS_KEYS and is_read and value[:5].lower() == "data:":
        return ""
    if key in _PAYLOAD_KEYS and is_read and is_file(value, min_length=1):
        return ""
    if key in _ADDRESS_KEYS and not has_space:
        if is_read and ADDRESS.fullmatch(value):
            # The item holds the address, unless its query held words.
            marked = marked_address(value)
            return marked if "; words: " in marked else ""
        if carries_file and "://" not in value:
            return marked_address(value)
    text, found = replace_data_urls(value)
    media.extend(found)
    return _readable(text, carries_file=carries_file)


def _readable(text: str, *, carries_file: bool) -> str:
    """Mark long encoded runs, and cut the addresses of a block that carries a file."""
    kept: list[str] = []
    done = 0
    for match in ADDRESS.finditer(text):
        address = marked_address(match[0]) if carries_file else match[0]
        kept += [_LONG_RUN.sub(_hide, text[done : match.start()]), address]
        done = match.end()
    kept.append(_LONG_RUN.sub(_hide, text[done:]))
    return "".join(kept).strip()


def _hide(run: re.Match[str]) -> str:
    return _HIDDEN_RUN if is_file(run[0], min_length=32) else run[0]
