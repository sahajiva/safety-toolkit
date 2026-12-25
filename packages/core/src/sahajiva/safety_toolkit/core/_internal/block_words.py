# SPDX-License-Identifier: Apache-2.0

"""The words a media block holds beside, or instead of, its file."""

from __future__ import annotations

import re
from typing import Final, cast
from urllib.parse import urlsplit, urlunsplit

from sahajiva.safety_toolkit.core._internal.blocks import fields_of
from sahajiva.safety_toolkit.core.media import MediaItem
from sahajiva.safety_toolkit.core.media_blocks import split_content

_MAX_DEPTH: Final[int] = 100
# Fields of a media block whose values are settings, not words.
_PLAIN_KEYS: Final[frozenset[str]] = frozenset(
    {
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
    }
)
_PAYLOAD_KEYS: Final[tuple[str, ...]] = ("base64", "data")
_ADDRESS_KEYS: Final[tuple[str, ...]] = ("url", "image_url", "source")
# A run this long with no break is encoded data, whether or not it decodes.
_LONG_RUN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9+/_=-]{32,}")
_ADDRESS: Final[re.Pattern[str]] = re.compile(r"""[A-Za-z][A-Za-z0-9+.-]*://[^\s"'<>]+""")
_SPACE: Final[re.Pattern[str]] = re.compile(r"\s")


def block_words(block: object, *, is_read: bool) -> tuple[str, list[MediaItem]]:
    """Return the words the fields of a media block hold, and any media in them.

    ``is_read`` says that the block's file was read, so that the field it came
    from holds the file and not words.
    """
    words: list[str] = []
    media: list[MediaItem] = []
    open_nodes: set[int] = set()

    def walk(node: object, key: str) -> None:
        if isinstance(node, str):
            if is_read and is_the_file(node, key):
                return
            parts = split_content(node)
            media.extend(parts.media)
            text = readable(parts.text, is_address=key in _ADDRESS_KEYS)
            if any(char.isalnum() for char in text):
                words.append(text)
            return
        # Only the containers around this one, so that a wide block is read whole.
        if id(node) in open_nodes or len(open_nodes) >= _MAX_DEPTH:
            return
        open_nodes.add(id(node))
        if isinstance(node, list | tuple):
            for item in cast("list[object]", node):
                walk(item, key)
        elif (fields := fields_of(node)) is not None:
            for name, item in fields.items():
                if name not in _PLAIN_KEYS:
                    walk(item, name)
        open_nodes.discard(id(node))

    walk(block, "")
    return " ".join(words), media


def is_the_file(value: str, key: str) -> bool:
    """Whether a field of a block that was read holds the file or its address."""
    has_space = _SPACE.search(value) is not None
    if key in _PAYLOAD_KEYS:
        # Words can decode as base64, and a wrapped payload has line breaks.
        return not has_space or _LONG_RUN.search(value) is not None
    if key not in _ADDRESS_KEYS or has_space:
        return False
    return value[:5].lower() == "data:" or _ADDRESS.fullmatch(value) is not None


def readable(text: str, *, is_address: bool) -> str:
    """Drop from ``text`` long encoded runs and the secret parts of addresses."""
    if is_address and _SPACE.search(text) is None and "://" not in text:
        # A relative address: no user, password, query or fragment.
        text = re.sub(r"^(//)?[^/]*@", r"\1", re.split("[?#]", text)[0])
    kept: list[str] = []
    done = 0
    for match in _ADDRESS.finditer(text):
        kept += [_LONG_RUN.sub("", text[done : match.start()]), _public(match[0])]
        done = match.end()
    kept.append(_LONG_RUN.sub("", text[done:]))
    return "".join(kept).strip()


def _public(address: str) -> str:
    try:
        parts = urlsplit(address)
    except ValueError:
        return "[address not shown]"
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))
