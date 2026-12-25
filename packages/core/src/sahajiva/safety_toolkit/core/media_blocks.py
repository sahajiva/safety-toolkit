# SPDX-License-Identifier: Apache-2.0

"""One parser for the message content of agent frameworks.

:func:`split_content` reads the content shapes of LangChain, OpenAI and
Anthropic into text and :class:`~sahajiva.safety_toolkit.core.media.MediaItem`
descriptions. File data never reaches the text or the items, and nothing here
downloads a web address. No framework is imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, cast

from sahajiva.safety_toolkit.core._internal.block_media import block_item
from sahajiva.safety_toolkit.core._internal.blocks import (
    MEDIA_TYPES,
    TEXT_TYPES,
    block_type,
    field,
)
from sahajiva.safety_toolkit.core._internal.shown import shown_text
from sahajiva.safety_toolkit.core._internal.url_scan import replace_data_urls
from sahajiva.safety_toolkit.core.media import MediaItem

__all__ = ["ContentParts", "split_content"]

# Known blocks that add neither text nor media.
_SILENT_TYPES: Final[frozenset[str]] = frozenset(
    {"tool_use", "tool_result", "thinking", "reasoning", "document", "file", "media"}
)
_TOO_DEEP: Final[str] = "[nested too deeply, not shown]"


@dataclass(frozen=True)
class ContentParts:
    """The text of some content, and the media that came with it."""

    text: str
    media: tuple[MediaItem, ...]


def split_content(raw: object) -> ContentParts:
    """Split framework content into text and media.

    Args:
        raw: A string, a block, or a list of strings and blocks. A block is a
            mapping or an object with a ``type``. In a list, other entries add
            nothing. Any other value, including a mapping of an unknown type,
            reads as ``str(raw)`` with its file data replaced.

    Raises:
        AdapterError: When a media block holds data or an address that cannot
            be read.
    """
    media: list[MediaItem] = []
    if isinstance(raw, str):
        # Words someone wrote: only data URLs are files, whatever they look like.
        text, media = replace_data_urls(raw)
    elif isinstance(raw, list):
        entries = cast("list[object]", raw)
        text = "".join(_entry_text(entry, media) for entry in entries)
    elif raw is None:
        text = ""
    elif _is_known_block(raw):
        text = _entry_text(raw, media)
    else:
        try:
            shown = shown_text(raw)
        except RecursionError:
            return ContentParts(_TOO_DEEP, ())
        return ContentParts(shown.text, shown.media)
    return ContentParts(text, tuple(media))


def _is_known_block(node: object) -> bool:
    kind = block_type(node)
    return kind in TEXT_TYPES or kind in MEDIA_TYPES or kind in _SILENT_TYPES


def _entry_text(entry: object, media: list[MediaItem]) -> str:
    """Return the text one list entry adds, recording any media it holds."""
    kind = block_type(entry)
    if isinstance(entry, str) or kind in TEXT_TYPES:
        value = entry if isinstance(entry, str) else field(entry, "text")
        if not isinstance(value, str):
            return ""
        text, found = replace_data_urls(value)
        media.extend(found)
        return text
    item = block_item(entry)
    if item is not None:
        media.append(item)
    return ""
