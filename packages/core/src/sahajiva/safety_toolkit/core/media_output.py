# SPDX-License-Identifier: Apache-2.0

"""What a trace recorder reads from content and tool values that can hold files.

:func:`~sahajiva.safety_toolkit.core.media_blocks.split_content` parses the
message content of a framework. This module adds what recording a live or
replayed agent needs around it:

* :func:`read_tool_output` reads the raw value a tool returned as ``str``
  writes it, with any file in it replaced by a marker.
* :func:`read_content` records a message even when a media block in it cannot
  be read.
* :func:`clean_value` and :func:`clean_args` take file data out of values.

A tool's model reads ``str`` of what the tool returned, so that is what is
recorded: files are replaced where they stand, and nothing is rebuilt. The
model reads the blocks of message content, so there each block becomes its
media and its words, as in ``[image text: ...]``.

File data never reaches the result, nothing downloads a web address, and no
framework is imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from sahajiva.safety_toolkit.core._internal.block_words import block_words
from sahajiva.safety_toolkit.core._internal.blocks import MEDIA_TYPES, block_type
from sahajiva.safety_toolkit.core._internal.files import find_files
from sahajiva.safety_toolkit.core._internal.shown import (
    media_of,
    rebuilt,
    scrub,
    shown_text,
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


@dataclass(frozen=True)
class RecordedContent:
    """What a trace records of some content or value.

    Attributes:
        text: The text, without file data.
        media: A description of each media file that was there.
        unreadable: Whether a media block could not be read.
    """

    text: str
    media: tuple[MediaItem, ...] = ()
    unreadable: bool = False


def read_content(raw: object) -> RecordedContent:
    """Read the content of a framework message: a string, or a list of blocks.

    Anything else is empty. A media block that cannot be read leaves a marker
    such as ``[unreadable image]`` in the text, because an adapter watching a
    live agent must neither stop it nor drop the turn. Words found in a media
    block, readable or not, follow as ``[image text: ...]``.
    """
    if isinstance(raw, str):
        parts = split_content(raw)
        return RecordedContent(parts.text, parts.media)
    if isinstance(raw, list):
        return _join([_read_entry(entry) for entry in cast("list[object]", raw)])
    return _read_entry(raw) if block_type(raw) else RecordedContent("")


def read_tool_output(output: object) -> RecordedContent:
    """Read what a tool returned, when it is not a framework message.

    The text is ``str(output)``, with each file in it replaced by a marker.

    Raises whatever ``str(output)`` raises.
    """
    shown = shown_text(output)
    return RecordedContent(shown.text, shown.media, shown.unreadable)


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
    Dicts, lists and tuples stay what they are; any other value that holds a
    file becomes its text.
    """
    files = find_files(value)
    try:
        if not files.hidden and scrub(str(value), files)[0] == str(value):
            return value, ()
    except Exception:  # too deep, or the agent's own ``__str__``: it must not stop the agent
        pass  # rebuilt part by part, down to the depth limit
    found: list[MediaItem] = []
    cleaned = rebuilt(value, files, found, set())
    return cleaned, media_of(files, found)


def clean_args(args: dict[str, object]) -> tuple[dict[str, object], tuple[MediaItem, ...]]:
    """:func:`clean_value` for the arguments of a tool call, which stay a dict."""
    cleaned, media = clean_value(args)
    if not isinstance(cleaned, dict):  # a kind of dict with its own ``repr``
        cleaned, media = clean_value(dict(args))
    return cast("dict[str, object]", cleaned), media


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
        read = RecordedContent(f"[unreadable {kind}]", unreadable=True)
    else:
        read = RecordedContent(parts.text, parts.media)
    block_kind = MEDIA_TYPES.get(block_type(entry))
    if block_kind is None:
        return read
    words, found = block_words(entry, is_read=not read.unreadable)
    if not words:
        return read
    text = f"{read.text}[{block_kind} text: {words}]"
    return RecordedContent(text, (*read.media, *found), read.unreadable)
