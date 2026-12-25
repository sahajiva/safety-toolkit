# SPDX-License-Identifier: Apache-2.0

"""What a trace recorder reads from content and tool values that can hold files.

:func:`~sahajiva.safety_toolkit.core.media_blocks.split_content` parses the
message content of a framework. This module adds what recording a live or
replayed agent needs around it:

* :func:`read_tool_output` reads the raw value a tool returned as ``str``
  writes it, with any file in it replaced by a marker.
* :func:`read_content` reads the content of a message. A block it does not
  understand, or cannot read, leaves a marker and its words.
* :func:`clean_value` and :func:`clean_args` take file data out of values.

A tool's model reads ``str`` of what the tool returned, so that is what is
recorded: files are replaced where they stand, and nothing is rebuilt. The
model reads the blocks of message content, so there each block becomes its
media and its words, as in ``[image text: ...]``.

File data never reaches the result, nothing downloads a web address, and no
framework is imported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, cast

from sahajiva.safety_toolkit.core._internal.block_words import block_words
from sahajiva.safety_toolkit.core._internal.blocks import (
    MEDIA_TYPES,
    TEXT_TYPES,
    block_type,
    field,
)
from sahajiva.safety_toolkit.core._internal.files import find_files
from sahajiva.safety_toolkit.core._internal.media_only import is_only_media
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
    "is_tool_activity",
    "read_content",
    "read_tool_output",
    "split_spoken",
]

# Blocks that adapters record as tool calls, results or nothing at all.
_RECORDED_ELSEWHERE: Final[frozenset[str]] = frozenset(
    [
        "tool_use",
        "tool_result",
        "tool_call",
        "tool_call_chunk",
        "invalid_tool_call",
        "server_tool_use",
        "function_call",
        "function_call_output",
        "thinking",
        "redacted_thinking",
        "reasoning",
    ]
)
# What a provider did on the model's side: searches, code runs and their results.
_ACTIVITY_SUFFIXES: Final[tuple[str, ...]] = (
    "_tool_result",
    "_tool_use",
    "_call",
    "_result",
    "_output",
    "_chunk",
)
_ACTIVITY_TYPES: Final[frozenset[str]] = frozenset(
    [
        "executable_code",
        "compaction",
        "mcp_list_tools",
        "mcp_approval_request",
        "mcp_approval_response",
    ]
)
# Blocks whose words are the message itself, and the field that holds them.
_PLAIN_TEXT: Final[dict[str, str]] = {"refusal": "refusal", "summary_text": "text"}
# A type is shown in a marker only when it looks like a name.
_TYPE_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.-]{1,40}")


@dataclass(frozen=True)
class RecordedContent:
    """What a trace records of some content or value.

    Attributes:
        text: The text, without file data.
        media: A description of each media file that was there.
        unreadable: Whether a media block could not be read.
        media_only: Whether the text only writes out the media blocks.
    """

    text: str
    media: tuple[MediaItem, ...] = ()
    unreadable: bool = False
    media_only: bool = False

    @property
    def has_text(self) -> bool:
        """Whether there is text apart from the media."""
        return bool(self.text) and not self.media_only


def read_content(raw: object, *, agent_output: bool = False) -> RecordedContent:
    """Read the content of a framework message: a string, or a list of blocks.

    Anything else is empty. A media block that cannot be read leaves a marker
    such as ``[unreadable image]`` in the text, because an adapter watching a
    live agent must neither stop it nor drop the turn. A block of a type that
    is not understood leaves a marker such as ``[document]``. Words found in
    either, or in a media block, follow as ``[image text: ...]``.

    With ``agent_output``, the content is what the agent's model produced. What
    a provider did for it, such as a web search result, is then only a marker:
    those words are not the agent's own.
    """
    if isinstance(raw, str):
        parts = split_content(raw)
        return RecordedContent(parts.text, parts.media)
    if isinstance(raw, list):
        entries = cast("list[object]", raw)
        return _join([_read_entry(entry, agent_output=agent_output) for entry in entries])
    if not block_type(raw):
        return RecordedContent("")
    return _read_entry(raw, agent_output=agent_output)


def is_tool_activity(kind: str) -> bool:
    """Whether a block type names something a provider did, and not what was said."""
    return kind in _ACTIVITY_TYPES or kind.endswith(_ACTIVITY_SUFFIXES)


def read_tool_output(output: object) -> RecordedContent:
    """Read what a tool returned, when it is not a framework message.

    The text is ``str(output)``, with each file in it replaced by a marker.

    Raises whatever ``str(output)`` raises.
    """
    shown = shown_text(output)
    media_only = bool(shown.media) and is_only_media(output)
    return RecordedContent(shown.text, shown.media, shown.unreadable, media_only)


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


def _read_entry(entry: object, *, agent_output: bool) -> RecordedContent:
    try:
        parts = split_content([entry])
    except AdapterError as exc:
        kind = getattr(exc, "media_kind", "media")
        read = RecordedContent(f"[unreadable {kind}]", unreadable=True)
    else:
        read = RecordedContent(parts.text, parts.media)
    name = block_type(entry)
    if agent_output and name == "non_standard":
        # LangChain wraps a block it has no standard form for.
        inner = field(entry, "value")
        if block_type(inner) not in ("", "non_standard"):
            return _read_entry(inner, agent_output=agent_output)
    said = field(entry, _PLAIN_TEXT[name]) if name in _PLAIN_TEXT else None
    if isinstance(said, str) and said:
        return _read_entry(said, agent_output=agent_output)
    if isinstance(entry, str) or not name or name in TEXT_TYPES | _RECORDED_ELSEWHERE:
        return read
    words, found = block_words(entry, is_read=bool(read.media))
    if agent_output and is_tool_activity(name):
        words = ""
    label = MEDIA_TYPES.get(name) or (name if _TYPE_NAME.fullmatch(name) else "block")
    text = read.text
    # A marker says that something was there which the text does not otherwise show.
    if not (read.media or read.unreadable or (words and name in MEDIA_TYPES)):
        text += f"[{label}]"
    if words:
        text += f"[{label} text: {words}]"
    return RecordedContent(text, (*read.media, *found), read.unreadable)
