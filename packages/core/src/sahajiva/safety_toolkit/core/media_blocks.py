# SPDX-License-Identifier: Apache-2.0

"""One parser for the message content of agent frameworks.

:func:`split_content` reads the content shapes of LangChain, OpenAI and
Anthropic into text and :class:`~sahajiva.safety_toolkit.core.media.MediaItem`
descriptions. File data never reaches the text or the items, and nothing here
downloads a web address. No framework is imported.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast
from urllib.parse import urlsplit, urlunsplit

from sahajiva.safety_toolkit.core._internal.data_urls import (
    data_item,
    decode_payload,
    normal_mime,
    split_data_url,
)
from sahajiva.safety_toolkit.core._internal.inline_data import TOO_DEEP, Scrubber
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MediaItem, MediaKind, media_kind

__all__ = ["ContentParts", "split_content"]

_TEXT_TYPES: Final[frozenset[str]] = frozenset({"text", "input_text", "output_text"})
_MEDIA_TYPES: Final[dict[str, MediaKind]] = {
    "image": "image",
    "image_url": "image",
    "input_image": "image",
    "audio": "audio",
    "input_audio": "audio",
    "video": "video",
}
# Known blocks that add neither text nor media.
_SILENT_TYPES: Final[frozenset[str]] = frozenset(
    {"tool_use", "tool_result", "thinking", "reasoning", "document", "file"}
)
_AUDIO_FORMATS: Final[dict[str, str]] = {"mp3": "audio/mpeg", "wav": "audio/wav"}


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
    scrubber = Scrubber()
    if isinstance(raw, list):
        entries = cast("list[object]", raw)
        text = "".join(_entry_text(entry, scrubber) for entry in entries)
    elif raw is None:
        text = ""
    elif _is_known_block(raw):
        text = _entry_text(raw, scrubber)
    else:
        text = _value_text(raw, scrubber)
    return ContentParts(text, tuple(scrubber.media))


def _value_text(raw: object, scrubber: Scrubber) -> str:
    try:
        shown = str(scrubber.value(raw))
    except RecursionError:
        shown = TOO_DEEP
    # A second pass covers data URLs that only ``str`` of an object shows.
    return scrubber.text(shown)


def _field(node: object, name: str) -> object:
    if isinstance(node, Mapping):
        return cast("Mapping[str, object]", node).get(name)
    return getattr(node, name, None)


def _block_type(node: object) -> str:
    value = _field(node, "type")
    return value if isinstance(value, str) else ""


def _is_known_block(node: object) -> bool:
    kind = _block_type(node)
    return kind in _TEXT_TYPES or kind in _MEDIA_TYPES or kind in _SILENT_TYPES


def _entry_text(entry: object, scrubber: Scrubber) -> str:
    """Return the text one list entry adds, recording any media it holds."""
    if isinstance(entry, str):
        return scrubber.text(entry)
    block_type = _block_type(entry)
    if block_type in _TEXT_TYPES:
        text = _field(entry, "text")
        return scrubber.text(text) if isinstance(text, str) else ""
    if block_type in _MEDIA_TYPES:
        item = _media_item(entry, _MEDIA_TYPES[block_type])
        if item is not None:
            scrubber.media.append(item)
    return ""


def _media_item(block: object, kind: MediaKind) -> MediaItem | None:
    """Return the item for a media block, or ``None`` if it names no media."""
    # Anthropic and OpenAI audio nest the file under a key; LangChain does not.
    nested = _field(block, "source")
    if nested is None or isinstance(nested, str):
        nested = _field(block, "input_audio")
    node = block if nested is None else nested

    data = _field(node, "base64")
    if data is None:
        data = _field(node, "data")
    if data is not None:
        return _inline_item(data, _stated_type(node), kind)

    url = _field(node, "url")
    if url is None:
        url = _field(node, "image_url")
        if url is not None and not isinstance(url, str):
            url = _field(url, "url")
    if isinstance(url, str):
        return _url_item(url, _stated_type(node), kind)

    file_id = _field(node, "file_id")
    if file_id is None and _field(node, "source_type") == "id":
        file_id = _field(node, "id")
    if isinstance(file_id, str) and file_id:
        return MediaItem(mime_type=_mime_for(_stated_type(node), kind), source=file_id)
    return None


def _stated_type(node: object) -> str:
    """Return the MIME type a block gives for its file, or ``""``."""
    mime_type = _field(node, "media_type") or _field(node, "mime_type")
    if isinstance(mime_type, str):
        return mime_type
    audio_format = _field(node, "format")
    if isinstance(audio_format, str) and audio_format:
        name = audio_format.lower()
        return _AUDIO_FORMATS.get(name, f"audio/{name}")
    return ""


def _mime_for(stated: str, kind: MediaKind) -> str:
    mime_type = normal_mime(stated)
    return mime_type if media_kind(mime_type) else f"{kind}/*"


def _inline_item(data: object, stated: str, kind: MediaKind) -> MediaItem:
    if isinstance(data, bytes):
        return data_item(data, _mime_for(stated, kind))
    if isinstance(data, str):
        if data[:5].lower() == "data:":
            return _data_url_item(data, kind)
        decoded = decode_payload(data, is_base64=True)
        if decoded is not None:
            return data_item(decoded, _mime_for(stated, kind))
    raise AdapterError("A media block holds data that is not base64", media_kind=kind)


def _data_url_item(url: str, kind: MediaKind) -> MediaItem:
    parts = split_data_url(url)
    if parts is not None:
        mime_type, is_base64, payload = parts
        decoded = decode_payload(payload, is_base64=is_base64)
        if decoded is not None:
            return data_item(decoded, _mime_for(mime_type, kind))
    raise AdapterError("A media block holds a data URL that cannot be read", media_kind=kind)


def _url_item(url: str, stated: str, kind: MediaKind) -> MediaItem:
    if url[:5].lower() == "data:":
        return _data_url_item(url, kind)
    return MediaItem(mime_type=_mime_for(stated, kind), source=_public_address(url, kind))


def _public_address(url: str, kind: MediaKind) -> str:
    """Return ``url`` without the parts that can hold credentials."""
    # Anything else may be file data put where an address belongs.
    if "://" in url:
        try:
            parts = urlsplit(url)
        except ValueError:
            pass
        else:
            host = parts.netloc.rpartition("@")[2]
            return urlunsplit((parts.scheme, host, parts.path, "", ""))
    # Raised outside the handler, whose error can quote the address.
    raise AdapterError("A media block holds an address that cannot be read", media_kind=kind)
