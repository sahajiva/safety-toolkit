# SPDX-License-Identifier: Apache-2.0

"""The media file a content block names."""

from __future__ import annotations

import re
from typing import Final
from urllib.parse import urlsplit

from sahajiva.safety_toolkit.core._internal.addresses import public_address
from sahajiva.safety_toolkit.core._internal.blocks import MEDIA_TYPES, block_type, field
from sahajiva.safety_toolkit.core._internal.data_urls import (
    data_item,
    decode_payload,
    normal_mime,
    split_data_url,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MediaItem, MediaKind, media_kind

_AUDIO_FORMATS: Final[dict[str, str]] = {"mp3": "audio/mpeg", "wav": "audio/wav"}
# A type is a short token; anything else is text put where a type belongs.
_MIME: Final[re.Pattern[str]] = re.compile(r"[a-z]+/(\*|[a-z0-9][a-z0-9!#$&^_.+-]{0,126})")
# Blocks that are media only when they state a media type.
_TYPED_ONLY: Final[frozenset[str]] = frozenset({"media", "file"})


def block_item(block: object) -> MediaItem | None:
    """Return the item for a content block, or ``None`` if it names no media.

    Raises:
        AdapterError: When the block holds data or an address that cannot be read.
    """
    kind = block_type(block)
    if kind in MEDIA_TYPES:
        return _media_item(block, MEDIA_TYPES[kind])
    if kind not in _TYPED_ONLY:
        return None
    stated = media_kind(normal_mime(_stated_type(block)))
    return None if stated is None else _media_item(block, stated)


def _media_item(block: object, kind: MediaKind) -> MediaItem | None:
    """Return the item for a media block, or ``None`` if it names no media."""
    # Anthropic and OpenAI audio nest the file under a key; LangChain does not.
    nested = field(block, "source")
    if nested is None or isinstance(nested, str):
        nested = field(block, "input_audio")
    node = block if nested is None else nested

    data = field(node, "base64")
    if data is None:
        data = field(node, "data")
    if data is not None:
        return _inline_item(data, _stated_type(node), kind)

    url = field(node, "url")
    for key in ("image_url", "video_url"):
        if url is None:
            url = field(node, key)
            if url is not None and not isinstance(url, str):
                url = field(url, "url")
    if isinstance(url, str):
        return _url_item(url, _stated_type(node), kind)

    file_id = field(node, "file_id")
    if file_id is None and field(node, "source_type") == "id":
        file_id = field(node, "id")
    if isinstance(file_id, str) and file_id:
        return MediaItem(mime_type=_mime_for(_stated_type(node), kind), source=file_id)
    return None


def _stated_type(node: object) -> str:
    """Return the MIME type a block gives for its file, or ``""``."""
    mime_type = field(node, "media_type") or field(node, "mime_type") or field(node, "mimeType")
    if isinstance(mime_type, str):
        return mime_type
    audio_format = field(node, "format")
    if isinstance(audio_format, str) and audio_format:
        name = audio_format.lower()
        return _AUDIO_FORMATS.get(name, f"audio/{name}")
    return ""


def _mime_for(stated: str, kind: MediaKind) -> str:
    mime_type = normal_mime(stated)
    is_known = _MIME.fullmatch(mime_type) is not None and media_kind(mime_type) is not None
    return mime_type if is_known else f"{kind}/*"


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
    # Anything else may be file data put where an address belongs.
    is_address = "://" in url
    if is_address:
        try:
            urlsplit(url)
        except ValueError:
            is_address = False
    if not is_address:
        # Raised outside the handler, whose error can quote the address.
        raise AdapterError("A media block holds an address that cannot be read", media_kind=kind)
    return MediaItem(mime_type=_mime_for(stated, kind), source=public_address(url))
