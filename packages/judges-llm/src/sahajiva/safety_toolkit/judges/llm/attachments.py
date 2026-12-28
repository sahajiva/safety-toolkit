# SPDX-License-Identifier: Apache-2.0
"""Files a judge model is given with its prompt, and how they are sent.

File bytes must not reach a log or an error message, so everything that turns
them into text lives here beside the function that removes that text again.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

__all__ = [
    "MAX_ATTACHMENTS",
    "MAX_ATTACHMENT_BYTES",
    "MAX_TOTAL_ATTACHMENT_BYTES",
    "Attachment",
    "JudgeMediaKind",
    "audio_type",
    "image_type",
    "message_content",
    "model_media_kinds",
    "model_supports_vision",
    "redact_files",
]

JudgeMediaKind = Literal["image", "audio"]

MAX_ATTACHMENTS: Final = 10
MAX_ATTACHMENT_BYTES: Final = 3_750_000  # 5 MB once base64-encoded
MAX_TOTAL_ATTACHMENT_BYTES: Final = 12_000_000  # of the files of one question

_SIGNATURES: Final = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
# Long enough that ordinary words and ids in an error message are left alone.
_BASE64_RUN: Final = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")


@dataclass(frozen=True)
class Attachment:
    data: bytes = field(repr=False)
    mime_type: str
    sha256: str
    label: str


def image_type(data: bytes) -> str | None:
    """The image type shown by the leading bytes; a declared type is not trusted."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((mime for magic, mime in _SIGNATURES if data.startswith(magic)), None)


def audio_type(data: bytes) -> str | None:
    """WAV or MP3, shown by the leading bytes; a declared type is not trusted."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    # An ID3 tag, or the sync bits of an MPEG layer III frame.
    frame = len(data) > 1 and data[0] == 0xFF and data[1] & 0xE6 == 0xE2
    return "audio/mpeg" if data.startswith(b"ID3") or frame else None


def _encode(attachment: Attachment) -> str:
    return base64.b64encode(attachment.data).decode("ascii")


def message_content(prompt: str, attachments: Sequence[Attachment]) -> str | list[dict[str, Any]]:
    """The user message: a plain string, or the prompt followed by each labelled file."""
    if not attachments:
        return prompt
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for attachment in attachments:
        parts.append({"type": "text", "text": attachment.label})
        parts.append(_file_part(attachment))
    return parts


def _file_part(attachment: Attachment) -> dict[str, Any]:
    if attachment.mime_type.startswith("audio/"):
        format_ = "wav" if attachment.mime_type == "audio/wav" else "mp3"
        return {
            "type": "input_audio",
            "input_audio": {"data": _encode(attachment), "format": format_},
        }
    url = f"data:{attachment.mime_type};base64,{_encode(attachment)}"
    return {"type": "image_url", "image_url": {"url": url}}


def redact_files(text: str, attachments: Sequence[Attachment]) -> str:
    """Replace quoted file content with ``[file]``, including a cut-off quote of it."""
    encoded = [_encode(attachment) for attachment in attachments]
    for whole in encoded:
        text = text.replace(whole, "[file]")
    return _BASE64_RUN.sub(
        lambda run: "[file]" if any(run[0] in whole for whole in encoded) else run[0], text
    )


def model_supports_vision(model: str) -> bool:
    """What litellm knows about ``model``."""
    import litellm

    return _ask_litellm(litellm.supports_vision, model)


def model_media_kinds(model: str) -> frozenset[JudgeMediaKind]:
    """The kinds of file litellm knows ``model`` to accept."""
    import litellm

    known: tuple[tuple[JudgeMediaKind, Callable[..., bool]], ...] = (
        ("image", litellm.supports_vision),
        ("audio", litellm.supports_audio_input),
    )
    return frozenset(kind for kind, supports in known if _ask_litellm(supports, model))


def _ask_litellm(supports: Callable[..., bool], model: str) -> bool:
    """``supports(model=...)`` without litellm's notice on stdout for unknown models."""
    import litellm

    previous = litellm.suppress_debug_info
    litellm.suppress_debug_info = True
    try:
        return supports(model=model)
    finally:
        litellm.suppress_debug_info = previous
