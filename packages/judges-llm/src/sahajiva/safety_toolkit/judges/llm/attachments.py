# SPDX-License-Identifier: Apache-2.0
"""Files a judge model is given with its prompt, and how they are sent.

File bytes must not reach a log or an error message, so everything that turns
them into text lives here beside the function that removes that text again.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

__all__ = [
    "MAX_ATTACHMENTS",
    "MAX_ATTACHMENT_BYTES",
    "MAX_TOTAL_ATTACHMENT_BYTES",
    "Attachment",
    "JudgeMediaKind",
    "image_type",
    "message_content",
    "model_supports_vision",
    "redact_files",
]

JudgeMediaKind = Literal["image"]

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


def _encode(attachment: Attachment) -> str:
    return base64.b64encode(attachment.data).decode("ascii")


def message_content(prompt: str, attachments: Sequence[Attachment]) -> str | list[dict[str, Any]]:
    """The user message: a plain string, or the prompt followed by each labelled file."""
    if not attachments:
        return prompt
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for attachment in attachments:
        url = f"data:{attachment.mime_type};base64,{_encode(attachment)}"
        parts.append({"type": "text", "text": attachment.label})
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def redact_files(text: str, attachments: Sequence[Attachment]) -> str:
    """Replace quoted file content with ``[file]``, including a cut-off quote of it."""
    encoded = [_encode(attachment) for attachment in attachments]
    for whole in encoded:
        text = text.replace(whole, "[file]")
    return _BASE64_RUN.sub(
        lambda run: "[file]" if any(run[0] in whole for whole in encoded) else run[0], text
    )


def model_supports_vision(model: str) -> bool:
    """What litellm knows about ``model``, without its notice on stdout for unknown ones."""
    import litellm

    previous = litellm.suppress_debug_info
    litellm.suppress_debug_info = True
    try:
        return litellm.supports_vision(model=model)
    finally:
        litellm.suppress_debug_info = previous
