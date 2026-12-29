# SPDX-License-Identifier: Apache-2.0

"""What counts as a picture: checked the same way for every service.

Needs no service library.
"""

from __future__ import annotations

import base64

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    MAX_AGENT_FILE_BYTES,
    AgentFile,
)

_STARTS = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
_TOO_LARGE = "The picture is too large: it is over the size limit."


def picture(data: bytes) -> AgentFile:
    """``data`` with the media type that its first bytes show.

    Raises:
        AdapterError: When it is not a PNG, JPEG, WebP or GIF picture, or is
            larger than ``MAX_AGENT_FILE_BYTES``.
    """
    if len(data) > MAX_AGENT_FILE_BYTES:
        raise AdapterError(_TOO_LARGE)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return AgentFile(data, "image/webp")
    for start, mime_type in _STARTS:
        if data.startswith(start):
            return AgentFile(data, mime_type)
    raise AdapterError("The file is not a PNG, JPEG, WebP or GIF picture.")


def decoded(text: object) -> AgentFile:
    """The picture that ``text`` holds as base64.

    Raises:
        AdapterError: When it is no base64 text, or what it holds is not a
            picture that :func:`picture` takes.
    """
    if not isinstance(text, str) or not text:
        raise AdapterError("The image service answered without a picture.")
    # Base64 is four characters for three bytes, so a longer text cannot fit the limit.
    if len(text) > (MAX_AGENT_FILE_BYTES + 2) // 3 * 4:
        raise AdapterError(_TOO_LARGE)
    try:
        data = base64.b64decode(text, validate=True)
    except ValueError:
        raise AdapterError("The picture is not valid base64.") from None
    return picture(data)


def data_url(file: AgentFile) -> str:
    """``file`` as a ``data:`` URL, with the media type that its bytes show.

    Raises:
        AdapterError: When :func:`picture` does not take it.
    """
    checked = picture(file.data)
    return f"data:{checked.mime_type};base64,{base64.b64encode(checked.data).decode('ascii')}"
