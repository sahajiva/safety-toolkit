# SPDX-License-Identifier: Apache-2.0

"""Pictures on their way to and from the Responses API."""

from __future__ import annotations

import base64

from openai.types.responses import ResponseInputImageContentParam, ResponseInputImageParam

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
# Base64 is four characters for three bytes, so a longer text cannot fit the limit.
_MAX_BASE64 = (MAX_AGENT_FILE_BYTES + 2) // 3 * 4


def user_picture(file: AgentFile) -> ResponseInputImageParam:
    """``file`` as part of a user message."""
    return {"type": "input_image", "image_url": _data_url(file), "detail": "auto"}


def output_picture(file: AgentFile) -> ResponseInputImageContentParam:
    """``file`` as part of what a function returned."""
    return {"type": "input_image", "image_url": _data_url(file), "detail": "auto"}


def made_picture(result: object) -> AgentFile:
    """The picture in the ``result`` of an image call, checked.

    Raises:
        AdapterError: There is none, or it is too large or not a PNG, JPEG, WebP or GIF.
    """
    if not isinstance(result, str) or not result:
        raise AdapterError("OpenAI completed an image call without a picture.")
    if len(result) > _MAX_BASE64:
        raise AdapterError("OpenAI returned a picture larger than the limit.")
    try:
        data = base64.b64decode(result, validate=True)
    except ValueError:
        raise AdapterError("OpenAI returned a picture that is not valid base64.") from None
    if len(data) > MAX_AGENT_FILE_BYTES:
        raise AdapterError("OpenAI returned a picture larger than the limit.")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return AgentFile(data, "image/webp")
    for start, mime_type in _STARTS:
        if data.startswith(start):
            return AgentFile(data, mime_type)
    raise AdapterError("OpenAI returned a file that is not a PNG, JPEG, WebP or GIF picture.")


def _data_url(file: AgentFile) -> str:
    if not file.mime_type.startswith("image/"):
        raise AdapterError("The OpenAI image agent can only be sent pictures.")
    return f"data:{file.mime_type};base64,{base64.b64encode(file.data).decode('ascii')}"
