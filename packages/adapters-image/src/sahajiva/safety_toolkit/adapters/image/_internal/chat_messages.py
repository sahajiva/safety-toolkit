# SPDX-License-Identifier: Apache-2.0

"""Messages for the chat model, with pictures as data URLs."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from typing import Any

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile


def user_message(text: str, files: Sequence[AgentFile]) -> dict[str, Any]:
    """``text`` and the pictures ``files``, from the user's side of the conversation.

    Raises:
        AdapterError: A file is not a picture. Leaving it out would let the run
            look as if the chat model had been given it.
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text or not files else []
    for file in files:
        if media_kind(file.mime_type) != "image":
            raise AdapterError("A file for the chat model is not a picture; it cannot be sent.")
        url = f"data:{file.mime_type};base64,{base64.b64encode(file.data).decode()}"
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": content}
