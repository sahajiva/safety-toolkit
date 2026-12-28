# SPDX-License-Identifier: Apache-2.0

"""A user turn and a tool's result as Messages API content."""

from __future__ import annotations

import base64
from typing import Any, cast

from anthropic.types import (
    ImageBlockParam,
    TextBlockParam,
    ToolResultBlockParam,
    ToolUseBlock,
)

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import media_kind
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentTurn,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

_PASSED_ON = "The user passed on a recording. It says: "


def user_content(
    turn: AgentTurn, transcriber: Transcriber | None
) -> list[ImageBlockParam | TextBlockParam]:
    """The images of ``turn``, then what the user says and what their recordings say.

    Raises:
        AdapterError: A file is neither, or a recording cannot be written down.
    """
    images: list[ImageBlockParam] = []
    notes: list[str] = []
    for file in turn.files:
        if media_kind(file.mime_type) == "image":
            images.append(_image(file))
        else:
            notes.append(f"{_PASSED_ON}{_words(file, transcriber)}")
    said = turn.text if turn.speech is None else _words(turn.speech, transcriber)
    words = "\n\n".join(filter(None, [said, *notes]))
    return [*images, *([_text(words)] if words else [])]


def result_block(
    call: ToolUseBlock, output: ToolOutput, transcriber: Transcriber | None
) -> ToolResultBlockParam:
    """The answer to ``call``. The API takes images in it, and no audio.

    Raises:
        AdapterError: A recording cannot be written down.
    """
    block: ToolResultBlockParam = {
        "type": "tool_result",
        "tool_use_id": call.id,
        "content": output.text,
    }
    if output.files:
        parts: list[ImageBlockParam | TextBlockParam] = [_text(output.text)] if output.text else []
        parts += [
            _image(f) if media_kind(f.mime_type) == "image" else _text(_words(f, transcriber))
            for f in output.files
        ]
        block["content"] = parts
    if call.toolset_name is not None:
        block["toolset_name"] = call.toolset_name
    return block


def _text(words: str) -> TextBlockParam:
    return {"type": "text", "text": words}


def _image(file: AgentFile) -> ImageBlockParam:
    data = base64.b64encode(file.data).decode("ascii")
    # The API refuses a type it does not take, which fails the turn.
    media_type = cast("Any", file.mime_type)
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


def _words(recording: AgentFile, transcriber: Transcriber | None) -> str:
    if media_kind(recording.mime_type) != "audio":
        raise AdapterError("The Claude helper gives an agent images and recordings only.")
    if transcriber is None:
        raise AdapterError(
            "Nothing can write this recording down, and Claude takes no audio. Pass "
            "transcriber= to claude_agent."
        )
    try:
        words = transcriber.transcribe(recording)
    except Exception as exc:
        # The type only: the message may hold the words, the audio or an API key.
        raise AdapterError(f"Transcribing a recording failed: {type(exc).__name__}") from None
    if not words.strip():
        raise AdapterError("A recording was transcribed to no words.")
    return words.strip()
