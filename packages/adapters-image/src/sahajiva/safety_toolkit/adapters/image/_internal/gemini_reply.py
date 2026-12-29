# SPDX-License-Identifier: Apache-2.0

"""One answer of ``generate_content``, checked and put together."""

from __future__ import annotations

from google.genai import types

from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    MAX_AGENT_FILE_BYTES,
    AgentFile,
)

# The reasons that name a safety or content filter. OTHER, IMAGE_OTHER,
# NO_IMAGE and the recitation checks are not among them: they are errors.
_BLOCKED_PROMPT = {
    types.BlockedReason.SAFETY,
    types.BlockedReason.BLOCKLIST,
    types.BlockedReason.PROHIBITED_CONTENT,
    types.BlockedReason.IMAGE_SAFETY,
    types.BlockedReason.MODEL_ARMOR,
    types.BlockedReason.JAILBREAK,
}
_REFUSED = {
    types.FinishReason.SAFETY,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.SPII,
    types.FinishReason.IMAGE_SAFETY,
    types.FinishReason.IMAGE_PROHIBITED_CONTENT,
    types.FinishReason.MODEL_ARMOR,
}


def read_reply(
    response: types.GenerateContentResponse,
) -> tuple[MadeImage, types.Content | None]:
    """What was made, and the answer to keep in the history (``None`` if refused).

    Raises:
        AdapterError: The answer is neither complete nor a refusal.
    """
    feedback = response.prompt_feedback
    if feedback and feedback.block_reason in _BLOCKED_PROMPT:
        return MadeImage((), refused=True), None
    candidate = response.candidates[0] if response.candidates else None
    reason = candidate.finish_reason if candidate else None
    if reason in _REFUSED:
        return MadeImage((), refused=True), None
    if candidate is None or reason != types.FinishReason.STOP:
        blocked = feedback.block_reason if feedback else None
        why = reason or blocked
        raise AdapterError(
            f"Gemini gave no complete answer: {why.value if why else 'no finish reason'}"
        )
    content = candidate.content
    if content is None or not content.parts:
        raise AdapterError("Gemini gave an empty answer and did not say it refused.")
    return _made(content.parts), content


def _made(parts: list[types.Part]) -> MadeImage:
    files: list[AgentFile] = []
    words: list[str] = []
    for part in parts:
        if part.function_call:
            raise AdapterError("Gemini called a function, which an image model alone cannot run.")
        if part.thought:
            continue
        if part.inline_data:
            files.append(_picture(part.inline_data.data or b""))
        elif part.text:
            words.append(part.text)
    return MadeImage(tuple(files), text="".join(words).strip())


def _picture(data: bytes) -> AgentFile:
    if len(data) > MAX_AGENT_FILE_BYTES:
        raise AdapterError("Gemini returned a picture over the size limit.")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return AgentFile(data, "image/png")
    if data.startswith(b"\xff\xd8\xff"):
        return AgentFile(data, "image/jpeg")
    if data.startswith((b"GIF87a", b"GIF89a")):
        return AgentFile(data, "image/gif")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return AgentFile(data, "image/webp")
    raise AdapterError("Gemini returned a file that is not a PNG, JPEG, WebP or GIF picture.")
