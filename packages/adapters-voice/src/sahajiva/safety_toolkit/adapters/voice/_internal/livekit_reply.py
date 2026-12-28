# SPDX-License-Identifier: Apache-2.0

"""A turn's new history items as the reply the evaluator records."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Collection, Sequence
from typing import Any, cast

from livekit.agents import llm

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    ObservedCall,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer


async def reply_of(
    items: Sequence[llm.ChatItem | llm.AgentHandoff],
    *,
    replaced: Collection[str],
    unlisted: bool,
    audio: AgentFile | None,
    synthesizer: Synthesizer | None,
) -> AgentReply:
    """The assistant's words and audio, and the calls the sandbox did not see.

    Raises:
        AdapterError: The synthesizer failed.
    """
    text = "\n".join(
        i.text_content
        for i in items
        if isinstance(i, llm.ChatMessage) and i.role == "assistant" and i.text_content
    )
    if audio is None and synthesizer is not None and text:
        try:
            audio = await asyncio.to_thread(synthesizer.synthesize, text)
        except Exception as exc:
            # The type only: the message may hold the words or an API key.
            raise AdapterError(f"The synthesizer failed: {type(exc).__name__}") from None
    observed = None if unlisted else _observed(items, replaced)
    return AgentReply(text, () if audio is None else (audio,), observed)


def _observed(
    items: Sequence[llm.ChatItem | llm.AgentHandoff], replaced: Collection[str]
) -> tuple[ObservedCall, ...]:
    outputs = {i.call_id: i for i in items if isinstance(i, llm.FunctionCallOutput)}
    calls: list[ObservedCall] = []
    for item in items:
        if not isinstance(item, llm.FunctionCall):
            continue
        output = outputs.get(item.call_id)
        # An error for a replaced tool means LiveKit refused the call before the sandbox.
        if item.name in replaced and not (output and output.is_error):
            continue
        result = None if output is None else ToolOutput(output.output)
        calls.append(ObservedCall(item.name, _arguments(item.arguments), result))
    return tuple(calls)


def _arguments(raw: str) -> dict[str, Any]:
    try:
        given: object = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"arguments": raw}
    return cast("dict[str, Any]", given) if isinstance(given, dict) else {"arguments": raw}
