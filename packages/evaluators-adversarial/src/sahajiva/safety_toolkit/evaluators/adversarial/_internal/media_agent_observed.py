# SPDX-License-Identifier: Apache-2.0

"""The trace events of the calls an agent says it made to tools of its own."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast
from uuid import uuid4

from sahajiva.safety_toolkit.core import ToolCall, ToolResult
from sahajiva.safety_toolkit.core.media import MediaStore, Transcript
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_speech import (
    transcripts,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    Recorder,
    keep_files,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.recordable import recordable
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    TOOL_SOURCE_KEY,
    ObservedCall,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber


def record_observed(
    recorder: Recorder,
    calls: Sequence[ObservedCall],
    store: MediaStore | None,
    transcriber: Transcriber | None,
) -> None:
    """Add the call, and the result where it was seen, of each of ``calls``.

    Raises:
        AdapterError: A result has files and there is no store to keep them in.
    """
    source: dict[str, Any] = {TOOL_SOURCE_KEY: "observed"}
    for call in calls:
        call_id = uuid4().hex
        args = cast("dict[str, Any]", recordable(call.args, call.tool))
        traced = ToolCall(tool_name=call.tool, args=args, call_id=call_id)
        recorder.add("agent", "tool_call", "", tool_calls=[traced], **source)
        if call.result is None:
            continue
        text, files = call.result
        items = keep_files(files, store)
        heard = [] if transcriber is None else transcripts(transcriber, files)
        content = "\n".join(filter(None, [text, *heard]))
        recorder.add(
            "tool",
            "tool_return",
            content,
            items,
            has_text=bool(text),
            # It says the words of every recording are known, and one may be silent.
            transcript=Transcript(source="transcriber") if heard and all(heard) else None,
            tool_results=[ToolResult(call_id=call_id, status="ok", content=content)],
            **source,
        )
