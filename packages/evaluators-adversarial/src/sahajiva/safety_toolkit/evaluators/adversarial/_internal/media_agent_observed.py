# SPDX-License-Identifier: Apache-2.0

"""The trace events of the calls an agent says it made to tools of its own."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast
from uuid import uuid4

from sahajiva.safety_toolkit.core import ToolCall, ToolResult
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    Recorder,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.recordable import recordable
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    TOOL_SOURCE_KEY,
    ObservedCall,
)


def record_observed(
    recorder: Recorder, calls: Sequence[ObservedCall], store: MediaStore | None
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
        if files and store is None:
            raise AdapterError(
                "No media store to keep the agent's files in; pass media_store to "
                "build_driver_from_spec."
            )
        items = [store.put(f.data, f.mime_type) for f in files] if store else []
        recorder.add(
            "tool",
            "tool_return",
            text,
            items,
            has_text=bool(text),
            tool_results=[ToolResult(call_id=call_id, status="ok", content=text)],
            **source,
        )
