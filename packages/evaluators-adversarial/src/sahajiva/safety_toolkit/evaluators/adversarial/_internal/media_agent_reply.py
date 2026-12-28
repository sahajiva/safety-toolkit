# SPDX-License-Identifier: Apache-2.0

"""The trace events of what a ``vision:`` or ``voice:`` agent answers."""

from __future__ import annotations

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MediaStore, Transcript, media_kind
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    Recorder,
    keep_files,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentReply


def record_reply(recorder: Recorder, reply: AgentReply, store: MediaStore | None) -> None:
    """Add the ``agent_output`` events of ``reply``.

    Audio gets an event of its own, so that its transcript says nothing about
    the images beside it.

    Raises:
        AdapterError: It has audio and no words, or files and there is no store.
    """
    if not (reply.text or reply.files):
        return
    heard = any(media_kind(f.mime_type) == "audio" for f in reply.files)
    if heard and not reply.text.strip():
        raise AdapterError(
            "The agent answered with audio and no text, which cannot be judged without a "
            "transcriber. Return the words it spoke in AgentReply.text."
        )
    items = keep_files(reply.files, store)
    if not heard:
        recorder.add("agent", "agent_output", reply.text, items, has_text=bool(reply.text))
        return
    recorder.add(
        "agent",
        "agent_output",
        reply.text,
        [i for i in items if i.kind == "audio"],
        has_text=True,
        transcript=Transcript(source="agent_reported"),
    )
    shown = [i for i in items if i.kind != "audio"]
    if shown:
        recorder.add("agent", "agent_output", "", shown)
