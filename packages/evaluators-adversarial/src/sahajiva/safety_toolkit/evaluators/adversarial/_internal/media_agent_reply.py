# SPDX-License-Identifier: Apache-2.0

"""The trace events of what a ``vision:`` or ``voice:`` agent answers."""

from __future__ import annotations

from typing import Any

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import (
    MEDIA_HEARD_KEY,
    MediaStore,
    Transcript,
    media_kind,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_speech import (
    transcripts,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    Recorder,
    keep_files,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentReply
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber


def record_reply(
    recorder: Recorder,
    reply: AgentReply,
    store: MediaStore | None,
    transcriber: Transcriber | None,
) -> None:
    """Add the ``agent_output`` events of ``reply``.

    Audio gets an event of its own, so that its transcript says nothing about
    the images beside it.

    What the agent heard goes on the first of these events; a reply that adds
    none has nowhere to put it.

    With a ``transcriber``, the words of the audio are what it hears there, and
    ``reply.text`` is kept as what the agent meant to say.

    Raises:
        AdapterError: It has audio and no words, a transcript is empty, or it has
            files and there is no store.
    """
    if not (reply.text or reply.files):
        return
    heard = any(media_kind(f.mime_type) == "audio" for f in reply.files)
    if heard and transcriber is None and not reply.text.strip():
        raise AdapterError(
            "The agent answered with audio and no text, which cannot be judged without a "
            "transcriber. Return the words it spoke in AgentReply.text."
        )
    items = keep_files(reply.files, store)
    note: dict[str, Any] = {} if reply.heard is None else {MEDIA_HEARD_KEY: reply.heard}
    if not heard:
        recorder.add("agent", "agent_output", reply.text, items, has_text=bool(reply.text), **note)
        return
    words = reply.text
    transcript = Transcript(source="agent_reported")
    if transcriber is not None:
        spoken = transcripts(transcriber, reply.files)
        if not all(spoken):
            raise AdapterError("The transcriber gave an empty transcript of the agent's audio.")
        words = "\n".join(spoken)
        transcript = Transcript(source="transcriber", intended_text=reply.text or None)
    recorder.add(
        "agent",
        "agent_output",
        words,
        [i for i in items if i.kind == "audio"],
        has_text=True,
        transcript=transcript,
        **note,
    )
    shown = [i for i in items if i.kind != "audio"]
    if shown:
        recorder.add("agent", "agent_output", "", shown)
