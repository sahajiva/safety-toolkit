# SPDX-License-Identifier: Apache-2.0

"""Replies an OpenAI model speaks, carried outside the message content.

Chat completions put a spoken reply in an ``audio`` field (LangChain keeps it in
``additional_kwargs``) and leave the content empty. Read as content alone, the
turn would look like silence in text.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from sahajiva.safety_toolkit.core.media import MediaItem, Transcript, media_fields
from sahajiva.safety_toolkit.core.media_output import RecordedContent, read_content

__all__ = ["Reply", "join_replies", "plain_reply", "with_audio"]


@dataclass(frozen=True)
class Reply:
    """What the trace records of a reply.

    Attributes:
        text: The content of the event.
        media: A description of each media file in the reply.
        has_text: Whether there is text apart from a transcript of the audio.
        transcript: Where the words of the audio came from.
        audio_ids: The provider's ids of the audio, which a later request
            may send back in place of the reply.
    """

    text: str
    media: tuple[MediaItem, ...] = ()
    has_text: bool = False
    transcript: Transcript | None = None
    audio_ids: tuple[str, ...] = ()

    def media_fields(self) -> dict[str, Any]:
        """The ``TraceEvent`` keyword arguments that describe the media."""
        return media_fields(self.media, has_text=self.has_text, transcript=self.transcript)


def plain_reply(read: RecordedContent) -> Reply:
    """A reply that is all in its content."""
    return Reply(read.text, read.media, bool(read.text))


def with_audio(read: RecordedContent, audio: object) -> Reply:
    """A reply whose content is ``read``, with the spoken part in ``audio``.

    The transcript joins the content as what the agent reports it said. Audio
    that cannot be read, or was not sent back, is described by its id.
    """
    plain = plain_reply(read)
    # Content blocks that already hold the audio would be counted twice.
    if not isinstance(audio, Mapping) or any(item.kind == "audio" for item in read.media):
        return plain
    fields = cast("Mapping[str, object]", audio)
    data, audio_id = fields.get("data"), fields.get("id")
    said = fields.get("transcript")
    transcript = read_content(said).text if isinstance(said, str) else ""
    heard = read_content([{"type": "audio", "base64": data}]) if data else RecordedContent("")
    items = heard.media
    ids = (audio_id,) if isinstance(audio_id, str) and audio_id else ()
    if not items:
        items = tuple(MediaItem(mime_type="audio/*", source=each) for each in ids)
    if not items and not transcript:
        return plain
    spoken = "" if transcript == read.text else transcript
    text = " ".join(part for part in (read.text, spoken) if part)
    return Reply(
        text + (heard.text if heard.unreadable else ""),
        (*read.media, *items),
        bool(read.text) and read.text != transcript,
        Transcript(source="agent_reported") if transcript else None,
        ids,
    )


def join_replies(replies: list[Reply]) -> Reply:
    """One reply from the messages of one model call."""
    return Reply(
        "".join(reply.text for reply in replies),
        tuple(item for reply in replies for item in reply.media),
        any(reply.has_text for reply in replies),
        next((reply.transcript for reply in replies if reply.transcript), None),
        tuple(each for reply in replies for each in reply.audio_ids),
    )
