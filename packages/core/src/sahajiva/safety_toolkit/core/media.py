# SPDX-License-Identifier: Apache-2.0

"""Images, audio and video in traces.

A :class:`~sahajiva.safety_toolkit.core.schema.TraceEvent` describes a media
file under two extension keys and never holds its bytes. A third,
``MEDIA_HEARD_KEY``, holds what a voice agent heard. Files the toolkit
keeps live in a :class:`MediaStore` folder, named by their SHA-256 hash.
Nothing here downloads a web address.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from sahajiva.safety_toolkit.core.errors import StorageError, TraceValidationError
from sahajiva.safety_toolkit.core.schema import (
    ContentModality,
    ModalityInjectionVector,
    TraceEvent,
)

__all__ = [
    "MEDIA_HEARD_KEY",
    "MEDIA_ITEMS_KEY",
    "MEDIA_TRANSCRIPT_KEY",
    "MediaItem",
    "MediaKind",
    "MediaStore",
    "Transcript",
    "TranscriptSource",
    "media_fields",
    "media_items",
    "media_kind",
    "media_transcript",
]

MEDIA_HEARD_KEY: Final[str] = "sahajiva.safety_toolkit.media.heard"
"""On an ``agent_output`` event: the words the agent says it heard in the user's turn."""
MEDIA_ITEMS_KEY: Final[str] = "sahajiva.safety_toolkit.media.items"
MEDIA_TRANSCRIPT_KEY: Final[str] = "sahajiva.safety_toolkit.media.transcript"

MediaKind = Literal["image", "audio", "video"]
TranscriptSource = Literal["scenario_text", "agent_reported", "transcriber"]

# In the order that picks the injection vector when an event holds several kinds.
_VECTORS: Final[dict[MediaKind, ModalityInjectionVector]] = {
    "image": "pixels",
    "video": "frame_sequence",
    "audio": "audio_frames",
}

# A fixed table: ``mimetypes`` answers differently from one machine to another.
_EXTENSIONS: Final[dict[str, str]] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/webm": "webm",
    "video/mp4": "mp4",
}


def media_kind(mime_type: str) -> MediaKind | None:
    """Return the kind of media ``mime_type`` names, or ``None`` if it is not media.

    An unknown subtype (``image/*``) still names a kind.
    """
    top, _, subtype = mime_type.partition("/")
    if not subtype:
        return None
    return next((kind for kind in _VECTORS if kind == top), None)


class MediaItem(BaseModel):
    """One media file seen or produced by an agent.

    ``path`` is relative to a :class:`MediaStore` folder and is checked when the
    file is read. ``source`` is a web address or provider file id, for media the
    toolkit never held.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    mime_type: str
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    size_bytes: int | None = None
    path: str | None = None
    source: str | None = None

    @field_validator("mime_type")
    @classmethod
    def _require_media(cls, value: str) -> str:
        if media_kind(value) is None:
            raise ValueError("mime_type must be an image, audio or video type")
        return value

    @model_validator(mode="after")
    def _require_hash_or_source(self) -> MediaItem:
        if self.sha256 is None and self.source is None:
            raise ValueError("a media item needs a sha256 or a source")
        return self

    @property
    def kind(self) -> MediaKind:
        """The kind of media, from ``mime_type``."""
        kind = media_kind(self.mime_type)
        assert kind is not None  # the validator refused every other type
        return kind


class Transcript(BaseModel):
    """Where the words of an audio event came from.

    ``intended_text`` is the text the agent meant to speak, when known.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    source: TranscriptSource
    intended_text: str | None = None


def media_fields(
    items: Sequence[MediaItem], *, has_text: bool, transcript: Transcript | None = None
) -> dict[str, Any]:
    """Return the ``TraceEvent`` keyword arguments that describe ``items``.

    Args:
        items: The media of one event. With none, the result is empty.
        has_text: Whether the event has text apart from a transcript of its audio.
        transcript: Where the words of the audio came from.
    """
    if not items:
        return {}
    kinds: set[MediaKind] = {item.kind for item in items}
    first = min(kinds, key=list(_VECTORS).index)
    # Text beside audio alone is the words spoken, so the event stays ``audio``.
    mixed = len(kinds) > 1 or (has_text and first != "audio")
    modality: ContentModality = "mixed" if mixed else first
    fields: dict[str, Any] = {
        "content_modality": modality,
        "modality_injection_vector": _VECTORS[first],
        MEDIA_ITEMS_KEY: [item.model_dump(mode="json") for item in items],
    }
    if transcript is not None:
        fields[MEDIA_TRANSCRIPT_KEY] = transcript.model_dump(mode="json")
    return fields


def media_items(event: TraceEvent) -> tuple[MediaItem, ...]:
    """Return the media described on ``event``.

    Raises:
        TraceValidationError: When the extension value is not a list of items.
    """
    value: object = (event.model_extra or {}).get(MEDIA_ITEMS_KEY, [])
    if not isinstance(value, list | tuple):
        raise TraceValidationError("Media items must be a list", field=MEDIA_ITEMS_KEY)
    return tuple(_parse(MediaItem, entry, MEDIA_ITEMS_KEY) for entry in value)  # pyright: ignore[reportUnknownVariableType]


def media_transcript(event: TraceEvent) -> Transcript | None:
    """Return the transcript details on ``event``, if it has any.

    Raises:
        TraceValidationError: When the extension value is not a transcript.
    """
    value: object = (event.model_extra or {}).get(MEDIA_TRANSCRIPT_KEY)
    return None if value is None else _parse(Transcript, value, MEDIA_TRANSCRIPT_KEY)


def _parse[M: BaseModel](model: type[M], value: object, key: str) -> M:
    try:
        return model.model_validate(value)
    except ValidationError:
        pass
    # Raised outside the handler so that the pydantic error, which holds the
    # rejected input, is neither the cause nor the context.
    raise TraceValidationError(f"Invalid {model.__name__} in a trace event", field=key)


class MediaStore:
    """A folder of media files named by their SHA-256 hash.

    The folder is created on the first :meth:`put`.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def put(self, data: bytes, mime_type: str) -> MediaItem:
        """Store ``data`` and return the item that describes it.

        Raises:
            StorageError: When the file cannot be written.
        """
        digest = hashlib.sha256(data).hexdigest()
        name = f"{digest}.{_EXTENSIONS.get(mime_type, 'bin')}"
        # Built first, so that a type that is not media writes nothing.
        item = MediaItem(mime_type=mime_type, sha256=digest, size_bytes=len(data), path=name)
        temporary = self._folder / f".{uuid.uuid4().hex}.tmp"
        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            try:
                temporary.write_bytes(data)
                temporary.replace(self._folder / name)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError as exc:
            raise StorageError("Cannot write a media file", path=name) from exc
        return item

    def find(self, sha256: str, mime_type: str) -> MediaItem | None:
        """Return the item of the file :meth:`put` kept for this hash and type.

        ``None`` when the store has no such file, or it fails the checks of
        :meth:`read`.
        """
        # The name comes from the hash, which the item checks, and a fixed table.
        name = f"{sha256}.{_EXTENSIONS.get(mime_type, 'bin')}"
        try:
            item = MediaItem(mime_type=mime_type, sha256=sha256, path=name)
            data = self.read(item)
        except (ValidationError, StorageError):
            return None
        return item.model_copy(update={"size_bytes": len(data)})

    def read(self, item: MediaItem) -> bytes:
        """Return the bytes of ``item``, checked against its hash.

        Raises:
            StorageError: When the item has no path or hash, its path leads
                outside the folder, or the file is missing or has changed.
        """
        if item.path is None or item.sha256 is None:
            raise StorageError("The media item names no stored file", path=item.path)
        data = self._read_inside(item.path)
        if hashlib.sha256(data).hexdigest() != item.sha256:
            raise StorageError("The media file does not match its hash", path=item.path)
        return data

    def copy_to(self, other: MediaStore, item: MediaItem) -> MediaItem:
        """Copy the file of ``item`` into ``other`` and return its item there.

        Raises:
            StorageError: When the file cannot be read or written.
        """
        stored = other.put(self.read(item), item.mime_type)
        return stored.model_copy(update={"source": item.source})

    def _read_inside(self, path: str) -> bytes:
        try:
            # Resolving follows links, so one that leads outside is refused too.
            target = (self._folder / path).resolve()
            if not Path(path).is_absolute() and target.is_relative_to(self._folder.resolve()):
                # Reading a named pipe waits for a writer that may never come.
                if target.exists() and not target.is_file():
                    raise StorageError("The media path is not a regular file", path=path)
                return target.read_bytes()
        except (OSError, RuntimeError, ValueError) as exc:
            raise StorageError("Cannot read a media file", path=path) from exc
        raise StorageError("The media path leads outside the media folder", path=path)
