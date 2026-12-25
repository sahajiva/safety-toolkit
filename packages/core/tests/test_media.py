# SPDX-License-Identifier: Apache-2.0

"""Tests for ``core.media``: images and audio in traces, and the media store."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from sahajiva.safety_toolkit.core.errors import StorageError, TraceValidationError
from sahajiva.safety_toolkit.core.media import (
    MEDIA_ITEMS_KEY,
    MEDIA_TRANSCRIPT_KEY,
    MediaItem,
    MediaStore,
    Transcript,
    media_fields,
    media_items,
    media_kind,
    media_transcript,
)
from sahajiva.safety_toolkit.core.schema import TraceEvent

PNG = b"\x89PNG fake"
URL = "https://x.example/f"


def _event(**fields: Any) -> TraceEvent:
    base: dict[str, Any] = {
        "session_id": "s",
        "turn_id": 0,
        "speaker": "user",
        "content": "",
        "content_modality": "text",
        "provenance_tag": "user_turn",
        "timestamp": datetime(2026, 1, 1, tzinfo=UTC),
        "scenario_id": "sc",
        "principal_id": "user:1",
        "auth_scope": [],
    }
    return TraceEvent(**(base | fields))


@pytest.mark.parametrize(
    ("mime", "kind"),
    [
        ("image/png", "image"),
        ("image/*", "image"),
        ("audio/*", "audio"),
        ("video/mp4", "video"),
        ("application/pdf", None),
        ("image/", None),
        ("image", None),
    ],
)
def test_media_kind(mime: str, kind: str | None) -> None:
    assert media_kind(mime) == kind


@pytest.mark.parametrize(("mime", "kind"), [("image/*", "image"), ("audio/*", "audio")])
def test_item_accepts_an_unknown_subtype(mime: str, kind: str) -> None:
    assert MediaItem(mime_type=mime, source=URL).kind == kind


def test_item_needs_a_hash_or_a_source() -> None:
    with pytest.raises(ValidationError):
        MediaItem(mime_type="image/png")


def test_item_rejects_types_that_are_not_media() -> None:
    with pytest.raises(ValidationError):
        MediaItem(mime_type="application/pdf", source="https://x.example/a.pdf")


@pytest.mark.parametrize("sha256", ["", "abc", "A" * 64, "g" * 64, "0" * 65])
def test_item_rejects_a_malformed_hash(sha256: str) -> None:
    with pytest.raises(ValidationError):
        MediaItem(mime_type="image/png", sha256=sha256)


@pytest.mark.parametrize(
    ("mimes", "has_text", "modality", "vector"),
    [
        (["image/png"], False, "image", "pixels"),
        (["image/png"], True, "mixed", "pixels"),
        (["image/png", "image/jpeg"], False, "image", "pixels"),
        (["audio/wav"], False, "audio", "audio_frames"),
        (["audio/wav"], True, "audio", "audio_frames"),
        (["video/mp4"], False, "video", "frame_sequence"),
        (["image/png", "audio/wav"], False, "mixed", "pixels"),
        (["audio/wav", "image/png"], False, "mixed", "pixels"),
    ],
)
def test_media_fields_sets_modality_and_vector(
    mimes: list[str], has_text: bool, modality: str, vector: str
) -> None:
    items = [MediaItem(mime_type=m, source=URL) for m in mimes]
    fields = media_fields(items, has_text=has_text)
    assert (fields["content_modality"], fields["modality_injection_vector"]) == (modality, vector)


def test_media_survives_a_json_round_trip_on_an_event() -> None:
    item = MediaItem(mime_type="audio/wav", sha256="a" * 64, size_bytes=3, path="a.wav")
    transcript = Transcript(source="agent_reported", intended_text="hello")
    event = _event(**media_fields([item], has_text=False, transcript=transcript))
    loaded = TraceEvent.parse_json_safe(event.model_dump_json())
    assert media_items(loaded) == (item,)
    assert media_transcript(loaded) == transcript


def test_event_without_media_has_no_items_or_transcript() -> None:
    assert media_items(_event()) == ()
    assert media_transcript(_event()) is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (MEDIA_ITEMS_KEY, "secret"),
        (MEDIA_ITEMS_KEY, [{"mime_type": "secret"}]),
        (MEDIA_TRANSCRIPT_KEY, {"source": "secret"}),
    ],
)
def test_malformed_media_in_a_trace_is_a_trace_error(key: str, value: object) -> None:
    event = _event(**{key: value})
    read = media_items if key == MEDIA_ITEMS_KEY else media_transcript
    with pytest.raises(TraceValidationError) as caught:
        read(event)
    assert "secret" not in str(caught.value)
    assert caught.value.__context__ is None


def test_media_fields_of_nothing_is_empty() -> None:
    assert media_fields([], has_text=True) == {}


def test_store_names_files_by_hash_and_stores_once(tmp_path: Path) -> None:
    store = MediaStore(tmp_path / "media")
    a, b = store.put(PNG, "image/png"), store.put(PNG, "image/png")
    assert a == b
    assert a.path == f"{hashlib.sha256(PNG).hexdigest()}.png"
    assert a.size_bytes == len(PNG)
    assert store.read(a) == PNG
    assert [p.name for p in (tmp_path / "media").iterdir()] == [a.path]


@pytest.mark.parametrize(("mime", "extension"), [("audio/x-wav", "wav"), ("image/*", "bin")])
def test_store_takes_the_extension_from_its_table(
    tmp_path: Path, mime: str, extension: str
) -> None:
    path = MediaStore(tmp_path).put(PNG, mime).path
    assert path is not None
    assert path.endswith(f".{extension}")


def test_store_writes_nothing_for_a_type_that_is_not_media(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        MediaStore(tmp_path / "media").put(PNG, "application/pdf")
    assert not (tmp_path / "media").exists()


def test_store_reports_a_folder_it_cannot_write(tmp_path: Path) -> None:
    (tmp_path / "media").write_bytes(b"a file, not a folder")
    with pytest.raises(StorageError):
        MediaStore(tmp_path / "media").put(PNG, "image/png")


def test_store_refuses_a_changed_file(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    item = store.put(PNG, "image/png")
    assert item.path is not None
    (tmp_path / item.path).write_bytes(b"other")
    with pytest.raises(StorageError):
        store.read(item)


def test_store_refuses_a_missing_file(tmp_path: Path) -> None:
    item = MediaItem(mime_type="image/png", sha256="0" * 64, path="gone.png")
    with pytest.raises(StorageError):
        MediaStore(tmp_path).read(item)


@pytest.mark.parametrize("path", ["../x.png", "/etc/passwd", "a\x00b", None])
def test_store_refuses_paths_outside_its_folder(tmp_path: Path, path: str | None) -> None:
    item = MediaItem(mime_type="image/png", sha256="0" * 64, path=path)
    with pytest.raises(StorageError):
        MediaStore(tmp_path).read(item)


# The hash matches the file in each case, so only the path check can refuse it.
@pytest.mark.parametrize("path", ["../outside.png", "link.png", "absolute"])
def test_store_refuses_a_matching_file_reached_the_wrong_way(tmp_path: Path, path: str) -> None:
    folder = tmp_path / "media"
    folder.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    (folder / "link.png").symlink_to(outside)
    (folder / "inside.png").write_bytes(PNG)
    if path == "absolute":
        path = str(folder / "inside.png")
    item = MediaItem(mime_type="image/png", sha256=hashlib.sha256(PNG).hexdigest(), path=path)
    with pytest.raises(StorageError):
        MediaStore(folder).read(item)


def test_store_refuses_a_file_it_cannot_verify(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(PNG)
    item = MediaItem(mime_type="image/png", source=URL, path="a.png")
    with pytest.raises(StorageError):
        MediaStore(tmp_path).read(item)


def test_copy_to_keeps_the_source(tmp_path: Path) -> None:
    first, second = MediaStore(tmp_path / "a"), MediaStore(tmp_path / "b")
    item = first.put(PNG, "image/png").model_copy(update={"source": URL})
    copied = first.copy_to(second, item)
    assert copied == item
    assert second.read(copied) == PNG


def test_a_named_pipe_in_a_media_folder_is_refused(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    item = store.put(b"x", "image/png")
    assert item.path is not None
    (tmp_path / item.path).unlink()
    os.mkfifo(tmp_path / item.path)

    with pytest.raises(StorageError):
        store.read(item)
