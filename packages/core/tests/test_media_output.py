# SPDX-License-Identifier: Apache-2.0

"""Tests for ``core.media_output``: what a recorder reads from content and tool values."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import pytest

from sahajiva.safety_toolkit.core.media import MediaItem
from sahajiva.safety_toolkit.core.media_output import (
    clean_args,
    clean_value,
    read_content,
    read_tool_output,
    split_spoken,
)

_DATA = b"\x89PNG\r\n\x1a\n-pixels-of-a-test-image-" * 3
B64 = base64.b64encode(_DATA).decode()
SHA = hashlib.sha256(_DATA).hexdigest()
IMAGE: dict[str, Any] = {"type": "image", "base64": B64, "mime_type": "image/png"}


@pytest.mark.parametrize(
    "output",
    [
        ["a", "b"],
        {"type": "file", "name": "a.txt"},
        [{"id": 1}, {"id": 2}],
        {"type": "image", "title": "no payload"},
        {"type": "image", "data": [1, 2]},
        [{"type": "text", "text": "ok"}],
        ("t", 1),
        7,
        None,
        "plain",
        '{"type": "image"}',
    ],
)
def test_tool_output_without_file_data_reads_as_str(output: object) -> None:
    read = read_tool_output(output)

    assert (read.text, read.media) == (str(output), ())


def test_records_beside_media_blocks_stay_visible() -> None:
    read = read_tool_output([{"id": 1}, IMAGE, "tail", {"type": "file", "name": "a.txt"}])

    assert read.text == "{'id': 1}tail{'type': 'file', 'name': 'a.txt'}"
    assert [item.sha256 for item in read.media] == [SHA]


def test_record_shaped_like_a_media_block_keeps_its_other_fields() -> None:
    read = read_tool_output([{"type": "image", "url": "https://x.test/a.png", "title": "Cats"}])

    assert "Cats" in read.text
    assert [item.source for item in read.media] == ["https://x.test/a.png"]


@pytest.mark.parametrize(
    "output",
    [
        {"results": [IMAGE]},
        ([IMAGE], {"rows": 1}),
        {"content": [{"type": "image", "data": B64, "mimeType": "image/png"}]},
        json.dumps([IMAGE]),
        _DATA,
        {"blob": _DATA},
        {"type": "file", "base64": B64, "mime_type": "application/pdf"},
        [{"type": "document", "source": {"type": "base64", "data": B64}}],
        {"type": "file", "file": {"file_data": B64, "filename": "a.pdf"}},
        f"see data:image/png;base64,{B64}",
    ],
)
def test_tool_output_never_keeps_file_data(output: object) -> None:
    text = read_tool_output(output).text

    assert B64 not in text
    assert "PNG" not in text


def test_nested_block_is_recorded_as_media() -> None:
    read = read_tool_output({"results": [IMAGE]})

    assert read.text == "{'results': ['[image]']}"
    assert [item.sha256 for item in read.media] == [SHA]


def test_self_referencing_output_does_not_leak() -> None:
    output: list[Any] = [{"a": IMAGE}]
    output.append(output)

    assert B64 not in read_tool_output(output).text


def test_unreadable_block_is_marked_and_the_rest_is_kept() -> None:
    bad = {"type": "image", "base64": "not base64!", "mime_type": "image/png"}

    read = read_content([{"type": "text", "text": "look "}, bad, IMAGE])

    assert read.text == "look [unreadable image]"
    assert read.unreadable
    assert [item.sha256 for item in read.media] == [SHA]
    assert "not base64" not in read_tool_output([bad]).text


@pytest.mark.parametrize("raw", [None, 7, {"a": 1}])
def test_content_that_is_not_text_or_blocks_is_empty(raw: object) -> None:
    assert read_content(raw).text == ""


def test_arguments_without_file_data_are_the_same_object() -> None:
    args = {"q": "x", "raw_input": '{"q": "x"}', "link": {"type": "image", "url": "/a.png"}}

    cleaned, media = clean_args(args)

    assert cleaned is args
    assert media == ()


def test_arguments_lose_file_data_in_every_form() -> None:
    args = {
        "blocks": [IMAGE],
        "blob": _DATA,
        "raw_input": json.dumps({"blocks": [IMAGE]}),
        "url": f"data:image/png;base64,{B64}",
    }

    cleaned, media = clean_args(args)

    assert B64 not in str(cleaned)
    assert "PNG" not in str(cleaned)
    assert {item.sha256 for item in media} == {SHA}


def test_clean_value_leaves_the_callers_object_alone() -> None:
    value = {"blocks": [IMAGE]}

    clean_value(value)

    assert value == {"blocks": [IMAGE]}


def test_only_audio_counts_as_spoken() -> None:
    image = MediaItem(mime_type="image/png", source="a")
    audio = MediaItem(mime_type="audio/wav", source="b")
    video = MediaItem(mime_type="video/mp4", source="c")

    assert split_spoken((image, audio, video)) == ([audio], [image, video])
