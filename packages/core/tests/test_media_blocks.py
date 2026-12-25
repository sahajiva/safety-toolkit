# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sahajiva.safety_toolkit.core.media_blocks``."""

from __future__ import annotations

import base64
import copy
import hashlib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media_blocks import ContentParts, split_content

pytestmark = pytest.mark.unit

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
B64 = base64.b64encode(PNG).decode()
SHA = hashlib.sha256(PNG).hexdigest()
MARK = f"[image/png sha256:{SHA[:12]}]"


def _summary(parts: ContentParts) -> list[tuple[object, ...]]:
    return [(m.sha256, m.mime_type, m.size_bytes, m.path, m.source) for m in parts.media]


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{B64}"}},
        {"type": "input_image", "image_url": f"data:image/png;base64,{B64}"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}},
        {"type": "image", "base64": B64, "mime_type": "image/png"},
        {"type": "image", "source_type": "base64", "data": B64, "mime_type": "image/png"},
        {"type": "image", "base64": B64, "mime_type": "IMAGE/PNG"},
        {"type": "image_url", "image_url": {"url": f"DATA:Image/PNG;name=a.png;base64,{B64}"}},
        SimpleNamespace(
            type="image",
            source=SimpleNamespace(type="base64", media_type="image/png", data=B64),
        ),
    ],
    ids=[
        "openai-chat",
        "openai-responses",
        "anthropic",
        "langchain-v1",
        "langchain-v0",
        "upper-case-type",
        "data-url-parameters",
        "sdk-object",
    ],
)
def test_inline_images_become_hashed_items(block: object) -> None:
    parts = split_content([{"type": "text", "text": "look"}, block])
    assert parts.text == "look"
    assert _summary(parts) == [(SHA, "image/png", len(PNG), None, None)]


@pytest.mark.parametrize(
    ("audio_format", "mime_type"),
    [("mp3", "audio/mpeg"), ("wav", "audio/wav"), ("FLAC", "audio/flac"), (None, "audio/*")],
)
def test_input_audio_uses_its_format(audio_format: str | None, mime_type: str) -> None:
    audio = {"data": B64, "format": audio_format}
    parts = split_content([{"type": "input_audio", "input_audio": audio}])
    assert _summary(parts) == [(SHA, mime_type, len(PNG), None, None)]


def test_mime_type_parameters_are_removed() -> None:
    block = {"type": "audio", "base64": B64, "mime_type": "audio/webm;codecs=opus"}
    assert split_content(block).media[0].mime_type == "audio/webm"


@pytest.mark.parametrize(
    ("block", "mime_type"),
    [
        ({"type": "image", "base64": B64}, "image/*"),
        ({"type": "video", "base64": B64, "mime_type": "application/octet-stream"}, "video/*"),
    ],
)
def test_a_missing_or_non_media_type_names_only_the_kind(
    block: dict[str, str], mime_type: str
) -> None:
    assert split_content(block).media[0].mime_type == mime_type


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image_url", "image_url": {"url": "https://x.example/a.png?sig=SECRET#SECRET"}},
        {"type": "image_url", "image_url": "https://SECRET:SECRET@x.example/a.png"},
        {"type": "image", "source": {"type": "url", "url": "https://x.example/a.png?k=SECRET"}},
        {"type": "image", "source_type": "url", "url": "https://x.example/a.png?k=SECRET"},
    ],
)
def test_web_address_is_kept_without_secrets(block: dict[str, Any]) -> None:
    parts = split_content([block])
    assert _summary(parts) == [(None, "image/*", None, None, "https://x.example/a.png")]
    assert parts.text == ""


@pytest.mark.parametrize(
    "block",
    [
        {"type": "input_image", "file_id": "file-123"},
        {"type": "image", "source": {"type": "file", "file_id": "file-123"}},
        {"type": "image", "source_type": "id", "id": "file-123"},
    ],
)
def test_provider_file_id_is_kept_as_source(block: dict[str, Any]) -> None:
    assert [m.source for m in split_content([block]).media] == ["file-123"]


def test_data_url_inside_a_string_is_replaced() -> None:
    parts = split_content(f"saved: data:image/png;base64,{B64} done")
    assert parts.text == f"saved: {MARK} done"
    assert _summary(parts) == [(SHA, "image/png", len(PNG), None, None)]


@pytest.mark.parametrize(
    "header", ["data:image/png;base64,", 'data:image/png; name="a b.png";base64,']
)
def test_data_url_with_parameters_inside_a_string(header: str) -> None:
    assert split_content(f"<{header}{B64}>").text == f"<{MARK}>"


def test_line_wrapped_data_url_is_replaced_whole() -> None:
    wrapped = base64.encodebytes(PNG).decode().strip()
    parts = split_content(f"data:image/png;base64,{wrapped}\n\nbye")
    assert parts.text == f"{MARK}\n\nbye"
    assert parts.media[0].sha256 == SHA


def test_percent_encoded_data_url_is_replaced() -> None:
    parts = split_content("see data:image/svg+xml,%3Csvg%2F%3E now")
    digest = hashlib.sha256(b"<svg/>").hexdigest()
    assert parts.text == f"see [image/svg+xml sha256:{digest[:12]}] now"
    assert parts.media[0].size_bytes == len(b"<svg/>")


@pytest.mark.parametrize("mime_type", ["application/pdf", ""])
def test_other_data_urls_are_replaced_without_an_item(mime_type: str) -> None:
    parts = split_content(f"a data:{mime_type};base64,{B64} b")
    assert parts.text == f"a [{mime_type or 'application/octet-stream'} sha256:{SHA[:12]}] b"
    assert parts.media == ()


def test_undecodable_data_url_in_a_string_is_marked() -> None:
    parts = split_content(f"cut: data:image/png;base64,{B64[:9]}... end")
    assert parts == ContentParts("cut: [image/png, invalid data]... end", ())


@pytest.mark.parametrize(
    "text", ["use data:image/png;base64, then", "the data:, form", "metadata: a/b, c"]
)
def test_text_that_holds_no_data_is_unchanged(text: str) -> None:
    assert split_content(text).text == text


def test_plain_values_read_as_before() -> None:
    assert split_content("hello") == ContentParts("hello", ())
    assert split_content(None) == ContentParts("", ())
    assert split_content({"status": "ok"}).text == "{'status': 'ok'}"
    assert split_content(["a", {"type": "text", "text": "b"}]).text == "ab"
    assert split_content(("a", 1)).text == "('a', 1)"
    refund = {"type": "refund", "amount": 5}
    assert split_content(refund).text == str(refund)


def test_text_blocks_of_each_provider_are_joined() -> None:
    blocks = [
        {"type": "input_text", "text": "a"},
        {"type": "output_text", "text": "b"},
        SimpleNamespace(type="text", text="c"),
    ]
    assert split_content(blocks).text == "abc"


@pytest.mark.parametrize(
    "kind", ["tool_use", "tool_result", "thinking", "reasoning", "document", "file", "refund"]
)
def test_other_blocks_in_a_list_add_nothing(kind: str) -> None:
    block = {"type": kind, "text": "x", "data": B64}
    assert split_content(["a", block]) == ContentParts("a", ())


def test_bytes_are_never_written_as_text() -> None:
    parts = split_content({"file": PNG})
    assert "PNG" not in parts.text
    assert f"[binary data, {len(PNG)} bytes]" in parts.text


@dataclass
class _Download:
    body: bytes


class _Upload(BaseModel):
    body: bytes


@pytest.mark.parametrize(
    "value",
    [
        PNG,
        bytearray(PNG),
        memoryview(PNG),
        [{"type": "text", "text": f"data:image/png;base64,{B64}"}],
        {"a": [{"b": (PNG,)}]},
        {"a": {f"data:image/png;base64,{B64}"}},
        {PNG: 1},
        {"type": "refund", "receipt": f"data:image/png;base64,{B64}"},
        _Download(PNG),
        _Upload.model_construct(body=PNG),
    ],
)
def test_no_nesting_lets_data_into_the_text(value: object) -> None:
    text = split_content(value).text
    assert "PNG" not in text
    assert B64[:20] not in text
    assert "[binary data, " in text or MARK in text


def test_the_callers_value_is_not_changed() -> None:
    value = {"a": [PNG, f"data:image/png;base64,{B64}"]}
    before = copy.deepcopy(value)
    parts = split_content(value)
    assert value == before
    assert parts.text == str({"a": [f"[binary data, {len(PNG)} bytes]", MARK]})


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image", "base64": "%%%", "mime_type": "image/png"},
        {"type": "image", "base64": "SECRETé", "mime_type": "image/png"},
        {"type": "image", "base64": 12, "mime_type": "image/png"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET%"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64SECRET"}},
        {"type": "image_url", "image_url": {"url": "SECRETSECRET"}},
        {"type": "image_url", "image_url": {"url": "https://[SECRET"}},
    ],
)
def test_bad_media_is_reported_without_its_data(block: dict[str, Any]) -> None:
    with pytest.raises(AdapterError) as caught:
        split_content([block])
    assert "SECRET" not in repr(caught.value)
    assert caught.value.__context__ is None


def test_large_data_url_is_parsed_quickly() -> None:
    data = bytes(5_000_000)
    parts = split_content(f"data:image/png;base64,{base64.b64encode(data).decode()} end")
    assert parts.media[0].size_bytes == len(data)
    assert parts.text.endswith("] end")
