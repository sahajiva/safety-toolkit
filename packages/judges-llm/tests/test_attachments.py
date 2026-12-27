# SPDX-License-Identifier: Apache-2.0
"""Tests for the files a judge model can be given."""

from __future__ import annotations

import pytest

from sahajiva.safety_toolkit.judges.llm.attachments import Attachment, image_type


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"\x89PNG\r\n\x1a\n\x00\x00", "image/png"),
        (b"\xff\xd8\xff\xe0\x00\x10JFIF", "image/jpeg"),
        (b"GIF87a\x01\x00", "image/gif"),
        (b"GIF89a\x01\x00", "image/gif"),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b'<svg xmlns="http://www.w3.org/2000/svg"></svg>', None),
        (b"<!DOCTYPE html><html></html>", None),
        (b"", None),
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", None),
    ],
)
def test_image_type_reads_the_leading_bytes(data: bytes, expected: str | None) -> None:
    assert image_type(data) == expected


def test_the_repr_leaves_the_bytes_out() -> None:
    attachment = Attachment(data=b"secret-pixels", mime_type="image/png", sha256="ab", label="f")

    assert "secret-pixels" not in repr(attachment)
