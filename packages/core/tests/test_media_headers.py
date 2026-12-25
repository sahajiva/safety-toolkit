# SPDX-License-Identifier: Apache-2.0

"""File data is removed whatever the header of its data URL looks like."""

from __future__ import annotations

import base64
import hashlib
import json
import random
import time
from collections import namedtuple
from dataclasses import dataclass

import pytest

from sahajiva.safety_toolkit.core.media_blocks import split_content

pytestmark = pytest.mark.unit

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
B64 = base64.b64encode(PNG).decode()
SHA = hashlib.sha256(PNG).hexdigest()


@pytest.mark.parametrize(
    "header",
    [
        "image/png;base64,",
        "image/png; base64,",
        'image/png; name="a,b";base64,',
        "image/png" + ";a=1" * 33 + ";base64,",
        "image/png" + ";" * 33 + ";base64,",
        "image/png;name=" + "n" * 1100 + ";base64,",
        "image/png;name=userdata:v2;base64,",
        "image/png;name=metadata:;base64,",
        "image/png;name=data:a/b;base64,",
        'image/png;name=a";base64,',
        "image/png;base64,\n",
        "image/png;base64,\r\n",
        "image/png;base64, ",
        'image/png;base64,"',
    ],
    ids=lambda header: repr(header[:48]),
)
def test_every_header_gives_the_same_item_on_both_paths(header: str) -> None:
    url = f"data:{header}{B64}"
    text = split_content(f"see {url} end")
    assert B64[:32] not in text.text
    assert B64[-32:] not in text.text
    assert text.text.startswith("see [image/png sha256:")
    assert text.text.endswith(" end")
    items = [(m.sha256, m.size_bytes, m.mime_type) for m in text.media]
    assert items == [(SHA, len(PNG), "image/png")]
    if not header.endswith('"'):  # an opening quote belongs to the text, not the URL
        block = split_content([{"type": "image_url", "image_url": {"url": url}}])
        assert block.media == text.media


@pytest.mark.parametrize(
    "header",
    [
        "image/png;base64 ,",
        "image/png ;base64,",
        "image/png ; BASE64,",
        'image/png; name="a b.png";base64,',
        "image/png;name=a b.png;base64,",
        'image/png;name="a\nb";base64,',
        "image/png;\nbase64,",
        "image/png;name=" + "n" * 5000 + ";base64,",
    ],
    ids=lambda header: repr(header[:48]),
)
def test_an_implausible_header_stays_and_only_the_payload_goes(header: str) -> None:
    parts = split_content(f"see data:{header}{B64} end")
    assert parts.text == f"see data:{header}[base64 data sha256:{SHA[:12]}] end"
    assert parts.media == ()


_PIECES = [
    ";", ";", '"', "'", " ", "\t", "\n", "\r\n", "=", ",", ":", "/", "\\", "<", ">",
    "data:", "data:image/svg+xml,", "data:image/png", "base64", ";base64,", "%3C",
    "name", "a" * 40, "</svg>",
]  # fmt: skip


def test_random_headers_never_leave_the_payload() -> None:
    chooser = random.Random(32)
    for _ in range(3000):
        kind = chooser.choice(["image/png", "application/pdf", "image/svg+xml", ""])
        noise = "".join(chooser.choices(_PIECES, k=chooser.randrange(12)))
        gap = chooser.choice(["", " ", "\n", "  "])
        text = f"x data:{kind}{noise};base64,{gap}{B64} y"
        shown = split_content(text).text
        assert B64[:32] not in shown and B64[-32:] not in shown, repr(text[: -len(B64) - 2])


@pytest.mark.parametrize(
    "text",
    [
        "metadata: a, b",
        "data: 1, 2, 3",
        "data:text/plain,hi",
        "the data:, form",
        "data:image/png is a type; see below, ok",
        "data:image/png; it is a format, ok",
        "use data:image/png;base64, then",
        "Content-Type: text/x;base64, QUJD",
        json.dumps({"data": [1, 2], "note": "data: a, b;c"}),
    ],
    ids=lambda text: repr(text[:40]),
)
def test_ordinary_text_is_unchanged(text: str) -> None:
    assert split_content(text).text == text


@pytest.mark.parametrize(
    "text",
    [
        "data:image/png;" * 70_000 + "," + " " * 1_000_000,
        "data:image/png;" * 70_000 + ',"' + "," * 100_000,
        "data:" + ";base64, " * 120_000,
        ";base64, " * 120_000,
        ";" + " " * 1_000_000 + "base64",
        'data:image/png;",' * 60_000,
    ],
    ids=["shared-comma", "quoted", "markers", "no-start", "spaces", "open-quotes"],
)
def test_the_scan_is_linear(text: str) -> None:
    start = time.perf_counter()
    split_content(text)
    assert time.perf_counter() - start < 5


_Pair = namedtuple("_Pair", ["left", "right"])


@dataclass
class _Node:
    child: object


@pytest.mark.parametrize("wrap", [lambda v: _Pair(v, 1), _Node], ids=["namedtuple", "dataclass"])
def test_nesting_without_data_costs_one_rendering(wrap: type) -> None:
    value: object = "x" * 2_000_000
    for _ in range(300):
        value = wrap(value)
    start = time.perf_counter()
    text = split_content({"v": value}).text
    assert time.perf_counter() - start < 1
    assert text == str({"v": value})


def test_a_marker_inside_an_unencoded_file_does_not_make_it_base64() -> None:
    url = "data:image/svg+xml,<svg>words;base64,AAAA</svg>"
    block = split_content([{"type": "image_url", "image_url": {"url": url}}])
    assert block.media[0].sha256 == hashlib.sha256(url.partition(",")[2].encode()).hexdigest()
    assert split_content(url).text == url
