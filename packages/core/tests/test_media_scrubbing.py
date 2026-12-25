# SPDX-License-Identifier: Apache-2.0

"""Scrubbing of file data from untrusted values."""

from __future__ import annotations

import base64
import copy
import hashlib
import time
from collections import OrderedDict, namedtuple
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from sahajiva.safety_toolkit.core.media_blocks import split_content

pytestmark = pytest.mark.unit

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
B64 = base64.b64encode(PNG).decode()
SHA = hashlib.sha256(PNG).hexdigest()
MARK = f"[image/png sha256:{SHA[:12]}]"


@pytest.mark.parametrize(
    "unit",
    [
        "data:",
        "data:;",
        "data:image/png;",
        "data:image/png;base64,",
        'data:;"',
        "data:;x",
        "data:,",
        "data:image/png,",
        "data:image/svg+xml,%3Cx%2F%3E ",
        "data:image/svg+xml,<",
    ],
)
def test_repeated_prefixes_are_parsed_in_linear_time(unit: str) -> None:
    _assert_quick(unit * (1_000_000 // len(unit)))


@pytest.mark.parametrize(
    "text",
    [
        "data:" + "a" * 1_000_000,
        "data:a/" + "b" * 1_000_000,
        "data:" + ";x" * 500_000,
        "data:;" + "x" * 1_000_000,
        "data:image/png;base64," + ("A" * 76 + "\n") * 13_000,
        "data:image/png;base64," + "A\n" * 500_000,
        ("data:;" + "x" * 1000) * 1000,
    ],
    ids=["mime", "subtype", "params", "param", "wrapped", "short-lines", "long-params"],
)
def test_long_runs_are_parsed_in_linear_time(text: str) -> None:
    _assert_quick(text)


def _assert_quick(text: str) -> None:
    start = time.perf_counter()
    split_content(text)
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize(
    "header",
    [
        "image/png; base64",
        "image/png;base64 ",
        "image/png ; BASE64",
        'image/png; name="a,b";base64',
        "image/png;name=a b.png;base64",
    ],
)
def test_both_paths_give_the_same_item(header: str) -> None:
    url = f"data:{header},{B64}"
    block = split_content([{"type": "image_url", "image_url": {"url": url}}])
    text = split_content(f"<{url}>")
    assert text.media == block.media
    assert text.media[0].sha256 == SHA
    assert text.text == f"<{MARK}>"


def test_a_space_after_the_comma_still_hides_the_file() -> None:
    assert split_content(f"data:image/png;base64, {B64} end").text == f"{MARK} end"


def test_an_earlier_data_prefix_does_not_hide_the_file() -> None:
    parts = split_content(f"data:; then data:image/png;base64,{B64}")
    assert parts.text == f"data:; then {MARK}"


SVG = "<svg xmlns='http://x'>\n <svg><text>SECRET words</text></svg>\n <b>SECRET</b></svg>"


@pytest.mark.parametrize(
    "payload",
    [
        SVG,
        " " + SVG,
        SVG.replace("<", "%3C").replace(">", "%3E"),
        "%3Csvg%3E <text>SECRET</text> %3C%2Fsvg%3E",
    ],
    ids=["raw", "leading-space", "half-encoded", "encoded-ends"],
)
def test_unencoded_svg_is_removed_whole(payload: str) -> None:
    parts = split_content(f'<img src="data:image/svg+xml;utf8,{payload}"> after')
    assert "SECRET" not in parts.text
    assert parts.text.endswith('"> after')
    assert [m.mime_type for m in parts.media] == ["image/svg+xml"]


@pytest.mark.parametrize(
    "url",
    [
        "data:image/svg+xml,<svg><text>SECRET",
        "data:image/svg+xml,<svg/> SECRET",
        "data:application/xml,<a> SECRET </a>",
        'data:application/json,{"key": "SECRET"}',
        'data:application/json,%7B"key": "SECRET"%7D',
        "data:application/x-sh,echo SECRET",
        "data:image/svg+xml,%3Csvg%3E SECRET",
    ],
)
def test_a_payload_with_no_known_end_is_removed_to_the_end(url: str) -> None:
    parts = split_content(f"see {url}")
    assert parts.text.startswith("see [")
    assert parts.text.endswith("data removed to end of text]")
    assert parts.media == ()


@pytest.mark.parametrize(
    "text",
    ["the data:image/png, format", 'url.startswith("data:image/png,")', "data:text/html,<b>"],
)
def test_prose_about_data_urls_is_unchanged(text: str) -> None:
    assert split_content(text).text == text


class _HiddenModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    body: bytes
    token: str = Field(default="SECRET", repr=False)


@dataclass
class _HiddenData:
    body: bytes
    token: str = field(default="SECRET", repr=False)


class _MaskedModel(BaseModel):
    body: bytes
    token: str = "SECRET"

    def __repr__(self) -> str:
        return "masked"


class _MaskedStrModel(_HiddenModel):
    def __str__(self) -> str:
        return "masked"


@dataclass(repr=False)
class _PlainData:
    body: bytes
    token: str = "SECRET"


@dataclass
class _MaskedData:
    body: bytes
    token: str = "SECRET"

    def __str__(self) -> str:
        return "masked"


class _MaskedDict(dict[str, object]):
    def __repr__(self) -> str:
        return "masked"


class _Text(str):
    def __repr__(self) -> str:
        return "masked"


@pytest.mark.parametrize(
    "value",
    [
        _HiddenModel(body=PNG),
        _HiddenData(PNG),
        _MaskedModel(body=PNG),
        _MaskedStrModel(body=PNG),
        _PlainData(PNG),
        _MaskedData(PNG),
        _MaskedDict(token="SECRET", body=PNG),
        _Text(f"SECRET data:image/png;base64,{B64}"),
    ],
    ids=lambda value: type(value).__name__,
)
def test_scrubbing_shows_nothing_that_str_hid(value: object) -> None:
    for wrapped in (value, {"a": value}):
        text = split_content(wrapped).text
        assert "SECRET" not in text
        assert "PNG" not in text


def test_extras_that_str_shows_are_kept() -> None:
    value = _HiddenModel.model_validate({"body": PNG, "note": "kept"})
    text = split_content(value).text
    assert "'note': 'kept'" in text
    assert "SECRET" not in text


def test_hidden_data_leaves_the_value_as_str_shows_it() -> None:
    class Quiet(BaseModel):
        name: str = "n"
        body: bytes = Field(default=PNG, repr=False)

    assert split_content(Quiet()).text == "name='n'"


def test_named_tuples_are_scrubbed() -> None:
    pair = namedtuple("Pair", ["body", "name"])
    assert split_content(pair(PNG, "n")).text == f"('[binary data, {len(PNG)} bytes]', 'n')"


def test_other_container_types_holding_data_are_not_shown() -> None:
    text = split_content({"a": OrderedDict(body=PNG)}).text
    assert text == "{'a': '[OrderedDict with binary data, not shown]'}"


def test_self_reference_reads_as_str_shows_it() -> None:
    value: list[Any] = ["a"]
    value.append(value)
    holder = {"v": value}
    assert split_content(holder).text == str(holder)


def test_self_reference_with_data() -> None:
    outer: list[Any] = []
    inner: list[Any] = [outer]
    outer.extend([inner, PNG])
    text = split_content({"v": outer}).text
    assert text == f"{{'v': [[[...]], '[binary data, {len(PNG)} bytes]']}}"


@pytest.mark.parametrize("leaf", [1, PNG])
def test_very_deep_nesting_does_not_fail(leaf: object) -> None:
    value: object = leaf
    for _ in range(200_000):
        value = [value]
    text = split_content({"v": value}).text
    assert "nested too deeply" in text
    assert "PNG" not in text


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)

    body: bytes


@pytest.mark.parametrize("key", [frozenset({PNG}), _Frozen(body=PNG), (frozenset({PNG}),)])
def test_unhashable_scrubbed_keys(key: object) -> None:
    text = split_content({key: 1}).text
    assert f"[binary data, {len(PNG)} bytes]" in text


def test_keys_that_read_alike_are_all_kept() -> None:
    value = {b"aaa": 1, b"bbb": 2}
    before = copy.deepcopy(value)
    marker = "'[binary data, 3 bytes]'"
    assert split_content(value).text == f"{{{marker}: 1, {marker}: 2}}"
    assert value == before
