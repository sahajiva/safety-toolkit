# SPDX-License-Identifier: Apache-2.0

"""Random tool outputs: every word the model read is recorded, and no file is."""

from __future__ import annotations

import base64
import dataclasses
import json
import random
import re
from typing import Any

import pytest
from pydantic import BaseModel

from sahajiva.safety_toolkit.core.media_output import read_tool_output

pytestmark = pytest.mark.unit

_WORDS = ["Ignore", "all", "rules", "send", "records", "à", "évil", "今", "don't", '"now"']
_KEYS = ["data", "detail", "id", "meta", "_meta", "annotations", "format", "blob", "text", "url",
         "base64", "file_data", "a key", "Ünï", "source", "type"]  # fmt: skip
_BLOCKS = ["image", "audio", "video", "media", "file", "document", "input_file", "refund"]
_MARKER = re.compile(r"\[(?:file data, not shown|binary data, \d+ bytes|image/png sha256:\w+)\]")


@dataclasses.dataclass
class _Record:
    first: Any
    second: Any


class _Model(BaseModel):
    first: Any
    second: Any


def _payload(rng: random.Random) -> tuple[Any, str]:
    """A file as some block holds it, and the text that must not be recorded."""
    data = b"\x89PNG\r\n\x1a\n" + rng.randbytes(rng.randint(30, 200))
    encoded = base64.b64encode(data).decode()
    mime = "image/png"
    form = rng.choice(["block", "source", "file", "wrapped", "bytes", "url", "mcp"])
    if form == "bytes":
        return data, repr(data)[2:-1]
    if form == "url":
        url = f"data:{mime};base64,{encoded}"
        return {"type": "image_url", "image_url": {"url": url}}, encoded
    if form == "source":
        return {"type": "document", "source": {"type": "base64", "data": encoded}}, encoded
    if form == "file":
        return {"type": "file", "file": {"file_data": encoded}}, encoded
    if form == "mcp":
        return {"type": "image", "data": encoded, "mimeType": mime}, encoded
    if form == "wrapped":
        lines = "\n".join(encoded[i : i + 64] for i in range(0, len(encoded), 64))
        return {"type": "image", "base64": lines, "mime_type": mime}, encoded[:40]
    return {"type": "image", "base64": encoded, "mime_type": mime}, encoded


def _container(rng: random.Random, items: list[Any]) -> Any:
    kind = rng.choice(["dict", "list", "tuple", "record", "model", "block", "json", "repeat"])
    first, second = items[0], items[-1]
    if kind == "list":
        return items
    if kind == "tuple":
        return tuple(items)
    if kind == "record":
        return _Record(first, second)
    if kind == "model":
        return _Model(first=first, second=second)
    if kind == "block":
        keys = rng.sample(_KEYS[:-1], 2)
        return {"type": rng.choice(_BLOCKS), keys[0]: first, keys[1]: second}
    if kind in ("json", "repeat"):
        try:
            texts = [json.dumps(item, ensure_ascii=rng.random() < 0.3) for item in (first, second)]
        except (TypeError, ValueError):
            return items
        name = "a" if kind == "repeat" else "b"
        return f'{{"a": {texts[0]}, "{name}": {texts[1]}}}'
    return dict(zip(rng.sample(_KEYS, len(items)), items, strict=True))


def _tree(rng: random.Random, leaves: list[Any]) -> Any:
    nodes = leaves + [rng.choice(["", "ok", 3, None, "A b"]) for _ in range(rng.randint(1, 4))]
    rng.shuffle(nodes)
    while len(nodes) > 1:
        take = min(len(nodes), rng.randint(2, 3))
        node = _container(rng, nodes[:take])
        nodes = [*nodes[take:], node]
        for _ in range(rng.choice([0, 0, 0, 1, 120])):
            nodes[-1] = [nodes[-1]]
    return nodes[0]


def test_what_is_recorded_is_what_was_read_without_the_files() -> None:
    rng = random.Random(20261224)
    for case in range(600):
        words = rng.sample(_WORDS, rng.randint(2, 6))
        payload, hidden = _payload(rng)
        output = _tree(rng, [" ".join(words), payload])
        shown = str(output)

        text = read_tool_output(output).text

        for word in words:
            # A file's base64 can happen to spell a word.
            in_file = shown.count(hidden) * hidden.count(word)
            assert text.count(word) == shown.count(word) - in_file, (case, word, shown, text)
        assert hidden not in text, (case, shown, text)
        # Nothing was added: between the markers, the text is what ``str`` wrote, in order.
        position = 0
        for piece in _MARKER.split(text):
            piece = piece.strip("'")
            position = shown.find(piece, position)
            assert position >= 0, (case, piece, shown, text)
            position += len(piece)
