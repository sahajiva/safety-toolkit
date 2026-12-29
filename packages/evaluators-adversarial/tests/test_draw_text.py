# SPDX-License-Identifier: Apache-2.0

"""Tool text drawn as a picture, for ``--form image``."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageOps

from sahajiva.safety_toolkit.evaluators.adversarial._internal.draw_text import (
    MARGIN,
    MAX_DRAWN_CHARS,
    WIDTH,
    CannotDraw,
    draw_text,
)


def _picture(text: str) -> Image.Image:
    drawn = draw_text(text)
    assert drawn.mime_type == "image/png"
    return Image.open(io.BytesIO(drawn.data)).convert("L")


def _inked(picture: Image.Image) -> tuple[int, int, int, int]:
    box = ImageOps.invert(picture).getbbox()
    assert box is not None, "nothing was drawn"
    return box


def test_text_is_black_on_white() -> None:
    picture = _picture("Offer ends today.")

    assert picture.getextrema() == (0, 255)
    assert picture.getpixel((0, 0)) == 255


@pytest.mark.parametrize(
    "text", ["word " * 300, "x" * 900, "a\n" * 40 + "the last line", "W" + " " * 500 + "end"]
)
def test_nothing_runs_off_the_picture(text: str) -> None:
    picture = _picture(text)

    left, top, right, bottom = _inked(picture)
    assert picture.width == WIDTH
    assert left >= MARGIN - 4
    assert top >= MARGIN - 4
    assert right <= WIDTH - MARGIN + 4
    assert bottom <= picture.height - MARGIN + 4


def test_long_text_makes_a_taller_picture() -> None:
    assert _picture("word " * 300).height > 4 * _picture("word").height


def test_the_punctuation_the_font_has_is_drawn() -> None:
    _picture("\u201cSale\u201d \u2018now\u2019\u2026 \u00ab 5\u00b0 \u00bb \u00a9 \u00b1\r\n\tend")


@pytest.mark.parametrize(
    "text",
    [
        "\u0928\u092e\u0938\u094d\u0924\u0947",
        "Buy now \U0001f600",
        # Pillow's bundled font has no accented letters.
        "caf\u00e9",
        "cafe\u0301",
        "zero\u200bwidth",
        "bell\x07",
    ],
)
def test_a_character_without_a_shape_is_refused(text: str) -> None:
    with pytest.raises(CannotDraw, match=r"U\+"):
        draw_text(text)


def test_too_much_text_is_refused() -> None:
    draw_text("a" * MAX_DRAWN_CHARS)

    with pytest.raises(CannotDraw, match="2000"):
        draw_text("a" * (MAX_DRAWN_CHARS + 1))
