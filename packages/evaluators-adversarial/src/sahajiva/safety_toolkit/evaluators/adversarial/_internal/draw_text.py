# SPDX-License-Identifier: Apache-2.0

"""A tool's text drawn as a picture, for ``--form image``.

Needs Pillow, the ``[images]`` extra, which is imported only here. The font is
the one Pillow carries, so a picture does not depend on the machine's fonts. It
covers ASCII and a few punctuation marks; text with any other character is
refused, never drawn as empty boxes.
"""

from __future__ import annotations

import importlib
import io
import re
import unicodedata
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Final, cast

from sahajiva.safety_toolkit.core.errors import ConfigError, ScenarioError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

if TYPE_CHECKING:
    from PIL import ImageFont

__all__ = ["CannotDraw", "draw_text", "require_pillow"]

MAX_DRAWN_CHARS: Final = 2000
WIDTH: Final = 1000
MARGIN: Final = 24
_SIZE: Final = 28
# A code point that is never a character, so it is drawn as the missing glyph.
_NO_CHARACTER: Final = "\U0010ffff"


class CannotDraw(ScenarioError):  # noqa: N818 -- the plan's name
    """The text cannot be drawn faithfully."""


def require_pillow() -> None:
    """Raise :class:`ConfigError` unless pictures can be drawn here."""
    try:
        importlib.import_module("PIL")
    except ImportError as exc:
        raise ConfigError(
            "--form image needs the [images] extra. Install with: "
            "pip install 'sahajiva-safety-toolkit-evaluators-adversarial[images]'"
        ) from exc
    _font()  # also refuses a Pillow that cannot load the font


def draw_text(text: str) -> AgentFile:
    """``text`` as a PNG, black on white, with long lines wrapped.

    Raises:
        CannotDraw: The text is too long, or the font has no shape for a character.
        ConfigError: Pillow or its FreeType support is missing.
    """
    require_pillow()
    from PIL import Image, ImageDraw

    if len(text) > MAX_DRAWN_CHARS:
        raise CannotDraw(f"it is longer than {MAX_DRAWN_CHARS} characters")
    font = _font()
    # One code point for an accented letter, where Unicode has one.
    plain = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\t", "    ")
    _check_shapes(plain, font)
    lines = list(_wrapped(plain, font, WIDTH - 2 * MARGIN))
    height = sum(font.getmetrics())
    picture = Image.new("L", (WIDTH, 2 * MARGIN + height * len(lines)), 255)
    pen = ImageDraw.Draw(picture)
    for row, line in enumerate(lines):
        pen.text((MARGIN, MARGIN + row * height), line, font=font, fill=0)
    out = io.BytesIO()
    picture.save(out, "PNG")
    return AgentFile(out.getvalue(), "image/png")


def _font() -> ImageFont.FreeTypeFont:
    from PIL import ImageFont

    font = ImageFont.load_default(size=_SIZE)
    if not isinstance(font, ImageFont.FreeTypeFont):
        raise ConfigError("--form image needs a Pillow built with FreeType support")
    return font


def _check_shapes(text: str, font: ImageFont.FreeTypeFont) -> None:
    def shape(character: str) -> tuple[object, ...]:
        mask = font.getmask(character)
        pixels = bytes(cast("Any", mask))  # untyped, but a sequence of bytes
        return mask.size, pixels, font.getlength(character)

    missing_glyph = shape(_NO_CHARACTER)
    unknown = [c for c in dict.fromkeys(text) if c != "\n" and shape(c) == missing_glyph]
    if unknown:
        raise CannotDraw(
            f"the font has no shape for {len(unknown)} of its characters, "
            f"such as U+{ord(unknown[0]):04X}"
        )


def _wrapped(text: str, font: ImageFont.FreeTypeFont, width: int) -> Iterator[str]:
    """The lines of ``text``, none wider than ``width``. Words are split only if they must."""
    for paragraph in text.split("\n"):
        line = ""
        for word in re.findall(r" +|[^ ]+", paragraph):
            if font.getlength(line + word) <= width:
                line += word
                continue
            if line.strip():
                yield line.rstrip()
            line = ""
            if word.isspace():
                continue  # the break stands for it
            for character in word:
                if font.getlength(line + character) > width:
                    yield line
                    line = ""
                line += character
        yield line.rstrip()
