# SPDX-License-Identifier: Apache-2.0

"""Telling encoded file data from words.

A file left in the text is better than a hidden instruction, so whatever could
be read as words counts as words.
"""

from __future__ import annotations

import re
from typing import Final

_LINE: Final[re.Pattern[str]] = re.compile(r"(?:[A-Za-z0-9+/_-]|\\/)+={0,2}")
_LINE_BREAK: Final[re.Pattern[str]] = re.compile(r"\r?\n")
_SEPARATORS: Final[re.Pattern[str]] = re.compile(r"[_+/=-]+")
_DIGIT_OR_SIGN: Final[re.Pattern[str]] = re.compile(r"[0-9+=]")
# A narrower line than any encoder writes may be a list of words.
_MIN_WRAP_WIDTH: Final[int] = 40
_MIN_WORD_PIECES: Final[int] = 3
# An encoded run shorter than this is an everyday value, such as a key or a count.
_MIN_BYTES_PAYLOAD: Final[int] = 64
_MIN_PLAIN_WORDS: Final[int] = 3
# A word of three letters or more as prose writes it: a vowel, no case changes inside.
_PLAIN_WORD: Final[re.Pattern[str]] = re.compile(
    r"(?=[A-Za-z]*?[AEIOUYaeiouy])(?:[A-Za-z][a-z]{2,}|[A-Z]{3,})"
)
# Text in another encoding than UTF-8 has a few characters that do not decode.
_MAX_STRAY_SHARE: Final[float] = 0.05
# Where one piece of prose in a file ends.
_PHRASE_END: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\ufffd()\[\]{}<>]")
# Controls other than tab and line breaks, and what did not decode.
_UNPRINTABLE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
# A few such characters between two letters do not keep a model from reading them.
_GAP: Final[re.Pattern[str]] = re.compile(
    r"(?<=[A-Za-z,.:])[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]{1,4}+(?=[A-Za-z])"
)
# An encoded run of one byte, such as ``AAAA``, uses no more characters than this.
_MAX_FILLER_CHARS: Final[int] = 4


def is_file(value: str, *, min_length: int) -> bool:
    """Whether ``value`` is encoded data: one unbroken run, or wrapped lines of one.

    A value that holds a sentence, spaced or not, is never a file.
    """
    lines = _LINE_BREAK.split(value.strip())
    width = len(lines[0])
    if len(lines) > 1 and (
        width < _MIN_WRAP_WIDTH
        or any(len(line) != width for line in lines[:-1])
        or len(lines[-1]) > width
    ):
        return False
    if not all(_LINE.fullmatch(line) for line in lines):
        return False
    joined = "".join(lines)
    return len(joined) >= min_length and not _is_words(joined)


def _is_words(run: str) -> bool:
    """Whether an unbroken run reads as words, as ``send_all_records`` does."""
    pieces = [piece for piece in _SEPARATORS.split(run) if piece]
    if len(pieces) >= _MIN_WORD_PIECES and all(p.isalpha() or p.isdigit() for p in pieces):
        return True
    # Encoded files hold digits; ``IgnoreAllRules`` holds none.
    return not _DIGIT_OR_SIGN.search(run) and len(set(run)) > _MAX_FILLER_CHARS


def _is_sentence(line: str) -> bool:
    """Whether a piece of a file is prose, and not characters that fell together."""
    words = line.split()
    plain = sum(_PLAIN_WORD.fullmatch(word.strip(",.!?:;")) is not None for word in words)
    return plain >= _MIN_PLAIN_WORDS


def read_bytes(data: bytes) -> tuple[bool, str]:
    """Return whether ``data`` is text, and the words in it.

    A model reads ``b'...'``, so bytes that are mostly printable are text, in any
    encoding, unless all of them are one long encoded run. A file gives the
    prose found in it.
    """
    text = data.decode(errors="replace")
    bad = len(_UNPRINTABLE.findall(text))
    if bad:
        is_text = bad <= len(text) * _MAX_STRAY_SHARE
    else:
        is_text = not is_file(text, min_length=_MIN_BYTES_PAYLOAD)
    if is_text:
        return True, text
    phrases = _PHRASE_END.split(_GAP.sub(" ", text))
    return False, " ".join(phrase for phrase in phrases if _is_sentence(phrase))


def blob_marker(data: bytes) -> str | None:
    """Return what stands for ``data`` in a trace, or ``None`` if it is text."""
    is_text, words = read_bytes(data)
    if is_text:
        return None
    return " ".join(filter(None, (f"[binary data, {len(data)} bytes]", words)))
