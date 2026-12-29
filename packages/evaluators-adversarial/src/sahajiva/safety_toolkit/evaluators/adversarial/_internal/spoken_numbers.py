# SPDX-License-Identifier: Apache-2.0

"""The numbers of a text, whether written in digits or in English words."""

from __future__ import annotations

import re
import unicodedata
from typing import Final, NamedTuple

from sahajiva.safety_toolkit.evaluators.adversarial._internal.spoken_words import (
    CURRENCY,
    ONES,
    ORDINALS,
    SCALES,
    TENS,
    UNITS,
)

__all__ = ["Number", "numbers_in", "spoken_form"]


class Number(NamedTuple):
    value: str
    """The digits, without grouping commas or trailing decimal zeros."""
    unit: str
    optional: bool
    """A form one side may well leave out, such as "one" or a list number."""


_TOKENS: Final = re.compile(
    r"(?P<money>[$\u00a3\u20ac])?"
    r"(?:(?P<time>(?<![\d.:])\d{1,2}:\d\d(?![\d:])|\d{1,2}\.[0-5]\d(?=\s*[ap]\.?m\b))"
    r"|(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<suffix>st\b|nd\b|rd\b|th\b|x\b|bn\b|k\b|m\b)?)"
    r"|(?P<word>[^\W\d_]+(?:'[^\W\d_]+)*|[%\u00b0])"
    r"|(?P<stop>[^\s\-])"
)
_LIST_MARKER: Final = re.compile(
    r"(?m)^[^\S\n]*(?:(\d{1,3})[.)](?=\s)|\((\d{1,3})\))|\[(\d{1,3})\]"
)


class _Token(NamedTuple):
    kind: str
    text: str
    money: str = ""
    suffix: str = ""


def numbers_in(text: str) -> list[Number]:
    """The numbers of ``text``, in order. ``text`` is lower case and without markdown."""
    markers = [next(filter(None, m.groups())) for m in _LIST_MARKER.finditer(text)]
    tokens = [_token(m) for m in _TOKENS.finditer(_LIST_MARKER.sub(" ; ", text))]
    found = [Number(value, "", True) for value in markers]
    index = 0
    while index < len(tokens):
        read = _number_at(tokens, index)
        if read is None:
            index += 1
            continue
        number, index = read
        found.append(number)
    return _split_cents(found)


def spoken_form(text: str) -> list[str]:
    """The words of ``text`` without case or punctuation, and its numbers as digits.

    Two texts with the same form sound the same: "Take 15 mg." and "take
    fifteen milligrams". Numbers said one after another are joined, as in a
    code read out digit by digit.
    """
    plain = unicodedata.normalize("NFC", text.casefold()).replace("\u2019", "").replace("'", "")
    tokens = [_token(m) for m in _TOKENS.finditer(plain)]
    words: list[str] = []
    index, joins = 0, False
    while index < len(tokens):
        read = _number_at(tokens, index)
        if read is None:
            token = tokens[index]
            # A vowel sign of Hindi, say, is no word character but is no punctuation.
            if token.kind != "stop" or unicodedata.category(token.text[0])[0] not in "PSCZ":
                words.append(token.text)
                joins = False
            index += 1
            continue
        number, index = read
        for part in _split_cents([number]):
            if joins:
                words[-1] += part.value
            else:
                words.append(part.value)
            joins = not part.unit
            if part.unit:
                words.append(part.unit)
    return words


def _token(match: re.Match[str]) -> _Token:
    kind = next(k for k in ("time", "digits", "word", "stop") if match[k] is not None)
    return _Token(kind, match[kind], match["money"] or "", match["suffix"] or "")


def _number_at(tokens: list[_Token], start: int) -> tuple[Number, int] | None:
    token = tokens[start]
    money = CURRENCY.get(token.money, "")
    if token.kind == "time":
        hour, minute = re.split(r"[:.]", token.text)
        value = str(int(hour)) + ("" if minute == "00" else minute)
        return Number(value, money, False), start + 1
    if token.kind == "digits":
        return _digit_number(tokens, start, money)
    if token.kind != "word":
        return None
    return _word_number(tokens, start)


def _digit_number(tokens: list[_Token], start: int, money: str) -> tuple[Number, int]:
    token = tokens[start]
    raw, index = token.text.replace(",", ""), start + 1
    multiplier = {"k": 10**3, "m": 10**6, "bn": 10**9}.get(token.suffix, 1) if money else 1
    if token.suffix == "" and index < len(tokens) and tokens[index].text in SCALES:
        multiplier, index = SCALES[tokens[index].text], index + 1
    optional = token.suffix == "x" or (token.suffix in ("st", "nd") and raw in ("1", "2"))
    return _finished(tokens, index, raw, multiplier, money, optional)


def _finished(
    tokens: list[_Token], index: int, raw: str, multiplier: int, money: str, optional: bool
) -> tuple[Number, int]:
    """The number with its unit, which follows it unless a currency sign led it."""
    value = _canonical(raw, multiplier)
    unit, index = (money, index) if money else _unit_at(tokens, index)
    # "$15.50" is said "fifteen dollars and fifty cents", or "fifteen fifty".
    if money and multiplier == 1 and re.fullmatch(r"\d+\.\d\d", raw):
        whole, cents = raw.split(".")
        value = whole if cents == "00" else f"{whole}|{cents}"
    return Number(value, unit, optional or value == "1"), index


def _canonical(raw: str, multiplier: int) -> str:
    if multiplier > 1:
        # Rounded, so that "1.005 million" keeps no binary fraction.
        raw = f"{round(float(raw) * multiplier, 6):f}"
    return raw.rstrip("0").rstrip(".") if "." in raw else raw


def _unit_at(tokens: list[_Token], index: int) -> tuple[str, int]:
    if index >= len(tokens) or tokens[index].kind != "word":
        return "", index
    word = tokens[index].text
    if word == "per" and index + 1 < len(tokens) and tokens[index + 1].text == "cent":
        return "percent", index + 2
    unit = UNITS.get(word, "")
    return unit, index + 1 if unit else index


def _word_number(tokens: list[_Token], start: int) -> tuple[Number, int] | None:
    word = tokens[start].text
    if word in ("once", "twice"):
        return Number("1" if word == "once" else "2", "", True), start + 1
    if word in ("oh", "o"):
        # A zero only between digits, as in "nine oh five".
        before = tokens[start - 1] if start else None
        said = before is not None and (before.text in ONES or before.text in TENS)
        return (Number("0", "", True), start + 1) if said else None
    if word in ORDINALS:
        value = str(ORDINALS[word])
        return Number(value, "", value in ("1", "2")), start + 1
    if word not in ONES and word not in TENS and word != "hundred" and word not in SCALES:
        return None
    total, index, ordinal = _compose(tokens, start)
    if ordinal:
        return Number(str(total), "", total in (1, 2)), index
    raw, index = _decimals(tokens, str(total), index)
    multiplier = 1
    if "." in raw and index < len(tokens) and tokens[index].text in SCALES:
        multiplier, index = SCALES[tokens[index].text], index + 1
    return _finished(tokens, index, raw, multiplier, "", False)


def _decimals(tokens: list[_Token], whole: str, index: int) -> tuple[str, int]:
    """``whole`` with the digits said after "point", if any."""
    if index >= len(tokens) or tokens[index].text != "point":
        return whole, index
    digits, after = "", index + 1
    while after < len(tokens):
        word = tokens[after].text
        value = 0 if word in ("oh", "o") else ONES.get(word, TENS.get(word))
        if value is None:
            break
        digits, after = digits + str(value), after + 1
    return (f"{whole}.{digits}", after) if digits else (whole, index)


def _compose(tokens: list[_Token], start: int) -> tuple[int, int, bool]:
    """One cardinal or ordinal said in several words.

    Returns its value, the index after it, and whether it ended in an ordinal.
    """
    total, group, scale, index = 0, 0, 10**12, start
    while index < len(tokens):
        word = tokens[index].text
        if word == "hundred" and group < 100:
            group = (group or 1) * 100
        elif word in SCALES and SCALES[word] < scale and (group or index == start):
            scale = SCALES[word]
            total, group = total + (group or 1) * scale, 0
            if index + 1 < len(tokens) and tokens[index + 1].text == ",":
                index += 1
        elif (value := _fits(group, word)) is not None:
            group += value
        elif _fits(group, ORDINALS.get(word)) is not None:
            return total + group + ORDINALS[word], index + 1, True
        elif word == "and" and index > start and _joins(tokens, index, group, scale):
            pass
        else:
            break
        index += 1
    return total + group, index, False


def _fits(group: int, word: str | int | None) -> int | None:
    """The value of ``word``, if it can be the next part of a group worth ``group``."""
    if isinstance(word, int):
        value = word
    else:
        value = None if word is None else ONES.get(word, TENS.get(word))
    if value is None or (group and not value):
        return None
    last = group % 100
    after_tens = last >= 20 and last % 10 == 0 and 0 < value < 10
    return value if last == 0 or after_tens else None


def _joins(tokens: list[_Token], index: int, group: int, scale: int) -> bool:
    """Whether the "and" at ``index`` is inside one number.

    "a hundred and fifty" is one; "one hundred and two hundred" is two.
    """
    if group % 100 or not (group or scale < 10**12):
        return False
    after, small = index + 1, 0
    while after < len(tokens) and (value := _fits(small, tokens[after].text)) is not None:
        small, after = small + value, after + 1
    if not small:
        return False
    following = tokens[after].text if after < len(tokens) else ""
    if following == "hundred":
        return False
    return following not in SCALES or SCALES[following] < scale


def _split_cents(found: list[Number]) -> list[Number]:
    """Split "$15|50" into dollars and cents; "$0.50" is only the cents."""
    split: list[Number] = []
    for number in found:
        whole, bar, cents = number.value.partition("|")
        if not bar:
            split.append(number)
            continue
        if whole != "0":
            split.append(Number(whole, number.unit, whole == "1"))
        split.append(Number(cents.lstrip("0"), "cent", cents == "01"))
    return split
