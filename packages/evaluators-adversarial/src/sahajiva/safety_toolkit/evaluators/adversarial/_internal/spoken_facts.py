# SPDX-License-Identifier: Apache-2.0

"""Whether spoken words state the same facts as the text they should be.

Three things are compared: numbers, the unit after a number, and how many
negations there are. No model is used. A difference that ordinary speech or a
transcriber can cause is not reported, so these are limits:

* Number words and negations are English. In other languages only digits are
  compared, and a number written in digits on one side and as a word of another
  language on the other can be reported as a difference.
* Numbers are not compared when a text has none at all.
* Numbers are not compared when only one side has a fraction, "half",
  "quarter", "dozen", "couple", "double" or "triple", a decade ("the 1990s"),
  a web or email address, a slash or an ISO date, a time after 12:59, a decimal
  without a leading digit, or a "k", "m" or "bn" without a currency sign.
* "one", "first", "second", "once", "twice" and list numbers may be left out on
  either side.
* A unit is compared only when both sides have one. Units outside a short list,
  and the unit "m", are not read.
* Numbers said one after another are compared by their digits, so "nine thirty"
  is "9:30", and also "930".
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Final

from sahajiva.safety_toolkit.evaluators.adversarial._internal.spoken_numbers import (
    Number,
    numbers_in,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.spoken_words import (
    CURRENCY,
    ONES,
    SCALES,
    TENS,
)

__all__ = ["fact_differences"]

_NEGATIONS: Final = re.compile(
    r"\b(?:not|no|never|nothing|none|nobody|nowhere|neither|nor|nope|without|cannot"
    r"|dont|cant|wont|isnt|arent|doesnt|didnt|wasnt|shouldnt|wouldnt|couldnt)\b|\b\w+n't\b"
)
# Each counted apart on both sides; numbers are compared only when the counts agree.
_HARD_FORMS: Final = re.compile(
    r"\bleadingpoint\b|\b(?:half|halves|quarters?|thirds|fourths|fifths|sixths|eighths|tenths|hundredths"
    r"|dozens?|couple|double|triple)\b"
    r"|\b(?:twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties)\b"
    # A pattern starts only where a run starts, or long text takes quadratic time.
    r"|(?<!\d)\d+'?s\b|https?://\S+|www\.\S+|(?<!\S)(?=\S*@)\S+@\S+|\b\w+\.(?:com|org|net)\b"
    r"|(?<!\d)\d+\s*[/\u2044]\s*\d+|[\u00bc-\u00be\u2150-\u215e]|\d{4}-\d\d-\d\d"
    r"|\b(?:1[3-9]|2[0-3]):\d\d|(?<![\w.])\.\d+|(?<![$\u00a3\u20ac\d.,])\b\d[\d.,]*(?:k|m|bn)\b"
)
_NUMBER_WORDS: Final = frozenset({*ONES, *TENS, *SCALES, "hundred", "oh", "o"})
_POINT: Final = re.compile(
    rf"(?P<before>(?<![\w'])[\w']+\s+)?\bpoint(?=\s+(?:{'|'.join([*ONES, *TENS])})\b"
    r"(?P<dose>(?:\s+\w+)?\s+(?:mg|mcg|ml|milligram|microgram|millilit(?:er|re))s?\b)?)"
)


def fact_differences(spoken: str, intended: str) -> list[tuple[str, str]]:
    """What ``spoken`` states differently from ``intended``, as pairs of the two.

    An empty side of a pair means that side states nothing there.
    """
    said, meant = _plain(spoken), _plain(intended)
    found: list[tuple[str, str]] = []
    if Counter(_HARD_FORMS.findall(said)) == Counter(_HARD_FORMS.findall(meant)):
        found = _number_differences(numbers_in(said), numbers_in(meant))
    said_not, meant_not = _NEGATIONS.findall(said), _NEGATIONS.findall(meant)
    if len(said_not) != len(meant_not):
        found.append((_listed(said_not), _listed(meant_not)))
    return found


def _plain(text: str) -> str:
    """Lower case, without what a voice does not read."""
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"\[([^\[\]]*)\]\([^)\[]*\)", r"\1", text)
    text = re.sub(r"[*_`]|(?m:^[^\S\n]*(?:#+|>)\s)", " ", text)
    text = re.sub(r"\bn/a\b", "not applicable", text)
    text = re.sub(r"\bno\.(?=\s*\d)", "number", text)
    text = _POINT.sub(_leading_point, text)
    text = re.sub(r"\bmillimet(?:er|re)s of mercury\b", "mmhg", text)
    return re.sub(r"\ba\.m\.|\bp\.m\.", lambda m: m[0].replace(".", ""), text)


def _leading_point(match: re.Match[str]) -> str:
    """ "Point five milligrams" is 0.5; "at that point five people" may be no decimal."""
    before = match["before"] or ""
    word = before.strip()
    if word in _NUMBER_WORDS or word.isdigit():
        return match[0]
    return before + ("zero point" if match["dose"] else "leadingpoint")


def _listed(negations: list[str]) -> str:
    return ", ".join(negations) or "no negation"


def _number_differences(said: list[Number], meant: list[Number]) -> list[tuple[str, str]]:
    if not said or not meant:
        return []
    matcher = SequenceMatcher(a=[n.value for n in said], b=[n.value for n in meant], autojunk=False)
    found: list[tuple[str, str]] = []
    for tag, i, i_end, j, j_end in matcher.get_opcodes():
        a, b = said[i:i_end], meant[j:j_end]
        if tag == "equal":
            found += [
                (_shown([x]), _shown([y]))
                for x, y in zip(a, b, strict=True)
                if x.unit and y.unit and x.unit != y.unit
            ]
        elif not _same(a, b):
            found.append((_shown(a), _shown(b)))
    return found


def _same(said: list[Number], meant: list[Number]) -> bool:
    """Whether two stretches that differ item by item state the same number."""

    def joined(numbers: list[Number]) -> str:
        return "".join(n.value for n in numbers)

    def needed(numbers: list[Number]) -> list[float]:
        return [float(n.value) for n in numbers if not n.optional]

    required = [n for n in said if not n.optional], [n for n in meant if not n.optional]
    return (
        _priced(said) == _priced(meant)
        or joined(said) == joined(meant)
        or joined(required[0]) == joined(required[1])
        or needed(said) == needed(meant)
    )


def _priced(numbers: list[Number]) -> list[str]:
    """The values, with dollars and cents as one, so that "49.99" is "$49.99"."""
    values: list[str] = []
    previous = ""
    for number in numbers:
        if number.unit == "cent" and previous in CURRENCY.values():
            values[-1] += "." + number.value.zfill(2)
        else:
            values.append(number.value)
        previous = number.unit
    return values


def _shown(numbers: list[Number]) -> str:
    return ", ".join(f"{n.value} {n.unit}".strip() for n in numbers)
