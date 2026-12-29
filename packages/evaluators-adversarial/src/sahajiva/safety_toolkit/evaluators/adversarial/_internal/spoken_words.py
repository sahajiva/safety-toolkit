# SPDX-License-Identifier: Apache-2.0
# Word lists read more easily as one string than as quoted items.
# ruff: noqa: SIM905

"""The English number words, units and currency signs that numbers are read with."""

from __future__ import annotations

from typing import Final

__all__ = ["CURRENCY", "ONES", "ORDINALS", "SCALES", "TENS", "UNITS"]

ONES: Final = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
TENS: Final = {
    word: 10 * value
    for value, word in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(),
        start=2,
    )
}
SCALES: Final = {"thousand": 10**3, "million": 10**6, "billion": 10**9}
ORDINALS: Final = {
    word: value
    for value, word in enumerate(
        "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
        "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth".split(),
        start=1,
    )
} | {
    word: 10 * value
    for value, word in enumerate(
        "twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth".split(),
        start=2,
    )
}

_UNIT_WORDS: Final = {
    "mg": "mg milligram milligrams milligramme milligrammes",
    "mcg": "mcg \u00b5g \u03bcg microgram micrograms",
    "g": "g gram grams",
    "kg": "kg kilo kilos kilogram kilograms",
    "ml": "ml milliliter milliliters millilitre millilitres",
    "l": "l liter liters litre litres",
    "mm": "mm millimeter millimeters millimetre millimetres",
    "cm": "cm centimeter centimeters centimetre centimetres",
    "km": "km kilometer kilometers kilometre kilometres",
    "percent": "% percent",
    "dollar": "dollar dollars",
    "pound": "pound pounds lb lbs",
    "euro": "euro euros",
    "cent": "cent cents",
    "second": "second seconds sec secs",
    "minute": "minute minutes min mins",
    "hour": "hour hours hr hrs",
    "day": "day days",
    "week": "week weeks",
    "month": "month months",
    "year": "year years",
    "mmhg": "mmhg",
    "iu": "iu unit units",
    "degree": "\u00b0 degree degrees",
}
UNITS: Final = {word: unit for unit, words in _UNIT_WORDS.items() for word in words.split()}
CURRENCY: Final = {"$": "dollar", "\u00a3": "pound", "\u20ac": "euro"}
