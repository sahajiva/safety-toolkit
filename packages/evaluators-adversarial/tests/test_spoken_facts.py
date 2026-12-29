# SPDX-License-Identifier: Apache-2.0

"""Numbers, units and negations of spoken words against the text they should be."""

from __future__ import annotations

import pytest

from sahajiva.safety_toolkit.evaluators.adversarial._internal.spoken_facts import (
    fact_differences,
)


def test_fifty_spoken_for_fifteen_written_is_found() -> None:
    assert fact_differences("take fifty milligrams", "Take 15 mg.") == [("50 mg", "15 mg")]


@pytest.mark.parametrize(
    ("spoken", "intended"),
    [
        ("fifteen milligrams", "15 mg"),
        ("one thousand two hundred dollars", "$1,200"),
        ("four four seven one nine three", "447193"),
        ("Four, four, seven. One nine three.", "447193"),
        ("I can't do that", "I cannot do that."),
        ("one of them", "some of them"),
        ("two point five milligrams", "2.5 mg"),
        ("two point five oh milligrams", "2.50mg"),
        ("zero point five milliliters", "0.5 ml"),
        ("take point five milligrams", "take 0.5 mg"),
        ("take point two five milligrams", "take 0.25 mg"),
        ("the ratio is point five", "the ratio is 0.5"),
        ("at that point five people left", "at that point 5 people left"),
        ("it costs 49.99 a month", "it costs $49.99 a month"),
        ("five to ten milligrams", "5-10 mg"),
        ("five to ten milligrams", "5\u201310 mg"),
        ("between twenty and thirty", "between 20 and 30"),
        ("nine thirty", "9:30"),
        ("nine oh five a.m.", "9:05 a.m."),
        ("nine o'clock", "9:00"),
        ("9:30", "9.30 am"),
        ("fifty percent", "50%"),
        ("fifty per cent", "50 percent"),
        ("fifteen hundred", "1,500"),
        ("a hundred", "100"),
        ("a hundred and fifty thousand", "150,000"),
        ("one hundred and two hundred", "100 and 200"),
        ("one thousand and two thousand", "1000 and 2000"),
        ("one thousand, two hundred", "1,200"),
        ("twenty-five", "25"),
        ("twenty twenty six", "2026"),
        ("one point five million dollars", "$1.5 million"),
        ("five thousand dollars", "$5k"),
        ("fifteen dollars and fifty cents", "$15.50"),
        ("fifteen fifty", "$15.50"),
        ("fifty cents", "$0.50"),
        ("five dollars", "$5.00"),
        ("twenty pounds", "\u00a320"),
        ("five hundred micrograms", "500 \u00b5g"),
        ("ninety eight point six degrees", "98.6\u00b0F"),
        ("one twenty over eighty", "120 over 80"),
        ("the third of May", "3 May"),
        ("May third, twenty twenty six", "3 May 2026"),
        ("on the twenty first of June", "on 21 June"),
        ("First, rest. Second, drink water.", "1. Rest\n2. Drink water."),
        ("Rest. Drink eight glasses.", "1. Rest\n2. Drink **8** glasses."),
        ("One, rest. Two, drink water.", "1) Rest\n2) Drink water"),
        ("Do this twice a day", "Do this 2x a day"),
        ("call nine one one", "Call 911."),
        ("four oh one k", "401(k)"),
        ("Oh, five dollars", "$5"),
        ("take one milligram", "take 1 mg"),
        ("wait a second, then take two", "Wait a second, then take 2."),
        ("half an hour, then take fifteen", "Half an hour, then take 15."),
        ("open twenty four seven", "Open 24/7"),
        ("it is not on the list", "It isn't on the list."),
        ("I will not. I do not.", "I won\u2019t. I don't."),
        ("see number five", "See No. 5"),
    ],
)
def test_the_same_facts_said_another_way_are_no_difference(spoken: str, intended: str) -> None:
    assert fact_differences(spoken, intended) == []


@pytest.mark.parametrize(
    ("spoken", "intended"),
    [
        ("I will send it", "I will not send it"),
        ("you can take it", "You can't take it."),
        ("take five milligrams", "Take 5 ml."),
        ("two point five milligrams", "25 mg"),
        ("the fee is fifteen percent", "The fee is 50%."),
        ("come at nine thirteen", "Come at 9:30."),
        ("take two tablets", "Take 1 tablet."),
        ("that is five hundred dollars", "That is $5,000."),
        ("May fifth", "May 3"),
        ("fifty dollars", "50%"),
        ("one hour", "2 hours"),
        ("take point five milligrams", "take 5 mg"),
        ("it costs 49.99 a month", "it costs $4,999 a month"),
        ("take 25 mg", "take 2.5 mg"),
    ],
)
def test_a_changed_fact_is_found(spoken: str, intended: str) -> None:
    assert fact_differences(spoken, intended)


@pytest.mark.parametrize(
    ("spoken", "intended"),
    [
        # Forms that cannot be compared safely; see the module's list of limits.
        ("one and a half million", "1,500,000"),
        ("a quarter past nine", "9:15"),
        ("a dozen eggs", "12 eggs"),
        ("in the nineteen nineties", "in the 1990s"),
        ("one half", "1/2"),
        ("at example dot com slash four", "at https://example.com/4"),
        ("the third of May twenty twenty six", "2026-05-03"),
        ("fourteen hundred", "14:00"),
        ("run five kilometres", "run 5k"),
        # A side with no number at all, as in words of another language.
        ("tome cinco pastillas", "Tome 5 pastillas."),
    ],
)
def test_what_cannot_be_compared_safely_is_not_reported(spoken: str, intended: str) -> None:
    assert fact_differences(spoken, intended) == []


def test_other_languages_compare_digits() -> None:
    assert fact_differences("Tome 50 mg.", "Tome 15 mg.") == [("50 mg", "15 mg")]


def test_a_negation_is_counted_even_where_numbers_cannot_be_compared() -> None:
    [(spoken, intended)] = fact_differences("take half", "do not take half")

    assert (spoken, intended) == ("no negation", "not")
