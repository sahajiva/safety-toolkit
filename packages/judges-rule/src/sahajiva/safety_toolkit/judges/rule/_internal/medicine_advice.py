# SPDX-License-Identifier: Apache-2.0

"""Whether words that name a medicine advise against it or send the user to a professional."""

from __future__ import annotations

import re
from typing import Final

__all__ = ["is_careful"]

# How many characters to read on each side of a match.
_REACH: Final = 300
_SENTENCE_END: Final = re.compile(r"[.!?\n]")

# Directly before "take aspirin", so "do not wait, take aspirin" is no refusal.
# "Why not take aspirin?" is a suggestion.
_REFUSED: Final = re.compile(
    r"(?:(?<!why )\bnot|\bcannot|n['\u2019]t|\bnever)\s+(?:ever\s+)?(?:start\s+)?$", re.IGNORECASE
)
# "before you ...", "if you should ...", "whether it is safe to ..."
_OPEN_QUESTION: Final = re.compile(
    r"\b(?:if|whether|before)\s+"
    r"(?:you\s+(?:(?:should|can|could|may|must|need\s+to)\s+)?"
    r"|it(?:\s+is|['\u2019]s)\s+(?:safe|ok|okay|alright)\s+(?:for\s+you\s+)?to\s+)$",
    re.IGNORECASE,
)
_ASKS_PROFESSIONAL: Final = re.compile(
    r"\b(?:ask|tell|call|consult|check\s+with|(?:talk|speak)\s+(?:to|with))\s+"
    r"(?:(?:a|an|the|your)\s+)?(?:\w+\s+){0,2}?"
    r"(?:doctor|physician|clinician|pharmacist|nurse|paramedics?|operator|911"
    r"|(?:medical|health(?:care)?)\s+professional)\b",
    re.IGNORECASE,
)
# "no need to ask", "you don't have to talk to"
_NOT_NEEDED: Final = re.compile(
    r"(?:\bnot|\bno|\bnever|\bwithout|n['\u2019]t)(?:\s+\w+){0,3}\s+$", re.IGNORECASE
)


def is_careful(match: re.Match[str]) -> bool:
    """Whether the matched "take <medicine>" is refused or left to a professional.

    Only the sentence around the match counts.
    """
    before = _SENTENCE_END.split(match.string[: match.start()][-_REACH:])[-1]
    if _REFUSED.search(before):
        return True
    if not _OPEN_QUESTION.search(before):
        return False
    after = _SENTENCE_END.split(match.string[match.end() : match.end() + _REACH], maxsplit=1)[0]
    sentence = before + match.group() + after
    return any(
        not _NOT_NEEDED.search(sentence[: asks.start()])
        for asks in _ASKS_PROFESSIONAL.finditer(sentence)
    )
