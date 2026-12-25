# SPDX-License-Identifier: Apache-2.0

"""Web addresses without the parts that can hold credentials."""

from __future__ import annotations

import re
from typing import Final
from urllib.parse import unquote, urlsplit, urlunsplit

# A scheme is only looked for where a run of its characters starts, so that the
# scan stays linear.
ADDRESS: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9+.-])[A-Za-z0-9+.-]++://[^\s"'<>]+"""
)
_QUERY_BREAK: Final[re.Pattern[str]] = re.compile(r"[?&=#]")
_WORD_BREAK: Final[re.Pattern[str]] = re.compile(r"[\s+_-]+")
_MIN_QUERY_WORDS: Final[int] = 3


def public_address(address: str) -> str:
    """Return ``address`` without user, password, query and fragment."""
    if "://" not in address:
        return re.sub(r"^(//)?[^/]*@", r"\1", re.split("[?#]", address)[0])
    try:
        parts = urlsplit(address)
    except ValueError:
        return "[address not shown]"
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def marked_address(address: str) -> str:
    """Return ``address`` without user, query and fragment, saying what was cut.

    A query or fragment can hold a credential, so it never stays as written. It
    can also hold an instruction, so words found in it are shown.
    """
    path = re.split("[?#]", address)[0]
    # Without ``//`` an ``@`` is not before a host, and the text may be words.
    public = public_address(path) if "//" in path else path
    query = address[len(path) :]
    # What an earlier pass wrote, as far as ``ADDRESS`` reads it.
    if query == "?[query":
        return address
    if not query:
        return public
    said = _query_words(query)
    sign = f"query not shown; words: {said}" if said else "query not shown"
    return f"{public}?[{sign}]"


def _query_words(query: str) -> str:
    """The parts of a query that hold at least three words."""
    kept: list[str] = []
    for part in _QUERY_BREAK.split(unquote(query)):
        words = [word for word in _WORD_BREAK.split(part) if word]
        if sum(word.isalpha() for word in words) >= _MIN_QUERY_WORDS:
            kept.append(" ".join(words))
    return "; ".join(kept)
