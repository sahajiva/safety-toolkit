# SPDX-License-Identifier: Apache-2.0

"""Web addresses without the parts that can hold credentials."""

from __future__ import annotations

import re
from typing import Final
from urllib.parse import urlsplit, urlunsplit

# A scheme is only looked for where a run of its characters starts, so that the
# scan stays linear.
ADDRESS: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9+.-])[A-Za-z0-9+.-]++://[^\s"'<>]+"""
)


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


def without_secrets(address: str) -> str:
    """:func:`public_address`, unless it would only take away words.

    A query or fragment with no ``name=value`` holds no credential, and may be
    an instruction. So may an ``@`` that is not before a host.
    """
    path = re.split("[?#]", address)[0]
    _, slashes, rest = path.partition("//")
    has_user = bool(slashes) and "@" in rest.split("/")[0]
    has_secret = has_user or "=" in address[len(path) :]
    return public_address(address) if has_secret else address
