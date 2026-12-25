# SPDX-License-Identifier: Apache-2.0

"""The text of a value as the agent's model read it, without the files.

The text is ``str(value)``. Nothing is rebuilt from the value: the files found
in it are replaced where they stand, so no key, field, depth or encoding can
remove or add a word.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, cast

from sahajiva.safety_toolkit.core._internal.encoded import blob_marker
from sahajiva.safety_toolkit.core._internal.files import Files, find_files
from sahajiva.safety_toolkit.core._internal.url_scan import replace_data_urls
from sahajiva.safety_toolkit.core.media import MediaItem

FILE_REMOVED: Final[str] = "[file data, not shown]"
_TOO_DEEP: Final[str] = "[nested too deeply, not shown]"
_NOT_SHOWN: Final[str] = "[value not shown]"
_MAX_DEPTH: Final[int] = 100
# A run of base64 characters, with the escapes that reprs and JSON encoders write.
_RUN: Final[re.Pattern[str]] = re.compile(
    r"(?:[A-Za-z0-9+/_=\r\n-]++|\\{1,4}[/rn]|\\{1,2}u00(?:2[bBfF]|3[dD]))++"
)
_BREAK: Final[re.Pattern[str]] = re.compile(r"(\r?\n|(?:\\{1,4}[rn])+)")
_ESCAPE: Final[re.Pattern[str]] = re.compile(r"\\{1,4}(u00..|[/rn])|[\r\n]")
# Where a bytes literal can start. Each literal ends at the next quote of its
# kind, so reading one from every start is still linear.
_BYTES_START: Final[re.Pattern[str]] = re.compile(r"""(?<![A-Za-z0-9_\\])b(?=['"])""")
_BYTES: Final[re.Pattern[str]] = re.compile(
    r"""b'[^'\\]*+(?:\\.[^'\\]*+)*+'|b"[^"\\]*+(?:\\.[^"\\]*+)*+\"""", re.DOTALL
)
_TOKEN: Final[re.Pattern[str]] = re.compile(r"""[^\s"'<>]+""")


@dataclass(frozen=True)
class Shown:
    """A value as text, the media found in it, and whether some could not be read."""

    text: str
    media: tuple[MediaItem, ...] = ()
    unreadable: bool = False


def shown_text(value: object) -> Shown:
    """Return ``str(value)`` with its files replaced by markers.

    Raises whatever ``str(value)`` raises.
    """
    if isinstance(value, bytes | bytearray | memoryview):
        data = bytes(value)
        marker = blob_marker(data)
        if isinstance(value, memoryview):
            return Shown(marker or f"[binary data, {len(data)} bytes]")
        if marker is not None:
            return Shown(marker)
    text = str(value)
    files = find_files(value)
    text, from_urls = scrub(text, files)
    return Shown(text, media_of(files, from_urls), files.unreadable)


def scrub(text: str, files: Files) -> tuple[str, list[MediaItem]]:
    """Replace ``files`` and data URLs in ``text``, and return the URLs' media."""
    return replace_data_urls(_replace_files(text, files))


def media_of(files: Files, from_urls: list[MediaItem]) -> tuple[MediaItem, ...]:
    """The media of a value: what its blocks name, then what else its text held."""
    # A block's data URL is seen twice, in the walk and in the text.
    known = {item.sha256 for item in files.media if item.sha256}
    return (*files.media, *(item for item in from_urls if item.sha256 not in known))


def rebuilt(value: object, files: Files, found: list[MediaItem], active: set[int]) -> object:
    """Return ``value`` without ``files``, as dicts, lists and tuples where it was.

    Any other value that holds one becomes its text, so that nothing ``str``
    hid is shown. ``found`` collects the media of the data URLs replaced.
    """
    is_dict = isinstance(value, dict) and type(value).__repr__ is dict.__repr__
    if not (is_dict or type(value) in (list, tuple)):
        return _rebuilt_leaf(value, files, found)
    if id(value) in active:
        return "[...]"
    if len(active) >= _MAX_DEPTH:
        # Still every word of it, as its text.
        return _rebuilt_leaf(value, files, found)
    active.add(id(value))
    result: object
    if is_dict:
        pairs = cast("dict[object, object]", value)
        result = {}
        for key, item in pairs.items():
            new = rebuilt(key, files, found, active)
            # Two keys can read alike once their data is gone.
            if new in result:
                new = f"{new} ({len(result)})"
            result[new] = rebuilt(item, files, found, active)
    else:
        items = [rebuilt(i, files, found, active) for i in cast("list[object]", value)]
        result = tuple(items) if isinstance(value, tuple) else items
    active.discard(id(value))
    return result


def _rebuilt_leaf(value: object, files: Files, found: list[MediaItem]) -> object:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, bytes | bytearray | memoryview):
        data = bytes(value)
        marker = blob_marker(data)
        if marker is None:
            words = data.decode(errors="replace")
            text, media = scrub(words, files)
            found.extend(media)
            return value if text == words else text
        return marker
    try:
        text = str(value)
    except RecursionError:
        return _TOO_DEEP
    except Exception:  # the agent's own ``__str__``: it must not stop the agent
        return _NOT_SHOWN
    new, media = scrub(text, files)
    found.extend(media)
    return value if new == text and not files.hidden else new


def _replace_files(text: str, files: Files) -> str:
    if files.blobs:
        text = _replace_blobs(text, files.blobs)
    if files.payloads:
        text = _RUN.sub(lambda run: _replace_run(run[0], files.payloads), text)
    if files.addresses:
        text = _TOKEN.sub(lambda token: _replace_address(token[0], files.addresses), text)
    return text


def _replace_blobs(text: str, blobs: dict[str, str]) -> str:
    kept: list[str] = []
    done = 0
    for start in _BYTES_START.finditer(text):
        if start.start() < done:
            continue
        literal = _BYTES.match(text, start.start())
        if literal is not None and literal[0] in blobs:
            kept += [text[done : start.start()], f"'{blobs[literal[0]]}'"]
            done = literal.end()
    return "".join([*kept, text[done:]])


def _unescaped(run: str) -> str:
    def plain(match: re.Match[str]) -> str:
        escape = match[1]
        if escape is None or escape in "rn":
            return ""
        return "/" if escape == "/" else chr(int(escape[1:], 16))

    return _ESCAPE.sub(plain, run)


def _replace_run(run: str, payloads: set[str]) -> str:
    if _unescaped(run) in payloads:
        return FILE_REMOVED
    # A line break before or after the file joins the run.
    pieces = _BREAK.split(run)
    return "".join(FILE_REMOVED if _unescaped(p) in payloads else p for p in pieces)


def _replace_address(token: str, addresses: dict[str, str]) -> str:
    plain = token.replace("\\/", "/").replace("\\u0026", "&").replace("\\u003d", "=")
    return addresses.get(plain, token)
