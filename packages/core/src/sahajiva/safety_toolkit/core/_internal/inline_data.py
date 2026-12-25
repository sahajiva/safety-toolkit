# SPDX-License-Identifier: Apache-2.0

"""File data held inside values: data URLs and raw bytes.

A :class:`Scrubber` writes a short marker where the data was and records an
item for each image, audio or video file named by a data URL it replaces.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, cast

from sahajiva.safety_toolkit.core._internal.data_urls import replace_data_urls
from sahajiva.safety_toolkit.core._internal.shown_parts import Parts, parts_of
from sahajiva.safety_toolkit.core.media import MediaItem

TOO_DEEP: Final[str] = "[nested too deeply, not shown]"
_MAX_DEPTH: Final[int] = 100


class _SelfReference:
    """Stands where a container holds itself, much as ``str`` writes it."""

    def __init__(self, value: object) -> None:
        self._text = "{...}" if isinstance(value, Mapping) else "[...]"

    def __repr__(self) -> str:
        return self._text


class Scrubber:
    """Replaces file data in values and collects the media it finds."""

    def __init__(self) -> None:
        self.media: list[MediaItem] = []
        self._parts: dict[int, Parts] = {}
        self._holds_data: set[int] = set()

    def text(self, value: str) -> str:
        """Return ``value`` with every data URL replaced by a marker."""
        scrubbed, media = replace_data_urls(value)
        self.media.extend(media)
        return scrubbed

    def value(self, value: object) -> object:
        """Return ``value`` without file data, leaving the caller's object as it is.

        A value that holds none is returned itself, so that ``str`` of it does
        not change.
        """
        self._find_data(value)
        return self._rebuild(value, set())

    def _find_data(self, root: object) -> None:
        """Note every value inside ``root`` that holds file data, without recursion."""
        seen: dict[int, object] = {id(root): root}
        holders: dict[int, list[int]] = {}
        found: list[int] = []
        waiting = [root]
        while waiting:
            node = waiting.pop()
            if isinstance(node, str):
                if replace_data_urls(node)[0] != node:
                    found.append(id(node))
            elif isinstance(node, bytes | bytearray | memoryview):
                found.append(id(node))
            elif (parts := parts_of(node)) is not None:
                self._parts[id(node)] = parts
                for child in parts.children:
                    holders.setdefault(id(child), []).append(id(node))
                    if id(child) not in seen:
                        seen[id(child)] = child
                        waiting.append(child)
        while found:
            key = found.pop()
            if key not in self._holds_data:
                self._holds_data.add(key)
                found.extend(holders.get(key, []))

    def _rebuild(self, value: object, active: set[int]) -> object:
        if id(value) not in self._holds_data:
            return value
        if isinstance(value, str):
            # A subclass that renders itself in its own way may be hiding its text.
            cls = type(value)
            plain = cls.__repr__ is str.__repr__ and cls.__str__ is str.__str__
            return self.text(value) if plain else _hidden(cast("object", value))
        if isinstance(value, bytes | bytearray | memoryview):
            return f"[binary data, {len(bytes(cast('bytes', value)))} bytes]"
        if id(value) in active:
            return _SelfReference(value)
        if len(active) >= _MAX_DEPTH:
            return TOO_DEEP
        parts = self._parts[id(value)]
        if parts.rebuild is None:
            return _hidden(value)
        active.add(id(value))
        children = [self._rebuild(child, active) for child in parts.children]
        active.discard(id(value))
        return parts.rebuild(children)


def _hidden(value: object) -> str:
    return f"[{type(value).__name__} with binary data, not shown]"
