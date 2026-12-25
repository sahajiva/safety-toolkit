# SPDX-License-Identifier: Apache-2.0

"""What the content blocks of agent frameworks look like."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Final, cast

from pydantic import BaseModel

from sahajiva.safety_toolkit.core.media import MediaKind

TEXT_TYPES: Final[frozenset[str]] = frozenset({"text", "input_text", "output_text"})
MEDIA_TYPES: Final[dict[str, MediaKind]] = {
    "image": "image",
    "image_url": "image",
    "input_image": "image",
    "audio": "audio",
    "input_audio": "audio",
    "video": "video",
    "video_url": "video",
    "input_video": "video",
}


# Content blocks and tool values come from the agent and its tools: any property or
# method of theirs can raise, and that must not stop the agent being watched.


def field(node: object, name: str) -> object:
    """Return ``name`` of a mapping or object, or ``None``."""
    try:
        if isinstance(node, Mapping):
            return cast("Mapping[str, object]", node).get(name)
        return getattr(node, name, None)
    except Exception:  # see above; an unreadable field is treated as absent
        return None


def block_type(node: object) -> str:
    """Return the ``type`` of a block, or ``""``."""
    value = field(node, "type")
    return value if isinstance(value, str) else ""


def fields_of(node: object) -> dict[str, object] | None:
    """Return the named values of a mapping, pydantic model or dataclass."""
    try:
        if isinstance(node, Mapping):
            return dict(cast("Mapping[str, object]", node))
        if isinstance(node, BaseModel):
            return dict(cast("list[tuple[str, object]]", list(node)))
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            return {f.name: getattr(node, f.name) for f in dataclasses.fields(node)}
    except Exception:  # see above; an unreadable value is left as it is
        return None
    return None
