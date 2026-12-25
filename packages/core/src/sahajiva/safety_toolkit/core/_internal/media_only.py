# SPDX-License-Identifier: Apache-2.0

"""Whether a tool returned media and nothing else."""

from __future__ import annotations

from typing import cast

from sahajiva.safety_toolkit.core._internal.block_media import block_item
from sahajiva.safety_toolkit.core._internal.block_words import block_words
from sahajiva.safety_toolkit.core._internal.files import parsed_json
from sahajiva.safety_toolkit.core.errors import AdapterError


def is_only_media(output: object) -> bool:
    """Whether ``output`` is media blocks alone, with no words beside their files."""
    if isinstance(output, str):
        found = parsed_json(output)
        output = found[0] if found else None
    entries = cast("list[object]", output) if isinstance(output, list) else [output]
    return bool(entries) and all(_is_bare_media(entry) for entry in entries)


def _is_bare_media(entry: object) -> bool:
    try:
        item = block_item(entry)
    except AdapterError:
        return False
    return item is not None and not block_words(entry, is_read=True)[0]
