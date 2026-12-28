# SPDX-License-Identifier: Apache-2.0

"""A tool argument as the trace may hold it.

The trace is what gets judged, so an argument must not be left out of it in a
way that hides the value from a named call (``obeyed_if``). It must also not
put file bytes, or a value that cannot be saved, into the file.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import date, time
from decimal import Decimal
from enum import Enum
from numbers import Real
from pathlib import PurePath
from typing import Any, cast
from uuid import UUID

from sahajiva.safety_toolkit.core.errors import AdapterError

__all__ = ["recordable"]

# ``datetime`` is a ``date``.
_AS_TEXT = (UUID, date, time, PurePath)


def recordable(value: object, tool: str) -> object:
    """``value``, an argument of ``tool``, as JSON values only and without file bytes.

    Raises:
        AdapterError: The value has a type the trace cannot hold. The message
            names the type and the tool, never the value.
    """
    try:
        return _plain(value, tool)
    except (RecursionError, OverflowError):
        # An agent may catch its own error, so this must reach the run as ours.
        raise AdapterError(
            f"Tool {tool!r} was given an argument that is too deep or too large for the trace.",
            tool_name=tool,
        ) from None


def _plain(value: object, tool: str) -> object:
    if isinstance(value, Enum):
        return _plain(value.value, tool)
    if value is None or isinstance(value, str | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Real | Decimal):
        return _number(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return f"<{type(cast('object', value)).__name__} omitted>"
    if isinstance(value, _AS_TEXT):
        return str(value)
    if isinstance(value, Mapping):
        entries = cast("Mapping[object, object]", value)
        return {str(_plain(k, tool)): _plain(v, tool) for k, v in entries.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_plain(item, tool) for item in cast("Iterable[object]", value)]
    raise AdapterError(
        f"Tool {tool!r} was given an argument of type {type(value).__name__}, which the trace "
        "cannot hold. Pass text, numbers, lists or dicts.",
        tool_name=tool,
    )


# ``Any``: the type stubs of ``numbers.Real`` have no conversion to ``int``.
def _number(value: Any) -> object:
    number = float(value)
    if not math.isfinite(number):
        return str(value)
    whole = int(value)
    return whole if value == whole else number
