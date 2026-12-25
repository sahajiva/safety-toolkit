# SPDX-License-Identifier: Apache-2.0

"""What ``str`` shows of a value, taken apart so that it can be rebuilt.

A value that renders itself in its own way may hide fields. It is never
rebuilt from them, so a rebuilt value shows nothing ``str`` did not.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Final, cast

from pydantic import BaseModel

_CONTAINER_REPRS: Final[tuple[object, ...]] = (
    list.__repr__,
    tuple.__repr__,
    set.__repr__,
    frozenset.__repr__,
)


@dataclass(frozen=True)
class Parts:
    """The values inside a value.

    ``rebuild`` makes a value that reads like the original from replacements
    for ``children``. It is ``None`` when the value renders itself in its own
    way, and then ``children`` are only for finding file data.
    """

    children: list[object]
    rebuild: Callable[[list[object]], object] | None


class _Pairs:
    """Renders as a dict does, with keys that need not be hashable or unique."""

    def __init__(self, pairs: list[tuple[object, object]]) -> None:
        self._pairs = pairs

    def __repr__(self) -> str:
        return "{" + ", ".join(f"{k!r}: {v!r}" for k, v in self._pairs) + "}"


def _pairs(values: list[object]) -> _Pairs:
    return _Pairs(list(zip(values[::2], values[1::2], strict=True)))


def parts_of(value: object) -> Parts | None:
    """Return the parts of ``value``, or ``None`` if it holds no values."""
    if isinstance(value, Mapping):
        return _mapping_parts(cast("Mapping[object, object]", value))
    if isinstance(value, list | tuple | set | frozenset):
        return _collection_parts(cast("Iterable[object]", value))
    if isinstance(value, BaseModel):
        return _model_parts(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_parts(value)
    return None


def _mapping_parts(value: Mapping[object, object]) -> Parts:
    children = [part for pair in value.items() for part in pair]
    plain = type(value).__repr__ is dict.__repr__ and type(value).__str__ is object.__str__
    return Parts(children, _pairs if plain else None)


def _collection_parts(value: Iterable[object]) -> Parts:
    children = list(value)
    cls = type(value)
    plain = cls.__repr__ in _CONTAINER_REPRS and cls.__str__ is object.__str__
    names = cast("tuple[str, ...]", getattr(value, "_fields", ()))
    if names and str(value) == _rendering(cls.__name__, zip(names, children, strict=True)):
        plain = True
    # A set cannot hold every replacement, so it reads as a list.
    return Parts(children, (tuple if isinstance(value, tuple) else list) if plain else None)


def _model_parts(value: BaseModel) -> Parts:
    cls = type(value)
    plain = (
        cls.__str__ is BaseModel.__str__
        and cls.__repr__ is BaseModel.__repr__
        and cls.__repr_str__ is BaseModel.__repr_str__
    )
    if not plain:
        return Parts([item for _, item in cast("Iterable[tuple[str, object]]", value)], None)
    # What pydantic itself renders: fields hidden with ``repr=False`` are left out.
    shown = list(cast("Iterable[tuple[str | None, object]]", value.__repr_args__()))
    names = [name for name, _ in shown]
    return Parts(
        [item for _, item in shown],
        lambda new: _Pairs(list(zip(names, new, strict=True))),
    )


def _dataclass_parts(value: object) -> Parts:
    fields = dataclasses.fields(cast("type", type(value)))
    names = [f.name for f in fields if f.repr]
    shown = [cast("object", getattr(value, name)) for name in names]
    if str(value) != _rendering(type(value).__qualname__, zip(names, shown, strict=True)):
        return Parts([cast("object", getattr(value, f.name)) for f in fields], None)
    return Parts(shown, lambda new: _Pairs(list(zip(names, new, strict=True))))


def _rendering(name: str, fields: Iterable[tuple[str, object]]) -> str:
    """Return the text a generated ``__repr__`` writes."""
    return f"{name}({', '.join(f'{key}={item!r}' for key, item in fields)})"
