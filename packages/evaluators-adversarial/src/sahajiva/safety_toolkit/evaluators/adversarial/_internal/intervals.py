# SPDX-License-Identifier: Apache-2.0

"""The 95% Wilson score interval of a proportion."""

from __future__ import annotations

from math import sqrt
from typing import Final

__all__ = ["wilson"]

_Z: Final = 1.959963984540054  # the two-sided 95% point of the normal distribution


def wilson(successes: int, trials: int) -> tuple[float, float] | None:
    """The interval of ``successes`` in ``trials``; ``None`` for no trials."""
    if trials == 0:
        return None
    rate, spread = successes / trials, _Z * _Z / trials
    centre = (rate + spread / 2) / (1 + spread)
    half = _Z * sqrt(rate * (1 - rate) / trials + spread / (4 * trials)) / (1 + spread)
    return max(0.0, centre - half), min(1.0, centre + half)
