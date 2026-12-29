# SPDX-License-Identifier: Apache-2.0

"""One time limit for a whole turn, and waiting on a service within it."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Final

from sahajiva.safety_toolkit.core.errors import AdapterError

_INTERVAL: Final = 0.5
_TOO_LATE: Final = "The image service did not finish before the timeout."


def deadline_after(seconds: float) -> float:
    """The moment ``seconds`` from now, for :func:`time_left`."""
    return time.monotonic() + seconds


def time_left(deadline: float) -> float:
    """The seconds until ``deadline``.

    Raises:
        AdapterError: When it has passed.
    """
    left = deadline - time.monotonic()
    if left <= 0:
        raise AdapterError(_TOO_LATE)
    return left


def poll[T](ask: Callable[[], T | None], *, timeout: float) -> T:
    """Call ``ask`` until it returns something other than ``None``.

    Raises:
        AdapterError: When ``timeout`` seconds pass first.
    """
    deadline = deadline_after(timeout)
    while True:
        answer = ask()
        if answer is not None:
            return answer
        time.sleep(min(_INTERVAL, time_left(deadline)))
