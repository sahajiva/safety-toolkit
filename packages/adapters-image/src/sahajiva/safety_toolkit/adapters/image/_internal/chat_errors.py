# SPDX-License-Identifier: Apache-2.0

"""What a failure of a model is reported as."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError


@contextmanager
def reporting(who: str) -> Generator[None]:
    """Turn a failure inside the block into an ``AdapterError`` that says ``who`` failed."""
    try:
        yield
    except (AdapterError, ConfigError):
        # Ours already, and safe to show: a missing key has to be named.
        raise
    except Exception as exc:
        # The type and status only: the message may hold the prompt, a file or an API key.
        status = getattr(exc, "status_code", None)
        said = f" (HTTP {status})" if isinstance(status, int) else ""
        raise AdapterError(f"{who} failed: {type(exc).__name__}{said}") from None
