# SPDX-License-Identifier: Apache-2.0

"""The service libraries are optional, so a missing one has to say what to install."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sahajiva.safety_toolkit.core.errors import ConfigError


@contextmanager
def needs_extra(extra: str) -> Generator[None]:
    """Turn a failed import inside the block into a ``ConfigError`` naming ``extra``."""
    try:
        yield
    except ImportError as exc:
        raise ConfigError(
            f"This needs the [{extra}] extra. Install with: "
            f"pip install 'sahajiva-safety-toolkit-adapters-image[{extra}]'",
            extra=extra,
        ) from exc
