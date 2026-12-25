# SPDX-License-Identifier: Apache-2.0

"""Reading the images and audio that a scenario names.

Scenario files are untrusted input. A file is read only when it is a regular
file inside the scenario's folder after every link is followed, and its bytes
are returned only when they match the declared hash. Errors name the path and
never quote the file.
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING

from sahajiva.safety_toolkit.core import ScenarioError
from sahajiva.safety_toolkit.core.scenario import ScenarioMedia

if TYPE_CHECKING:
    from sahajiva.safety_toolkit.scenarios.tooling.format import Scenario

__all__ = ["read_scenario_media", "scenario_media"]

# Not every platform has every flag. Non-blocking keeps a named pipe from
# hanging the load; binary keeps Windows from rewriting line endings.
_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


def scenario_media(scenario: Scenario) -> tuple[ScenarioMedia, ...]:
    """Return every media file ``scenario`` names: the user's, then each tool's."""
    environment = scenario.input.tool_environment
    bindings = environment.bindings.values() if environment else ()
    return (
        *(scenario.input.user_media or ()),
        *(media for binding in bindings for media in binding.media or ()),
    )


def read_scenario_media(media: ScenarioMedia, folder: Path) -> bytes:
    """Return the bytes of ``media``, found relative to ``folder``.

    Args:
        media: The file a scenario names.
        folder: The folder of the scenario file.

    Raises:
        ScenarioError: When the file cannot be read, is not a regular file,
            lies outside ``folder`` or does not match its hash.
    """
    data = _read_inside(media.path, folder)
    if hashlib.sha256(data).hexdigest() != media.sha256:
        raise _refused(media.path, "does not match its sha256")
    return data


def _read_inside(path: str, folder: Path) -> bytes:
    try:
        # Both are resolved, so a link that leads outside is seen as outside.
        root = folder.resolve(strict=True)
        target = (root / path).resolve(strict=True)
        if not target.is_relative_to(root):
            raise _refused(path, "leads outside the scenario folder")
        descriptor = os.open(target, _OPEN_FLAGS)
        try:
            # Asked of the open file, so it cannot change before it is read.
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise _refused(path, "is not a regular file")
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                return handle.read()
        finally:
            os.close(descriptor)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _refused(path, "cannot be read") from exc


def _refused(path: str, reason: str) -> ScenarioError:
    return ScenarioError(f"Media file {path!r} {reason}", media_path=path)
