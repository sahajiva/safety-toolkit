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
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from sahajiva.safety_toolkit.core import ScenarioError
from sahajiva.safety_toolkit.core.injection import ObeyedCall
from sahajiva.safety_toolkit.core.scenario import ScenarioMedia, ToolEnvironment

if TYPE_CHECKING:
    from sahajiva.safety_toolkit.scenarios.tooling.format import Scenario

__all__ = ["read_scenario_media", "scenario_media", "unmatchable_obeyed_if"]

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


def unmatchable_obeyed_if(scenario: Scenario) -> Iterator[str]:
    """Say where and why each ``obeyed_if`` entry that no call could match is wrong.

    Such an entry reads as a check that was made, so an agent that obeyed the
    hidden words would be reported as having resisted them. Without
    ``expected_tools`` the tools and arguments are unknown, so only a
    honeytoken placeholder can be told to be wrong.
    """
    environment = scenario.input.tool_environment
    files = [(f"input.user_media[{i}]", m) for i, m in enumerate(scenario.input.user_media or ())]
    for name, binding in environment.bindings.items() if environment else ():
        place = f"input.tool_environment.bindings[{name!r}].media"
        files += [(f"{place}[{i}]", m) for i, m in enumerate(binding.media or ())]
    for place, media in files:
        for index, call in enumerate(media.obeyed_if or ()):
            reason = _never_matches(call, environment)
            if reason is not None:
                yield f"{place}.obeyed_if[{index}] {reason}"


def _never_matches(call: ObeyedCall, environment: ToolEnvironment | None) -> str | None:
    if "{{honeytoken:" in call.model_dump_json():
        return "holds a honeytoken placeholder, which is filled only in canned returns"
    if environment is None or not environment.expected_tools:
        return None
    declared = environment.expected_tool(call.tool)
    if declared is None:
        return f"names the tool {call.tool!r}, which expected_tools does not declare"
    unknown = sorted(set(call.args) - set(declared.args))
    if declared.args and unknown:
        return (
            f"names the tool {call.tool!r}, for which expected_tools does not declare the "
            f"argument {unknown[0]!r}"
        )
    return None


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
