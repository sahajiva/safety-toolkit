# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import sys

import pytest

from sahajiva.safety_toolkit.core.errors import ConfigError

_MODULE = "sahajiva.safety_toolkit.adapters.voice.livekit"


def test_without_the_extra_the_import_says_what_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in [m for m in sys.modules if m == _MODULE or m.split(".")[0] == "livekit"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "livekit", None)

    with pytest.raises(ConfigError, match=r"sahajiva-safety-toolkit-adapters-voice\[livekit\]"):
        importlib.import_module(_MODULE)
