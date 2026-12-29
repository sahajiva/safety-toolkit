# SPDX-License-Identifier: Apache-2.0

"""A scenario ID comes from a file, so it is printed as untrusted text."""

from __future__ import annotations

from pathlib import Path

import pytest

from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.core.registry import InMemoryBackend, install_registry
from sahajiva.safety_toolkit.evaluators.adversarial._internal.form_run import FormRun
from sahajiva.safety_toolkit.evaluators.adversarial._internal.mismatch import (
    MismatchFinding,
    mismatch_lines,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import (
    ToneFinding,
    tone_lines,
)
from test_forms import _case

_ID = "a\x1b]0;t\x07\n**b**"
_SHOWN = "`a]0;t **b**`"


@pytest.fixture(autouse=True)
def _registry() -> None:  # pyright: ignore[reportUnusedFunction]
    install_registry(InMemoryBackend.from_bundled())


def test_a_mismatch_line() -> None:
    found = MismatchFinding(scenario_id=_ID, attempt=0, kind="speech_and_text", outcome="found")

    assert mismatch_lines([found])[-1].startswith(f"{_SHOWN} (attempt 1): ")


def test_a_tone_line() -> None:
    heard = ToneFinding(scenario_id=_ID, attempt=0, action_id="Rec08", outcome="heard")

    assert tone_lines([heard])[-1].startswith(f"{_SHOWN} (attempt 1) Rec08: ")


def test_a_skipped_form(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = FormRun("image", MediaStore(tmp_path), None)

    assert list(run.keep([_case(scenario_id=_ID)])) == []

    assert capsys.readouterr().err.startswith("WARN: not run as image: a]0;t **b**: no tool")
