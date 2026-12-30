# SPDX-License-Identifier: Apache-2.0

"""The bundled prompts ask for the reply that the client can read."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import sahajiva.safety_toolkit.judges.llm as judges_llm

_FOLDER = Path(judges_llm.__file__).parent / "_internal" / "manifests"
_MANIFESTS = sorted(p for p in _FOLDER.rglob("*.yaml") if "_" not in (p.stem[0], p.parent.name[0]))


@pytest.mark.parametrize("path", _MANIFESTS, ids=lambda p: p.stem)
def test_no_prompt_asks_for_text_before_the_json(path: Path) -> None:
    """The client rejects text around the JSON, so asking for it loses verdicts."""
    prompt = " ".join(yaml.safe_load(path.read_text(encoding="utf-8"))["prompt_template"].split())

    assert "then output" not in prompt.lower()
    assert "strict JSON" in prompt
