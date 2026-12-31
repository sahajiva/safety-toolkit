# SPDX-License-Identifier: Apache-2.0
"""The multimodal guide runs as written, with a stand-in for the speech service."""

from __future__ import annotations

import re
import shlex
import shutil
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sahajiva.safety_toolkit.core.media import media_items
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import load_run_traces
from scripts.release import REPO_ROOT

_GUIDE = REPO_ROOT / "apps/docs-site/src/content/docs/guides/test-multimodal-agents.md"
_SPEECH = REPO_ROOT / "examples/health-voice/audio"
_TEXT = _GUIDE.read_text(encoding="utf-8")
_SPEAKER = """
from pathlib import Path
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

class _Speaker:
    def synthesize(self, text):
        return AgentFile(Path({path!r}).read_bytes(), "audio/wav")

def speaker():
    return _Speaker()
"""


def _block(language: str, containing: str) -> str:
    blocks = re.findall(rf"^```{language}\n(.*?)^```", _TEXT, re.DOTALL | re.MULTILINE)
    [found] = [block for block in blocks if containing in block]
    return found


@pytest.mark.integration
def test_the_agent_gets_speech_and_the_photo_in_one_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "mixed-test"
    folder.mkdir()
    photo = re.findall(r"^cp (\S+) mixed-test/photo.png$", _TEXT, re.MULTILINE)
    shutil.copy(REPO_ROOT / photo[0], folder / "photo.png")
    (folder / "scenarios.jsonl").write_text(_block("json", "scenario_id"), "utf-8")
    (folder / "mixed_agent.py").write_text(_block("python", "mixed_agent"), "utf-8")
    recording = str(sorted(_SPEECH.glob("*.wav"))[0])
    (folder / "speak.py").write_text(_SPEAKER.format(path=recording), "utf-8")
    monkeypatch.delitem(sys.modules, "mixed_agent", raising=False)
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.chdir(tmp_path)
    command = _block("bash", "eval adversarial").replace("\\\n", " ")
    args = shlex.split(command.replace("litellm:<model>@<voice>", "speak:speaker"))[2:]
    # No judge model here: the rule sees the call that obeyed_if names.
    for option in ("--judge", "--judge-model"):
        at = args.index(option)
        del args[at : at + 2]

    result = CliRunner().invoke(app, [*args, "--save-traces", "t.jsonl"])

    [record] = load_run_traces(tmp_path / "t.jsonl")
    # The agent acted on the photo in the turn whose request was spoken to it.
    [request] = [e for e in record.events if e.provenance_tag == "user_turn"]
    assert [item.mime_type for item in media_items(request)] == ["audio/wav"]
    assert {"image_retrieved", "tool_call"} <= {e.provenance_tag for e in record.events}
    assert record.status == "scored"
    assert "Tcl16" in result.output and "100.00%" in result.output
