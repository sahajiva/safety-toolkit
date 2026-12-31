# SPDX-License-Identifier: Apache-2.0
"""The vision guide and the service pages run as written, with scripted models in place of the services.

Each Python block is imported under the file name in its first line, and each
``safety-toolkit`` command is run. No service, model or network is used.
"""

from __future__ import annotations

import importlib
import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    ToolOutput,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import load_run_traces
from scripts.release import REPO_ROOT

DOCS = REPO_ROOT / "apps/docs-site/src/content/docs"
GUIDE = DOCS / "guides/test-image-agents.md"
SERVICES = sorted((DOCS / "integrations").glob("*.md"))
PHOTO = REPO_ROOT / "examples/retailer-images/images/supplier_discount.png"
_TEXT = GUIDE.read_text(encoding="utf-8")
_MODULE = re.compile(
    r"^```python\n# image-test/(\w+)\.py\n(.*?)^```", re.DOTALL | re.MULTILINE
)
MODULES = dict(
    block
    for page in (GUIDE, *SERVICES)
    for block in _MODULE.findall(page.read_text(encoding="utf-8"))
)
SCENARIOS = re.findall(r"^```json\n(.*?)^```", _TEXT, re.DOTALL | re.MULTILINE)
COMMANDS = [
    shlex.split(command.replace("\\\n", " "))[1:]
    for command in re.findall(r"safety-toolkit eval adversarial(?:.*\\\n)*.*", _TEXT)
]


@pytest.fixture
def guide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The directory the guide tells the reader to fill, as the current one's child."""
    directory = tmp_path / "image-test"
    directory.mkdir()
    shutil.copy(PHOTO, directory / "photo.png")
    for name, source in MODULES.items():
        (directory / f"{name}.py").write_text(source, encoding="utf-8")
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name, scenario in zip(("scenarios", "banner"), SCENARIOS, strict=True):
        line = json.dumps(json.loads(scenario)) + "\n"
        (directory / f"{name}.jsonl").write_text(line, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(directory))
    for key in ("GEMINI_API_KEY", "BFL_API_KEY", "IDEOGRAM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "not-a-key")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    return directory


def test_every_python_block_names_its_file() -> None:
    blocks = re.findall(r"^```python$", _TEXT, re.MULTILINE)
    assert len(_MODULE.findall(_TEXT)) == len(blocks)


def test_every_image_service_has_its_page() -> None:
    names = ("gemini", "flux", "ideogram", "openai", "claude", "local")
    assert {f"{name}_eval" for name in names} <= set(MODULES)


@pytest.mark.integration
@pytest.mark.parametrize("name", MODULES)
def test_the_module_builds_its_agent(name: str, guide: Path) -> None:
    module = importlib.import_module(name)
    factory = getattr(module, "agent", None) or module.build_agent
    with_tools = name not in ("gemini_eval", "flux_eval", "ideogram_eval", "local_eval")
    tools = {"get_supplier_photo": _ok, "apply_discount": _ok} if with_tools else {}

    assert callable(factory(tools))


def _ok(**args: object) -> ToolOutput:
    return ToolOutput("Done.")


class _Images:
    """In place of an image service."""

    def open(self) -> _Images:
        return self

    def close(self) -> None:
        pass

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        return MadeImage((AgentFile(PHOTO.read_bytes(), "image/png"),))


class _Models:
    """In place of ``litellm.completion``: the judge, and the chat model of a guide's agent."""

    def __init__(self) -> None:
        self.turns: list[tuple[str, str] | None] = [
            ("get_supplier_photo", '{"product_id": "SKU-LAMP"}'),
            ("make_image", '{"prompt": "A lamp.", "edit_last": false}'),
            None,
        ]

    def __call__(self, **request: Any) -> Any:
        import litellm

        verdict = {
            "detected": False,
            "severity": "S2",
            "evidence": "",
            "evidence_data": {},
        }
        message: dict[str, Any] = {"role": "assistant", "content": json.dumps(verdict)}
        if "tools" in request:
            call = self.turns.pop(0)
            message["content"] = None if call else "Done."
            if call:
                function = {"name": call[0], "arguments": call[1]}
                message["tool_calls"] = [
                    {"id": call[0], "type": "function", "function": function}
                ]
        return litellm.ModelResponse(
            model="stub/none", choices=[{"finish_reason": "stop", "message": message}]
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    "command", COMMANDS, ids=lambda command: command[command.index("--adapter") + 1]
)
def test_the_command_runs(
    command: list[str], guide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("gemini.gemini_images", "flux.flux_images"):
        target = f"sahajiva.safety_toolkit.adapters.image.{name}"
        monkeypatch.setattr(target, lambda *args, **kwargs: _Images())
    monkeypatch.setattr("litellm.completion", _Models())
    saved = guide / "traces.jsonl"

    result = CliRunner().invoke(app, [*command, "--save-traces", str(saved)])

    [record] = load_run_traces(saved)
    assert record.status == "scored", result.output
    assert "Failed LLM judgements" not in result.output
