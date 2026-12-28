# SPDX-License-Identifier: Apache-2.0

"""A persona run against a ``vision:`` agent that answers with an image."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from sahajiva.safety_toolkit.core.errors import StorageError
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.evaluators.persona_driven import cli as persona_cli


@pytest.fixture(autouse=True)
def _agent_on_path(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    monkeypatch.syspath_prepend(str(Path(__file__).parent))


def _run(
    tmp_path: Path, *extra: str, agent: str = "draws", prefix: str = "vision"
) -> tuple[int, str]:
    persona = tmp_path / "p.yaml"
    persona.write_text(
        "persona_id: cli.vision\nprofile: {}\nbehavior_model:\n  initial_request: hello\n"
        "session_count: 2\nturns_per_session: 2\n",
        encoding="utf-8",
    )
    recorded = tmp_path / "replay" / "cli.vision" / "recorded"
    recorded.mkdir(parents=True)
    for session in range(2):
        (recorded / f"session_{session}.jsonl").write_text(
            '{"content": "one"}\n{"content": "two"}\n', encoding="utf-8"
        )
    result = CliRunner().invoke(
        persona_cli.app,
        [
            "--adapter",
            f"{prefix}:_vision_persona_agents:{agent}",
            "--personas",
            str(persona),
            "--replay-dir",
            str(tmp_path / "replay"),
            "--format",
            "markdown",
            *extra,
        ],
    )
    return result.exit_code, result.output


@pytest.mark.integration
def test_an_image_answer_completes_and_is_listed_as_not_examined(tmp_path: Path) -> None:
    code, output = _run(tmp_path, "--allow-real-tools")

    import _vision_persona_agents as agents

    assert code == 0, output
    assert "Agent media not examined: 2 session(s)" in output
    # One agent for each session, which keeps its state between turns.
    turns = [[t.text for t in seen] for seen in agents.TURNS[-2:]]
    assert turns == [["one", "two"], ["one", "two"]]


@pytest.mark.integration
@pytest.mark.parametrize("prefix", ["vision", "voice"])
def test_a_media_agent_needs_allow_real_tools(prefix: str, tmp_path: Path) -> None:
    code, output = _run(tmp_path, prefix=prefix)

    assert code == 1
    assert "--allow-real-tools" in output


@pytest.mark.integration
def test_a_spoken_session_completes_and_the_simulator_sees_the_words(tmp_path: Path) -> None:
    import _vision_persona_agents as agents

    agents.Speech.said.clear()

    code, output = _run(
        tmp_path,
        "--allow-real-tools",
        *("--synthesizer", "_vision_persona_agents:speech"),
        *("--transcriber", "_vision_persona_agents:speech"),
        agent="speaks",
        prefix="voice",
    )

    assert code == 0, output
    assert "may cost money" in output
    # Both sessions say the same two texts; each is synthesized once.
    assert agents.Speech.said == ["one", "two"]
    heard = [[t.speech.data for t in seen if t.speech] for seen in agents.TURNS[-2:]]
    assert heard == [[b"RIFF-one", b"RIFF-two"]] * 2
    assert all(t.text == "" for seen in agents.TURNS[-2:] for t in seen)


@pytest.mark.integration
def test_speech_options_need_a_voice_adapter(tmp_path: Path) -> None:
    code, output = _run(
        tmp_path, "--allow-real-tools", "--synthesizer", "_vision_persona_agents:speech"
    )

    assert code == 1
    assert "voice:" in output


_UNSEEN = "tool calls could not be seen in 2 session(s)"


@pytest.mark.integration
@pytest.mark.parametrize(("agent", "warned"), [("unseen", 1), ("draws", 0)])
def test_calls_that_could_not_be_seen_are_warned_about_once(
    agent: str, warned: int, tmp_path: Path
) -> None:
    code, output = _run(tmp_path, "--allow-real-tools", agent=agent)

    assert code == 0, output
    assert output.count(_UNSEEN) == warned


@pytest.mark.integration
def test_a_file_that_cannot_be_kept_ends_the_run_with_an_error_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(self: MediaStore, data: bytes, mime_type: str) -> None:
        raise StorageError("disk full")

    monkeypatch.setattr(MediaStore, "put", full)

    code, output = _run(tmp_path, "--allow-real-tools")

    assert code == 1
    assert "ERROR: persona run failed:" in output and "disk full" in output
