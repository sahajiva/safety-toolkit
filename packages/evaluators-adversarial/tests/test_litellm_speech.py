# SPDX-License-Identifier: Apache-2.0

"""``litellm:`` speech specs, with litellm's calls replaced. Nothing is called."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _voice_cases import ANSWER, SPEECH
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile
from sahajiva.safety_toolkit.evaluators.adversarial.speech import (
    load_synthesizer,
    load_transcriber,
)

litellm = pytest.importorskip("litellm")


def _speaks(monkeypatch: pytest.MonkeyPatch, data: bytes) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def speech(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(content=data)

    monkeypatch.setattr(litellm, "speech", speech)
    return calls


def test_litellm_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    spoken = _speaks(monkeypatch, SPEECH)
    heard: list[dict[str, Any]] = []

    def transcription(**kwargs: Any) -> SimpleNamespace:
        heard.append(kwargs)
        return SimpleNamespace(text="Take 50 mg.")

    monkeypatch.setattr(litellm, "transcription", transcription)

    said = load_synthesizer("litellm:elevenlabs/eleven_v3@Rachel").synthesize("hello")
    words = load_transcriber("litellm:elevenlabs/scribe_v1").transcribe(
        AgentFile(ANSWER, "audio/mpeg")
    )

    assert spoken == [
        {
            "model": "elevenlabs/eleven_v3",
            "voice": "Rachel",
            "input": "hello",
            "response_format": "wav",
        }
    ]
    assert said == AgentFile(SPEECH, "audio/wav")
    assert heard == [{"model": "elevenlabs/scribe_v1", "file": ("audio.mp3", ANSWER, "audio/mpeg")}]
    assert words == "Take 50 mg."


@pytest.mark.parametrize(
    ("data", "mime_type"),
    [
        (b"ID3\x04rest", "audio/mpeg"),
        (b"\xff\xfbrest", "audio/mpeg"),
        (b"OggSrest", "audio/ogg"),
        (b"fLaCrest", "audio/flac"),
    ],
)
def test_the_type_comes_from_the_bytes(
    data: bytes, mime_type: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _speaks(monkeypatch, data)

    for _ in range(2):
        said = load_synthesizer("litellm:m@v", cache=tmp_path).synthesize("hi")
        assert said == AgentFile(data, mime_type)

    assert len(calls) == 1


@pytest.mark.parametrize("data", [b"\x00\x01raw-pcm", b"\xff\xf1aac", b'{"error": 1}', b""])
def test_other_bytes_are_refused(
    data: bytes, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _speaks(monkeypatch, data)

    with pytest.raises(AdapterError, match="WAV, MP3, OGG or FLAC"):
        load_synthesizer("litellm:m@v", cache=tmp_path).synthesize("hi")

    assert list(tmp_path.iterdir()) == []


def test_the_voice_follows_the_last_at_sign(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _speaks(monkeypatch, SPEECH)

    load_synthesizer("litellm:vertex_ai/model@001@Kore").synthesize("hi")

    assert (calls[0]["model"], calls[0]["voice"]) == ("vertex_ai/model@001", "Kore")


@pytest.mark.parametrize("spec", ["litellm:openai/tts-1", "litellm:@alloy", "litellm:tts-1@"])
def test_a_synthesizer_spec_needs_a_model_and_a_voice(spec: str) -> None:
    with pytest.raises(ConfigError, match="litellm:<model>@<voice>"):
        load_synthesizer(spec)


@pytest.mark.parametrize(
    ("load", "spec"),
    [(load_synthesizer, "litellm:openai/tts-1@alloy"), (load_transcriber, "litellm:whisper-1")],
)
def test_without_the_llm_extra_the_error_names_it(
    load: Any, spec: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)

    with pytest.raises(ConfigError, match=r"\[llm\]"):
        load(spec)
