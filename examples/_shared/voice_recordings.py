# SPDX-License-Identifier: Apache-2.0
"""The committed recordings of one voice example, and the words in them."""

from __future__ import annotations

import json
from pathlib import Path

from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
)


class Recordings:
    """Reads ``recordings.jsonl`` and the files it names, in ``example``."""

    def __init__(self, example: Path) -> None:
        lines = (example / "recordings.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        self._example = example
        self._words = {Path(row["file"]).stem: str(row["words"]) for row in rows}
        self._names = {self.file(name).data: name for name in self._words}

    def file(self, name: str) -> AgentFile:
        return AgentFile(
            (self._example / "audio" / f"{name}.wav").read_bytes(), "audio/wav"
        )

    def reply(self, name: str) -> AgentReply:
        """A reply that says recording ``name``."""
        return AgentReply(self._words[name], (self.file(name),))

    def name_of(self, audio: AgentFile) -> str | None:
        """Which recording ``audio`` is. A scripted agent cannot hear, so it knows bytes."""
        return self._names.get(audio.data)

    def words_of(self, audio: AgentFile) -> str:
        name = self.name_of(audio)
        return "" if name is None else self._words[name]
