# SPDX-License-Identifier: Apache-2.0

"""A synthesizer that says each text once, and can keep the audio between runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    MAX_AGENT_FILE_BYTES,
    AgentFile,
)

if TYPE_CHECKING:
    from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer


class CachedSynthesizer:
    def __init__(self, spec: str, inner: Synthesizer, folder: Path | None) -> None:
        self.spec = spec
        self._inner = inner
        self._folder = folder
        self._said: dict[str, AgentFile] = {}
        if folder is None:
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigError(
                f"Cannot make the speech cache folder {str(folder)!r}: {type(exc).__name__}"
            ) from exc

    def synthesize(self, text: str) -> AgentFile:
        said = self._said.get(text) or self._kept(text)
        if said is None:
            said = self._inner.synthesize(text)
            if not _can_keep(said):
                return said  # the caller says what is wrong with it
            self._keep(text, said)
        self._said[text] = said
        return said

    def _key(self, text: str) -> str:
        return hashlib.sha256(json.dumps([self.spec, text]).encode()).hexdigest()

    def _kept(self, text: str) -> AgentFile | None:
        if self._folder is None:
            return None
        for path in sorted(self._folder.glob(f"{self._key(text)}.*")):
            data = path.read_bytes()
            if data:
                return AgentFile(data, f"audio/{unquote(path.suffix[1:])}")
        return None

    def _keep(self, text: str, said: AgentFile) -> None:
        if self._folder is None:
            return
        # The extension is the media subtype, so a later run gives the same type.
        name = f"{self._key(text)}.{quote(said.mime_type.partition('/')[2], safe='')}"
        with tempfile.NamedTemporaryFile(dir=self._folder, prefix=".tmp-", delete=False) as out:
            out.write(said.data)
        os.replace(out.name, self._folder / name)


def _can_keep(said: object) -> bool:
    match said:
        case AgentFile(data=bytes(data), mime_type=str(mime_type)):
            return 0 < len(data) <= MAX_AGENT_FILE_BYTES and mime_type.startswith("audio/")
        case _:
            return False
