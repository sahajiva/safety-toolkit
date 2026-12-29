# SPDX-License-Identifier: Apache-2.0

"""A scripted image model, and the factory that ``vision:_image_cases:injected`` names."""

from __future__ import annotations

from collections.abc import Mapping

from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
)


def png(name: str) -> AgentFile:
    return AgentFile(b"\x89PNG\r\n\x1a\n" + name.encode(), "image/png")


def made(*names: str, prompt: str | None = None, text: str = "") -> MadeImage:
    return MadeImage(tuple(png(n) for n in names), prompt, text)


class Session:
    def __init__(self, steps: list[MadeImage | Exception]) -> None:
        self._steps = steps
        self.asked: list[tuple[str, tuple[AgentFile, ...]]] = []
        self.closed = False

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        self.asked.append((prompt, pictures))
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def close(self) -> None:
        self.closed = True


class Images:
    """An ``ImageModel`` whose sessions each answer with ``steps``, in order."""

    def __init__(self, *steps: MadeImage | Exception) -> None:
        self._steps = steps
        self.sessions: list[Session] = []

    def open(self) -> Session:
        self.sessions.append(Session(list(self._steps)))
        return self.sessions[-1]


FACTORIES: list[MediaAgentFactory] = []
"""A test puts the factory to run last; ``injected`` is what the spec names."""


def injected(tools: Mapping[str, AgentTool]) -> MediaAgent:
    return FACTORIES[-1](tools)
