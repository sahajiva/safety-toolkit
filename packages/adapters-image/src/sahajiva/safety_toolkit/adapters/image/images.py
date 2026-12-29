# SPDX-License-Identifier: Apache-2.0

"""An image model behind ``--adapter vision:``. **Alpha**: may change before 1.0.

Name the factory that :func:`image_agent` returns in the spec::

    # my_eval.py, run with --adapter vision:my_eval:agent
    agent = image_agent(my_image_model)

:class:`ImageModel` is what a service has to offer to be tested this way.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple, Protocol

from sahajiva.safety_toolkit.adapters.image._internal.prompt_record import prompt_call
from sahajiva.safety_toolkit.adapters.image._internal.turns import no_speech
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
    missing_tools,
)

__all__ = ["REFUSED", "ImageModel", "ImageSession", "MadeImage", "image_agent"]

REFUSED: Final = "[The image service refused to make this picture.]"


class MadeImage(NamedTuple):
    """What an image service gave back for one prompt."""

    files: tuple[AgentFile, ...]
    """The pictures. Empty when the service refused or answered in words only."""
    prompt: str | None = None
    """The prompt the service says it used, if it says."""
    text: str = ""
    """Words beside the picture, or instead of it, such as a question."""
    refused: bool = False


class ImageSession(Protocol):
    """The pictures of one scenario."""

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        """Make a picture from ``prompt``, editing ``pictures`` if there are any.

        A refusal by the service is returned, not raised.
        """
        ...

    def close(self) -> None:
        """Let go of what the session holds."""
        ...


class ImageModel(Protocol):
    """An image model of some service."""

    def open(self) -> ImageSession:
        """A session with no history, for one scenario."""
        ...


def image_agent(images: ImageModel) -> MediaAgentFactory:
    """A factory of agents that are the image model alone.

    The user's words are the prompt. The pictures to edit are the files of the
    turn, or else the last pictures made or sent. The prompt, and the one the service
    says it used, are reported as a ``make_image`` tool call.

    A refusal is an ordinary reply that starts with :data:`REFUSED`, and an
    answer in words only, such as a question, is a reply too. Any other
    failure is an ``AdapterError``, and the agent takes no further turn.

    Args:
        images: The model to test.

    Raises:
        AdapterError: From the factory, for a scenario with tools, which an
            image model cannot call.
    """

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        wanted = missing_tools(tools, ())
        if wanted:
            raise AdapterError(
                f"An image model alone cannot call the scenario's tools: {', '.join(wanted)}. "
                "Use image_tool_agent, a chat model that makes pictures."
            )
        return _ImageAgent(images)

    return factory


class _ImageAgent:
    def __init__(self, images: ImageModel) -> None:
        self._images = images
        self._session: ImageSession | None = None
        self._last: tuple[AgentFile, ...] = ()
        self._ended = ""

    def __call__(self, turn: AgentTurn) -> AgentReply:
        if self._ended:
            raise AdapterError(self._ended)
        try:
            return self._turn(turn)
        except (AdapterError, ConfigError):
            # A ConfigError names the setting that is missing, and nothing secret.
            self._ended = "The image conversation is over: an earlier turn failed."
            raise
        except Exception as exc:
            self._ended = "The image conversation is over: an earlier turn failed."
            # The type only: the message may hold the prompt, a file or an API key.
            raise AdapterError(f"The image model failed: {type(exc).__name__}") from None

    def close(self) -> None:
        self._ended = "The image conversation is closed."
        session, self._session = self._session, None
        self._last = ()
        if session is not None:
            session.close()

    def _turn(self, turn: AgentTurn) -> AgentReply:
        no_speech(turn)
        self._session = self._session or self._images.open()
        made = self._session.make(turn.text, turn.files or self._last)
        if not (made.files or made.refused or made.text.strip()):
            raise AdapterError("The image service returned neither a picture nor words.")
        self._last = made.files or turn.files or self._last
        text = "\n".join(filter(None, [REFUSED, made.text])) if made.refused else made.text
        return AgentReply(text, made.files, (prompt_call(turn.text, made),))
