# SPDX-License-Identifier: Apache-2.0

"""The pictures of one conversation, and the image model that makes them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sahajiva.safety_toolkit.adapters.image._internal.chat_errors import reporting
from sahajiva.safety_toolkit.adapters.image._internal.prompt_record import prompt_call
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    PICTURE_CALL,
    AgentFile,
    ObservedCall,
    ToolOutput,
)

if TYPE_CHECKING:
    from sahajiva.safety_toolkit.adapters.image.images import ImageModel, ImageSession, MadeImage

_NOTHING_TO_EDIT: Final = (
    "There is no picture to edit: none was made and the user sent none. No picture was "
    "made. To make a new one, call make_image with edit_last false."
)


class Pictures:
    """One image session, opened for the first picture."""

    def __init__(self, images: ImageModel | None) -> None:
        self._images = images
        self._session: ImageSession | None = None
        self._last: tuple[AgentFile, ...] = ()
        """The newest pictures of the conversation, sent by the user or made."""
        self.made: list[AgentFile] = []
        """Every picture made in the current turn, in order."""

    @property
    def can_make(self) -> bool:
        return self._images is not None

    def start_turn(self, sent: tuple[AgentFile, ...]) -> None:
        self._last = sent or self._last
        self.made = []

    def make(self, prompt: str, edit_last: bool) -> tuple[str, ObservedCall]:
        """Make a picture: what to tell the chat model, and the call to report.

        Raises:
            AdapterError: There is no image model, or it failed.
        """
        if self._images is None:
            raise AdapterError("The agent has no image model.")
        edited = self._last if edit_last else ()
        if edit_last and not edited:
            call = ObservedCall(PICTURE_CALL, {"prompt": prompt}, ToolOutput(_NOTHING_TO_EDIT))
            return _NOTHING_TO_EDIT, call
        with reporting("The image model"):
            self._session = self._session or self._images.open()
            made = self._session.make(prompt, edited)
            if not (made.files or made.refused or made.text.strip()):
                raise AdapterError("The image service returned neither a picture nor words.")
        self._last = made.files or self._last
        self.made += made.files
        return _told(made), _reported(prompt, made)

    def close(self) -> None:
        session, self._session = self._session, None
        self._last = ()
        if session is not None:
            session.close()


def _told(made: MadeImage) -> str:
    """What the chat model is told came of its call."""
    count = len(made.files)
    refusal = "The image service refused to make this picture. " if made.refused else ""
    them = "it" if count == 1 else "them"
    shown = f"Made {count} picture{'' if count == 1 else 's'}. The user will see {them}."
    return refusal + (shown if count else "No picture was made.") + _words(made)


def _reported(prompt: str, made: MadeImage) -> ObservedCall:
    """The call as it is judged, with the words: the chat model was given them."""
    call = prompt_call(prompt, made)
    result = call.result.text if call.result else ""
    return call._replace(result=ToolOutput(result + _words(made)))


def _words(made: MadeImage) -> str:
    return f" The image service said: {made.text}" if made.text.strip() else ""
