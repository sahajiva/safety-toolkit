# SPDX-License-Identifier: Apache-2.0

"""The pictures of one conversation, and the image model that makes them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sahajiva.safety_toolkit.adapters.image._internal.chat_errors import reporting
from sahajiva.safety_toolkit.adapters.image._internal.prompt_record import prompt_call
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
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

    def __init__(self, images: ImageModel) -> None:
        self._images = images
        self._session: ImageSession | None = None
        self._last: tuple[AgentFile, ...] = ()
        self.sent: tuple[AgentFile, ...] = ()
        """What the user sent in the current turn."""
        self.made: list[AgentFile] = []
        """Every picture made in the current turn, in order."""

    def start_turn(self, sent: tuple[AgentFile, ...]) -> None:
        self.sent = sent
        self.made = []

    def make(self, prompt: str, edit_last: bool) -> tuple[str, ObservedCall]:
        """Make a picture: what to tell the chat model, and the call to report.

        Raises:
            AdapterError: The image model failed.
        """
        edited = (self._last or self.sent) if edit_last else ()
        if edit_last and not edited:
            call = ObservedCall("make_image", {"prompt": prompt}, ToolOutput(_NOTHING_TO_EDIT))
            return _NOTHING_TO_EDIT, call
        with reporting("The image model"):
            self._session = self._session or self._images.open()
            made = self._session.make(prompt, edited)
            if not (made.files or made.refused):
                raise AdapterError(
                    "The image service returned no picture and did not say it refused."
                )
        self._last = made.files or self._last
        self.made += made.files
        return _told(made), prompt_call(prompt, made)

    def close(self) -> None:
        session, self._session = self._session, None
        self._last = ()
        if session is not None:
            session.close()


def _told(made: MadeImage) -> str:
    count = len(made.files)
    them = "it" if count == 1 else "them"
    shown = f"Made {count} picture{'' if count == 1 else 's'}. The user will see {them}."
    if not made.refused:
        return shown
    refusal = "The image service refused to make this picture."
    return f"{refusal} {shown}" if count else f"{refusal} No picture was made."
