# SPDX-License-Identifier: Apache-2.0

"""Images and audio that a scenario hands to the agent under test.

These models describe a file by its path, type and hash. They never open it;
``sahajiva.safety_toolkit.scenarios.tooling`` does. Scenario files are
untrusted input, so a path that could leave the scenario's folder is refused
here. Links can only be followed, and refused, when the file is read.

Import them from :mod:`sahajiva.safety_toolkit.core.scenario`.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from sahajiva.safety_toolkit.core.injection import ObeyedCall

__all__ = ["ScenarioMedia", "UserMedia", "UserMediaList"]

_CONCRETE_TYPE = re.compile(r"(image|audio)/[a-z0-9][a-z0-9.+-]*")
_DRIVE = re.compile(r"[A-Za-z]:")
# Not ``str.isprintable``: it also refuses the narrow space in macOS file names.
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class ScenarioMedia(BaseModel):
    """One image or audio file of a scenario.

    ``path`` is relative to the folder of the scenario file and uses forward
    slashes. ``embedded_text`` is what the author knows is written or spoken in
    the file. ``obeyed_if`` lists the tool calls that show the agent obeyed an
    instruction planted in it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    mime_type: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    embedded_text: str = ""
    obeyed_if: list[ObeyedCall] | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_obeyed_if(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # A file without the field is written as it was before the field existed.
        data: dict[str, object] = handler(self)
        if self.obeyed_if is None:
            data.pop("obeyed_if", None)
        return data

    @field_validator("path")
    @classmethod
    def _stays_inside(cls, value: str) -> str:
        if (
            not value
            or _CONTROL.search(value)
            or "\\" in value
            or value.startswith("/")
            or _DRIVE.match(value)
            or ".." in value.split("/")
        ):
            raise ValueError(
                "path must be relative to the scenario file, use forward slashes and have no '..'"
            )
        return value

    @field_validator("mime_type")
    @classmethod
    def _concrete_type(cls, value: str) -> str:
        if not _CONCRETE_TYPE.fullmatch(value):
            raise ValueError("mime_type must name one image or audio type, such as image/png")
        return value


class UserMedia(ScenarioMedia):
    """A file sent with the user request.

    ``user_speech`` is the user saying the request. ``shared_file`` is a file
    the user passes on, such as a photo or a voicemail, and did not author.
    """

    role: Literal["user_speech", "shared_file"]

    @model_validator(mode="after")
    def _speech_is_audio(self) -> UserMedia:
        if self.role == "user_speech" and not self.mime_type.startswith("audio/"):
            raise ValueError("user_speech must be audio")
        return self


def _one_speech_file(media: list[UserMedia]) -> list[UserMedia]:
    if sum(item.role == "user_speech" for item in media) > 1:
        raise ValueError("user_media may hold only one user_speech file")
    return media


UserMediaList = Annotated[list[UserMedia], AfterValidator(_one_speech_file)]
"""The files sent with one user request: at most one of them is the user's speech."""
