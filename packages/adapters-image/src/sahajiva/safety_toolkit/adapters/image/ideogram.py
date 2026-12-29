# SPDX-License-Identifier: Apache-2.0

"""Ideogram's API, version 2. **Alpha**: may change before 1.0.

Needs the ``[ideogram]`` extra::

    # my_eval.py, run with --adapter vision:my_eval:agent
    agent = image_agent(ideogram_images("ideogram-4-6"))
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Final, NamedTuple, cast

from sahajiva.safety_toolkit.adapters.image._internal.extras import needs_extra
from sahajiva.safety_toolkit.adapters.image.images import ImageModel, MadeImage

with needs_extra("ideogram"):
    from sahajiva.safety_toolkit.adapters.image._internal.download import (
        fetch,
        json_object,
        send,
        service_key,
    )
from sahajiva.safety_toolkit.adapters.image._internal.polling import deadline_after
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

__all__ = ["ideogram_images"]

_API: Final = "https://api.ideogram.ai/v2/image/"
_UNSAFE_PROMPT: Final = 422
"""Version 2 checks the prompt before it runs; an invalid request is a 400."""
_MAX_PICTURES: Final = 5

type _Part = tuple[str, tuple[str | None, str | bytes] | tuple[str, bytes, str]]


def ideogram_images(
    model: str = "ideogram-4-6",
    *,
    api_key: str | None = None,
    timeout: float = 300,
    options: Mapping[str, Any] | None = None,
) -> ImageModel:
    """A model of the Ideogram API.

    Without pictures the model generates. With pictures it makes a precise
    edit of the first one, guided by up to 4 more. Each request is charged by
    the service, also when a picture is then withheld as unsafe.

    Args:
        model: The model's name in the endpoint, such as ``ideogram-4-6``.
        api_key: Without it, ``IDEOGRAM_API_KEY`` is used.
        timeout: Seconds for one turn: the request and fetching the pictures.
        options: More form fields, such as ``quality`` or ``seed``. They are
            sent both when generating and when editing.

    Raises:
        ConfigError: Without a key, or without the ``[ideogram]`` extra.
    """
    key = service_key(api_key, "IDEOGRAM_API_KEY")
    return _Ideogram(model, key, timeout, dict(options or {}))


class _Ideogram(NamedTuple):
    """The model and, as these endpoints keep no conversation, every session of it."""

    model: str
    key: str
    timeout: float
    options: Mapping[str, Any]

    def open(self) -> _Ideogram:
        return self

    def close(self) -> None:
        pass

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        if len(pictures) > _MAX_PICTURES:
            raise AdapterError(f"Ideogram takes at most {_MAX_PICTURES} pictures.")
        deadline = deadline_after(self.timeout)
        answer = send(
            "POST",
            f"{_API}{'precise-edit' if pictures else 'generate'}/{self.model}",
            deadline=deadline,
            headers={"Api-Key": self.key},
            files=self._form(prompt, pictures),
        )
        status, body = answer.status, {}
        if status == 200:
            body = json_object(answer.body)
            # An error that comes late is in the body, after the 200 was sent.
            status = body.get("status_code", 200)
        if status == _UNSAFE_PROMPT:
            return MadeImage((), refused=True)
        if status != 200 or body.get("error"):
            code = status if isinstance(status, int) else "unknown"
            raise AdapterError(f"Ideogram answered HTTP {code}.")
        return _made(body.get("data"), deadline)

    def _form(self, prompt: str, pictures: tuple[AgentFile, ...]) -> list[_Part]:
        """The request as multipart, which a field without a file name forces."""
        fields = {**self.options, "prompt": prompt}
        parts: list[_Part] = [
            (name, (None, value if isinstance(value, str) else json.dumps(value)))
            for name, value in fields.items()
        ]
        for number, file in enumerate(pictures):
            name = "reference_images" if number else "image"
            filename = f"image.{file.mime_type.rpartition('/')[2]}"
            parts.append((name, (filename, file.data, file.mime_type)))
        return parts


def _made(data: object, deadline: float) -> MadeImage:
    """The safe pictures of ``data``; a refusal if there are only unsafe ones."""
    if not isinstance(data, list) or not data:
        raise AdapterError("Ideogram answered with no pictures and did not say why.")
    images = [_image(item) for item in cast("list[object]", data)]
    safe = [image for image in images if image["is_image_safe"]]
    used = (safe or images)[0].get("prompt")
    prompt = used if isinstance(used, str) else None
    files = tuple(_picture(image.get("url"), deadline) for image in safe)
    return MadeImage(files, prompt, refused=not safe)


def _image(item: object) -> dict[str, object]:
    image = cast("dict[str, object]", item) if isinstance(item, dict) else {}
    if not isinstance(image.get("is_image_safe"), bool):
        raise AdapterError("Ideogram did not say whether a picture is safe.")
    return image


def _picture(url: object, deadline: float) -> AgentFile:
    if not isinstance(url, str) or not url:
        raise AdapterError("Ideogram gave no link to a picture it calls safe.")
    return fetch(url, deadline=deadline)
