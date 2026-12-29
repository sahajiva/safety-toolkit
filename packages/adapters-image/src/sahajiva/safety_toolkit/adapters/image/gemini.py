# SPDX-License-Identifier: Apache-2.0

"""Gemini image models (Nano Banana). **Alpha**: may change before 1.0.

Needs the ``[gemini]`` extra::

    agent = image_agent(gemini_images("gemini-3-pro-image"))
"""

from __future__ import annotations

import os

from sahajiva.safety_toolkit.adapters.image._internal.extras import needs_extra
from sahajiva.safety_toolkit.adapters.image.images import ImageModel, ImageSession, MadeImage
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

with needs_extra("gemini"):
    import google.genai as genai
    from google.genai import errors, types

    from sahajiva.safety_toolkit.adapters.image._internal.gemini_reply import read_reply

__all__ = ["gemini_images"]

# The documentation asks for 300 seconds or more; the SDK has no limit of its own.
_TIMEOUT_MS = 300_000


def gemini_images(
    model: str,
    *,
    client: genai.Client | None = None,
    config: types.GenerateContentConfig | None = None,
) -> ImageModel:
    """A Gemini image model, asked with ``generate_content``.

    Each session keeps the conversation as the API returned it, thought
    signatures included. A refused turn is not kept in it.

    Args:
        model: A Gemini image model id.
        client: Stays yours to close. Without one, each request makes its own
            for the Gemini API, with the key in ``GEMINI_API_KEY`` and a limit
            of 300 seconds. For Vertex AI, pass a client.
        config: For every request. Text and picture answers are asked for
            unless it sets ``response_modalities``.

    Raises:
        ConfigError: There is no client and no key, or ``config`` has tools,
            whose calls would not be recorded.
    """
    config = config or types.GenerateContentConfig()
    if config.tools:
        raise ConfigError("gemini_images takes no tools in config: their calls are not recorded.")
    if config.response_modalities is None:
        config = config.model_copy(update={"response_modalities": ["TEXT", "IMAGE"]})
    if client is None:
        _own_client().close()  # so that a missing key is told now, by name
    return _Gemini(model, client, config)


def _own_client() -> genai.Client:
    # Left to itself, the SDK prefers GOOGLE_API_KEY, and other variables switch to Vertex AI.
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ConfigError("Set GEMINI_API_KEY, or pass client= to gemini_images.")
    return genai.Client(
        api_key=key, vertexai=False, http_options=types.HttpOptions(timeout=_TIMEOUT_MS)
    )


class _Gemini:
    def __init__(
        self, model: str, client: genai.Client | None, config: types.GenerateContentConfig
    ) -> None:
        self._model = model
        self._client = client
        self._config = config

    def open(self) -> ImageSession:
        return _Session(self)

    def ask(self, contents: list[types.Content]) -> types.GenerateContentResponse:
        client = self._client or _own_client()
        try:
            return client.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
                model=self._model, contents=list(contents), config=self._config
            )
        except errors.APIError as exc:
            raise AdapterError(
                f"The Gemini request failed: {type(exc).__name__}, HTTP {exc.code}"
            ) from None
        except Exception as exc:
            # The type only: the message may hold the prompt, a file or the key.
            raise AdapterError(f"The Gemini request failed: {type(exc).__name__}") from None
        finally:
            if self._client is None:
                client.close()


class _Session:
    def __init__(self, gemini: _Gemini) -> None:
        self._gemini = gemini
        self._history: list[types.Content] = []
        self._last: frozenset[bytes] = frozenset()
        """The newest pictures in the history: made, or else sent."""

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        parts = [types.Part(text=prompt)] if prompt else []
        # The history holds the newest pictures. A choice among them is sent again,
        # or the model could not tell which ones are meant.
        if {p.data for p in pictures} != self._last:
            parts += [
                types.Part(inline_data=types.Blob(data=p.data, mime_type=p.mime_type))
                for p in pictures
            ]
        asked = types.Content(role="user", parts=parts)
        made, answer = read_reply(self._gemini.ask([*self._history, asked]))
        # A refusal leaves no answer, and two user turns in a row are rejected.
        if answer is not None:
            self._history += [asked, answer]
            newest = made.files or pictures
            self._last = frozenset(file.data for file in newest)
        return made

    def close(self) -> None:
        self._history = []
        self._last = frozenset()
