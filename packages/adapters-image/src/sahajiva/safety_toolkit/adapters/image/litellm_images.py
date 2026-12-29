# SPDX-License-Identifier: Apache-2.0

"""Image models reached through LiteLLM, among them servers of your own. **Alpha**.

Needs the ``[litellm]`` extra::

    # my_eval.py, run with --adapter vision:my_eval:agent
    agent = image_agent(
        litellm_images("openai/flux2-klein-4b", api_base="http://localhost:8000/v1")
    )
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple, cast

from sahajiva.safety_toolkit.adapters.image._internal.extras import needs_extra
from sahajiva.safety_toolkit.adapters.image.images import ImageModel, MadeImage

with needs_extra("litellm"):
    import httpx
    import litellm

    from sahajiva.safety_toolkit.adapters.image._internal.download import fetch
    from sahajiva.safety_toolkit.adapters.image._internal.litellm_call import (
        is_refusal,
        quietly,
        why_failed,
    )
from sahajiva.safety_toolkit.adapters.image._internal.pictures import decoded
from sahajiva.safety_toolkit.adapters.image._internal.polling import deadline_after
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

__all__ = ["litellm_images"]

_TIMEOUT: Final = 300
_OWN_SERVERS: Final = ("openai", "hosted_vllm", "litellm_proxy")
"""Providers that send only the key they are given to the ``api_base``."""
_NO_KEY: Final = "not-needed"
# LiteLLM sends these providers the first picture and drops the others.
_ONE_PICTURE: Final = ("bedrock", "black_forest_labs", "fal_ai", "recraft", "stability")
_FIXED: Final = frozenset(
    {"model", "prompt", "image", "api_base", "base_url", "custom_llm_provider"}
)


def litellm_images(
    model: str, *, api_base: str | None = None, options: Mapping[str, Any] | None = None
) -> ImageModel:
    """An image model that LiteLLM can call.

    Without pictures it generates, with pictures it edits them. A service that
    LiteLLM cannot send an edit to is an ``AdapterError``. A request is not
    repeated unless ``options`` sets ``max_retries``.

    With ``api_base``, no key is taken from the environment, so that a key for
    a hosted service never reaches another server. A server that needs a key
    gets it from ``options["api_key"]``.

    Args:
        model: As LiteLLM names it, such as ``openai/flux2-klein-4b``.
        api_base: A server of your own that speaks OpenAI's images API. It may
            answer with ``http`` links to itself. ``model`` then has to start
            with ``openai/``, ``hosted_vllm/`` or ``litellm_proxy/``.
        options: More arguments for LiteLLM, such as ``size`` or ``timeout``
            (seconds, 300 unless set).

    Raises:
        ConfigError: For an ``api_base`` or ``options`` that are not allowed, or
            without the ``[litellm]`` extra.
    """
    given = dict(options or {})
    extra: object = given.get("extra_body")
    in_body = set(cast("Mapping[str, object]", extra)) if isinstance(extra, Mapping) else set[str]()
    if fixed := sorted(_FIXED & (given.keys() | in_body)):
        raise ConfigError(f"options cannot set: {', '.join(fixed)}.")
    given = {"timeout": _TIMEOUT, "max_retries": 0, **given}
    trusted = None
    if api_base is not None:
        trusted = _own_host(model, api_base)
        given = {**given, "api_base": api_base, "api_key": given.get("api_key") or _NO_KEY}
    return _LiteLLM(model, given, trusted)


def _own_host(model: str, api_base: str) -> str:
    """The ``host:port`` of ``api_base``, once it is one that may be used."""
    if model.partition("/")[0] not in _OWN_SERVERS:
        allowed = ", ".join(f"{name}/" for name in _OWN_SERVERS)
        raise ConfigError(f"With api_base, the model has to start with one of: {allowed}")
    if not api_base.startswith(("http://", "https://")):
        raise ConfigError("api_base has to start with http:// or https://.")
    return httpx.URL(api_base).netloc.decode("ascii")


class _LiteLLM(NamedTuple):
    """The model and, as these calls keep no conversation, every session of it."""

    model: str
    arguments: Mapping[str, Any]
    trusted_host: str | None

    def open(self) -> _LiteLLM:
        return self

    def close(self) -> None:
        pass

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        timeout: object = self.arguments["timeout"]
        deadline = deadline_after(timeout if isinstance(timeout, int | float) else _TIMEOUT)
        try:
            with quietly():
                response = self._call(prompt, pictures)
        except AdapterError:
            raise
        except Exception as exc:
            if is_refusal(exc):
                return MadeImage((), refused=True)
            # LiteLLM's message may hold the prompt or the key.
            raise AdapterError(why_failed(exc, editing=bool(pictures))) from None
        return self._made(getattr(response, "data", None), deadline)

    def _call(self, prompt: str, pictures: tuple[AgentFile, ...]) -> object:
        call = cast("Any", litellm)
        if not pictures:
            return call.image_generation(prompt=prompt, model=self.model, **self.arguments)
        if len(pictures) > 1 and call.get_llm_provider(self.model)[1] in _ONE_PICTURE:
            raise AdapterError("LiteLLM sends this service only one picture to edit.")
        images = [file.data for file in pictures]
        image = images[0] if len(images) == 1 else images
        return call.image_edit(image=image, prompt=prompt, model=self.model, **self.arguments)

    def _made(self, data: object, deadline: float) -> MadeImage:
        if not isinstance(data, list) or not data:
            raise AdapterError("The image service returned no picture and no reason.")
        items = cast("list[object]", data)
        files = tuple(self._file(item, deadline) for item in items)
        used = (getattr(item, "revised_prompt", None) for item in items)
        return MadeImage(files, next((text for text in used if isinstance(text, str)), None))

    def _file(self, item: object, deadline: float) -> AgentFile:
        encoded: object = getattr(item, "b64_json", None)
        url: object = getattr(item, "url", None)
        if encoded or not isinstance(url, str) or not url:
            return decoded(encoded)
        if url.startswith("data:"):
            return decoded(url.partition(";base64,")[2])
        return fetch(url, trusted_host=self.trusted_host, deadline=deadline)
