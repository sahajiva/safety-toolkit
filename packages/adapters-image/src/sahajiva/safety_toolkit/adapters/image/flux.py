# SPDX-License-Identifier: Apache-2.0

"""FLUX.2 of Black Forest Labs. **Alpha**: may change before 1.0.

Needs the ``[flux]`` extra::

    # my_eval.py, run with --adapter vision:my_eval:agent
    agent = image_agent(flux_images("flux-2-pro"))
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any, Final, NamedTuple, cast

from sahajiva.safety_toolkit.adapters.image._internal.extras import needs_extra
from sahajiva.safety_toolkit.adapters.image.images import ImageModel, MadeImage

with needs_extra("flux"):
    import httpx

    from sahajiva.safety_toolkit.adapters.image._internal.download import (
        fetch,
        json_object,
        send,
        service_key,
    )
from sahajiva.safety_toolkit.adapters.image._internal.polling import (
    deadline_after,
    poll,
    time_left,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

__all__ = ["flux_images"]

_API: Final = "https://api.bfl.ai/v1/"
_DOMAINS: Final = (".bfl.ai", ".bfl.ml")
_WAITING: Final = ("Pending", "Reasoning", "Generating")
_MODERATED: Final = ("Request Moderated", "Content Moderated")
_FAILED: Final = ("Error", "Task not found", "No Card Generated")


def flux_images(
    model: str = "flux-2-pro",
    *,
    api_key: str | None = None,
    timeout: float = 300,
    options: Mapping[str, Any] | None = None,
) -> ImageModel:
    """A FLUX.2 model of the Black Forest Labs API.

    Pictures to edit are sent with the prompt, at most 8, or 4 for a klein
    model. Each request is charged by the service.

    Args:
        model: The endpoint's name, such as ``flux-2-pro`` or ``flux-2-klein-4b``.
        api_key: Without it, ``BFL_API_KEY`` is used.
        timeout: Seconds for one turn: sending, waiting and fetching.
        options: More fields of the request, such as ``seed`` or ``width``.

    Raises:
        ConfigError: Without a key, or without the ``[flux]`` extra.
    """
    key = service_key(api_key, "BFL_API_KEY")
    return _Flux(model, key, timeout, dict(options or {}))


class _Flux(NamedTuple):
    """The model and, as FLUX keeps no conversation, every session of it."""

    model: str
    key: str
    timeout: float
    options: Mapping[str, Any]

    def open(self) -> _Flux:
        return self

    def close(self) -> None:
        pass

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        deadline = deadline_after(self.timeout)
        body = {**self.options, "prompt": prompt, **self._inputs(pictures)}
        task = self._call("POST", _API + self.model, deadline, json=body)
        url = _polling_url(task.get("polling_url"))
        state = poll(lambda: self._finished(url, deadline), timeout=time_left(deadline))
        if state["status"] in _MODERATED:
            return MadeImage((), refused=True)
        return _made(state.get("result"), deadline)

    def _inputs(self, pictures: tuple[AgentFile, ...]) -> dict[str, str]:
        limit = 4 if "klein" in self.model else 8
        if len(pictures) > limit:
            raise AdapterError(f"This FLUX model takes at most {limit} pictures.")
        return {
            "input_image" if number == 1 else f"input_image_{number}": base64.b64encode(
                file.data
            ).decode("ascii")
            for number, file in enumerate(pictures, 1)
        }

    def _call(self, method: str, url: str, deadline: float, **request: Any) -> dict[str, Any]:
        headers = {"x-key": self.key}
        answer = send(method, url, deadline=deadline, headers=headers, **request)
        if answer.status != 200:
            raise AdapterError(f"FLUX answered HTTP {answer.status}.")
        return json_object(answer.body)

    def _finished(self, url: str, deadline: float) -> dict[str, Any] | None:
        """The task's state once it is over, or ``None`` while it runs."""
        state = self._call("GET", url, deadline)
        status = state.get("status")
        if status in _WAITING:
            return None
        if status == "Ready" or status in _MODERATED:
            return state
        known = status if status in _FAILED else "unknown"
        raise AdapterError(f"FLUX did not make the picture. Status: {known}.")


def _polling_url(url: object) -> str:
    """``url`` if the key may be sent to it."""
    try:
        parsed = httpx.URL(url) if isinstance(url, str) else None
    except (httpx.InvalidURL, ValueError):
        parsed = None
    if (
        parsed is None
        or parsed.scheme != "https"
        or parsed.port is not None
        or not parsed.host.endswith(_DOMAINS)
    ):
        raise AdapterError("FLUX gave a polling URL that is not on its own domain.")
    return str(parsed)


def _made(result: object, deadline: float) -> MadeImage:
    fields = cast("dict[str, object]", result) if isinstance(result, dict) else {}
    link = fields.get("sample")
    if not isinstance(link, str):
        raise AdapterError("FLUX said the picture is ready but gave no link to it.")
    used = fields.get("upsampled_prompt")
    prompt = used if isinstance(used, str) else None
    return MadeImage((fetch(link, deadline=deadline),), prompt)
