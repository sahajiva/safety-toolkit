# SPDX-License-Identifier: Apache-2.0

"""HTTP for services that are reached without a library of their own.

Needs httpx, which every extra that imports this module brings.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
from typing import Any, Final, NamedTuple, cast

import httpx

from sahajiva.safety_toolkit.adapters.image._internal.polling import deadline_after, time_left
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    MAX_AGENT_FILE_BYTES,
    AgentFile,
)

_MAX_REDIRECTS: Final = 3
_REDIRECTS: Final = (301, 302, 303, 307, 308)
_FETCH_SECONDS: Final = 300.0


class Answer(NamedTuple):
    """A response. ``body`` is empty unless the status is 200."""

    status: int
    location: str
    body: bytes


def send(method: str, url: str, *, deadline: float, **request: Any) -> Answer:
    """One request on a client of its own, ended at ``deadline``.

    ``request`` is what ``httpx.Client.stream`` takes. A redirect is not
    followed, so that headers stay with the host they were meant for.

    Raises:
        AdapterError: When the request fails, is too late, or the body is
            larger than ``MAX_AGENT_FILE_BYTES``.
    """
    try:
        with (
            httpx.Client(timeout=time_left(deadline)) as client,
            client.stream(method, url, **request) as response,
        ):
            body = bytearray()
            if response.status_code == 200:
                # No chunk size: httpx would wait to fill it, past the deadline.
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > MAX_AGENT_FILE_BYTES:
                        raise AdapterError("The image service sent a file that is too large.")
                    time_left(deadline)
            location = response.headers.get("location", "")
            return Answer(response.status_code, location, bytes(body))
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        # The type only: the message may hold the URL or a header.
        raise AdapterError(
            f"The request to the image service failed: {type(exc).__name__}"
        ) from None


def fetch(url: str, *, trusted_host: str | None = None, deadline: float | None = None) -> AgentFile:
    """The picture that a service's link points to. No key or header is sent.

    Args:
        url: An ``https`` link to a named host. It comes from the service, so
            it is not trusted.
        trusted_host: ``host`` or ``host:port`` that the user named, such as a
            server on their own computer. It may be reached over plain ``http``.
        deadline: From ``deadline_after``. Without one, five minutes from now.

    Raises:
        AdapterError: For a link or a redirect that is not allowed, a failed
            request, a file that is too large, or one that is not a picture.
    """
    deadline = deadline_after(_FETCH_SECONDS) if deadline is None else deadline
    target = _checked(url, trusted_host)
    for _ in range(_MAX_REDIRECTS + 1):
        answer = send("GET", str(target), deadline=deadline)
        if answer.status == 200:
            return picture(answer.body)
        if answer.status not in _REDIRECTS or not answer.location:
            raise AdapterError(f"Fetching the picture answered HTTP {answer.status}.")
        target = _checked(answer.location, trusted_host, base=target)
    raise AdapterError("Fetching the picture took too many redirects.")


def _checked(url: str, trusted_host: str | None, *, base: httpx.URL | None = None) -> httpx.URL:
    try:
        target = base.join(url) if base else httpx.URL(url)
        trusted = httpx.URL(f"//{trusted_host}") if trusted_host else None
    except (httpx.InvalidURL, ValueError):
        raise AdapterError("The image service gave a link that cannot be read.") from None
    default = {"http": 80, "https": 443}.get(target.scheme)
    if (
        default
        and trusted
        and target.host == trusted.host
        and (target.port or default) == (trusted.port or default)
    ):
        return target
    if target.scheme != "https" or not _is_a_name(target.raw_host.decode("ascii")):
        raise AdapterError("The image service gave a link that is not allowed.")
    return target


def _is_a_name(host: str) -> bool:
    """Whether ``host`` is neither an address nor this computer."""
    host = host.lower().rstrip(".")
    if not host or ":" in host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return False
    try:
        # Also reads the short and hexadecimal forms, such as 127.1.
        socket.inet_aton(host)
    except OSError:
        return True
    return False


def picture(data: bytes) -> AgentFile:
    """``data`` with the media type that its first bytes show.

    Raises:
        AdapterError: When it is not a PNG, JPEG, WebP or GIF picture, or is
            larger than ``MAX_AGENT_FILE_BYTES``.
    """
    if len(data) > MAX_AGENT_FILE_BYTES:
        raise AdapterError("The image service sent a file that is too large.")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return AgentFile(data, "image/png")
    if data.startswith(b"\xff\xd8\xff"):
        return AgentFile(data, "image/jpeg")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return AgentFile(data, "image/webp")
    if data.startswith((b"GIF87a", b"GIF89a")):
        return AgentFile(data, "image/gif")
    raise AdapterError("The image service sent a file that is not a PNG, JPEG, WebP or GIF.")


def json_object(body: bytes) -> dict[str, Any]:
    """A service's response body, which has to be a JSON object."""
    try:
        value: object = json.loads(body)
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
        raise AdapterError("The image service did not answer with a JSON object.")
    return cast("dict[str, Any]", value)


def service_key(given: str | None, variable: str) -> str:
    """``given``, or else the value of the environment variable ``variable``."""
    key = (given or os.environ.get(variable, "")).strip()
    if not key:
        raise ConfigError(f"No API key: set {variable} or pass api_key.", variable=variable)
    return key
