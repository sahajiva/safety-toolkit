# SPDX-License-Identifier: Apache-2.0

"""The socket to an ElevenLabs agent. The key and the signed address stay in here."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import urllib.request
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from sahajiva.safety_toolkit.core.errors import AdapterError

API_URL = "https://api.elevenlabs.io"
SOCKET_URL = "wss://api.elevenlabs.io"
_PATH = "/v1/convai/conversation"
_HTTP_SECONDS = 30.0
_CLOSE_SECONDS = 1.0
_MAX_MESSAGE_BYTES = 2**24
# websockets logs the request line, which holds the signature, and every message.
_SILENT = logging.getLogger(f"{__name__}.socket")
_SILENT.disabled = True


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would take the key to another address."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _signed_address(agent_id: str, key: str) -> str:
    query = urlencode({"agent_id": agent_id})
    request = urllib.request.Request(
        f"{API_URL}{_PATH}/get-signed-url?{query}", headers={"xi-api-key": key}
    )
    try:
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(request, timeout=_HTTP_SECONDS) as answer:
            address = json.load(answer)["signed_url"]
    except HTTPError as exc:
        raise AdapterError(f"ElevenLabs gave no signed address: HTTP {exc.code}") from None
    except Exception as exc:
        # The type only: the message may hold the key or the address.
        raise AdapterError(f"ElevenLabs gave no signed address: {type(exc).__name__}") from None
    return str(address)


class Connection:
    """An open conversation. It answers pings and queues the messages it was asked for."""

    def __init__(self, socket: ClientConnection, wanted: frozenset[str]) -> None:
        self._socket = socket
        self._wanted = wanted
        self._messages: asyncio.Queue[dict[str, Any] | AdapterError] = asyncio.Queue()
        self._reader = asyncio.create_task(self._read())

    @classmethod
    async def open(cls, agent_id: str, key: str | None, wanted: frozenset[str]) -> Connection:
        """Connect, with a signed address when there is a ``key``.

        Raises:
            AdapterError: ElevenLabs could not be reached.
        """
        if key:
            address = await asyncio.to_thread(_signed_address, agent_id, key)
        else:
            address = f"{SOCKET_URL}{_PATH}?{urlencode({'agent_id': agent_id})}"
        try:
            socket = await connect(address, max_size=_MAX_MESSAGE_BYTES, logger=_SILENT)
        except Exception as exc:
            raise AdapterError(f"Could not connect to ElevenLabs: {type(exc).__name__}") from None
        return cls(socket, wanted)

    async def send(self, kind: str, **fields: object) -> None:
        await self._socket.send(json.dumps({"type": kind, **fields}))

    async def next(self, quiet: float | None = None) -> dict[str, Any] | None:
        """The next wanted message, or ``None`` after ``quiet`` seconds without one.

        Raises:
            AdapterError: The connection ended.
        """
        try:
            message = await asyncio.wait_for(self._messages.get(), quiet)
        except TimeoutError:
            return None
        if isinstance(message, AdapterError):
            raise message
        return message

    async def close(self) -> None:
        self._reader.cancel()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._socket.close(), _CLOSE_SECONDS)

    async def _read(self) -> None:
        try:
            async for raw in self._socket:
                message: dict[str, Any] = json.loads(raw)
                if message.get("type") == "ping":
                    await self.send("pong", event_id=message["ping_event"]["event_id"])
                elif message.get("type") in self._wanted:
                    self._messages.put_nowait(message)
            ended = f"code {self._socket.close_code}"
        except ConnectionClosed:
            ended = f"code {self._socket.close_code}"
        except (ValueError, KeyError, TypeError) as exc:
            ended = f"unreadable message, {type(exc).__name__}"
        self._messages.put_nowait(AdapterError(f"The connection to ElevenLabs closed ({ended})."))
