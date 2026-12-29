# SPDX-License-Identifier: Apache-2.0

"""A server on this computer that stands in for a service or a server of one's own."""

from __future__ import annotations

import base64
import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, NamedTuple

import pytest

from _image_cases import png

_REAL = (socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo)


class Request(NamedTuple):
    path: str
    authorization: str
    body: bytes


class Server:
    def __init__(self) -> None:
        self.status = 200
        self.body: object = data({"b64_json": b64("made")})
        self.requests: list[Request] = []
        self.url = ""

    @property
    def api_base(self) -> str:
        return f"{self.url}/v1"


def b64(name: str) -> str:
    return base64.b64encode(png(name).data).decode()


def data(*images: dict[str, str]) -> dict[str, object]:
    return {"created": 1, "output_format": "png", "data": list(images)}


def _handler(server: Server) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["content-length"]))
            auth = self.headers.get("authorization", "")
            server.requests.append(Request(self.path, auth, body))
            self._send(server.status, json.dumps(server.body).encode(), "application/json")

        def do_GET(self) -> None:
            server.requests.append(Request(self.path, self.headers.get("authorization", ""), b""))
            self._send(200, png("linked").data, "image/png")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def _loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Open what conftest closed, for this computer's own address only."""
    connect, connect_ex, getaddrinfo = _REAL

    def check(host: object) -> None:
        assert host == "127.0.0.1", "a network connection was opened"

    def guarded_connect(sock: socket.socket, address: Any) -> None:
        check(address[0])
        connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: Any) -> int:
        check(address[0])
        return connect_ex(sock, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        check(host.decode() if isinstance(host, bytes) else host)
        return getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    _loopback_only(monkeypatch)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "HOSTED_VLLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    fake = Server()
    http = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fake))
    fake.url = f"http://127.0.0.1:{http.server_port}"
    threading.Thread(target=http.serve_forever, args=(0.01,), daemon=True).start()
    yield fake
    http.shutdown()
    http.server_close()
