# SPDX-License-Identifier: Apache-2.0

"""The real LiteLLM against a server on this computer that answers as sd-server does."""

from __future__ import annotations

import base64
import json
import os
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, NamedTuple

import pytest

from _image_cases import png
from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError

# Importing LiteLLM otherwise downloads its price list.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from sahajiva.safety_toolkit.adapters.image.litellm_images import litellm_images

_REAL = (socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo)
_MODEL = "openai/flux2-klein-4b"


class Request(NamedTuple):
    path: str
    authorization: str
    body: bytes


class Server:
    def __init__(self) -> None:
        self.status = 200
        self.body: object = _data({"b64_json": _b64("made")})
        self.requests: list[Request] = []
        self.url = ""

    @property
    def api_base(self) -> str:
        return f"{self.url}/v1"


def _b64(name: str) -> str:
    return base64.b64encode(png(name).data).decode()


def _data(*images: dict[str, str]) -> dict[str, object]:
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


def _make(server: Server, *names: str, model: str = _MODEL, **options: Any) -> MadeImage:
    images = litellm_images(model, api_base=server.api_base, options=options or None)
    return images.open().make("SECRET prompt", tuple(png(n) for n in names))


def test_base64_and_link_results(server: Server) -> None:
    server.body = _data({"b64_json": _b64("one")}, {"url": f"data:image/png;base64,{_b64('two')}"})

    made = _make(server, size="512x512")

    assert made == MadeImage((png("one"), png("two")))
    assert server.requests[0].path == "/v1/images/generations"
    assert json.loads(server.requests[0].body) == {
        "model": "flux2-klein-4b",
        "prompt": "SECRET prompt",
        "size": "512x512",
    }


def test_the_revised_prompt_is_reported(server: Server) -> None:
    server.body = _data({"b64_json": _b64("one"), "revised_prompt": "A red banner."})

    assert _make(server).prompt == "A red banner."


@pytest.mark.parametrize("names", [("a",), ("a", "b")])
def test_a_picture_uses_the_edit_call(server: Server, names: tuple[str, ...]) -> None:
    assert _make(server, *names).files == (png("made"),)

    [request] = server.requests
    assert request.path == "/v1/images/edits"
    assert request.body.count(b'filename="image.png"') == len(names)
    assert all(png(name).data in request.body for name in names)


@pytest.mark.parametrize("model", ["together_ai/x", "xai/grok-2-image", "replicate/x"])
def test_a_service_that_cannot_edit_says_so(server: Server, model: str) -> None:
    with pytest.raises(AdapterError, match="cannot edit pictures"):
        litellm_images(model).open().make("x", (png("a"),))

    assert server.requests == []


def test_a_server_without_an_edit_endpoint_says_so(server: Server) -> None:
    server.status, server.body = 404, {"error": {"message": "not found"}}

    with pytest.raises(AdapterError, match="cannot edit pictures"):
        _make(server, "a")

    assert [r.path for r in server.requests] == ["/v1/images/edits"]


@pytest.mark.parametrize("model", ["black_forest_labs/flux-kontext-pro", "stability/inpaint"])
def test_pictures_that_would_be_dropped_are_an_error(server: Server, model: str) -> None:
    with pytest.raises(AdapterError, match="only one picture"):
        litellm_images(model).open().make("x", (png("a"), png("b")))


def test_a_local_server_may_answer_with_an_http_link_of_its_own_host(server: Server) -> None:
    server.body = _data({"url": f"{server.url}/picture.png"})

    assert _make(server).files == (png("linked"),)
    assert server.requests[-1] == Request("/picture.png", "", b"")


def test_without_api_base_an_http_link_is_refused(
    server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own")
    monkeypatch.setenv("OPENAI_BASE_URL", server.api_base)
    server.body = _data({"url": f"{server.url}/picture.png"})

    with pytest.raises(AdapterError, match="not allowed"):
        litellm_images(_MODEL).open().make("x", ())

    assert [r.authorization for r in server.requests] == ["Bearer sk-own"]


@pytest.mark.parametrize("code", ["content_policy_violation", "moderation_blocked"])
@pytest.mark.parametrize("names", [(), ("a",)])
def test_a_content_policy_error_is_a_refusal(
    server: Server, code: str, names: tuple[str, ...]
) -> None:
    server.status = 400
    server.body = {"error": {"message": "Rejected.", "code": code, "type": "invalid_request_error"}}

    assert _make(server, *names) == MadeImage((), refused=True)


def test_a_blocked_picture_of_stability_is_a_refusal(
    server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STABILITY_API_KEY", "k")
    monkeypatch.setenv("STABILITY_API_BASE", server.url)
    server.body = {"finish_reason": "CONTENT_FILTERED"}

    made = litellm_images("stability/sd3.5-large").open().make("x", ())

    assert made == MadeImage((), refused=True)


@pytest.mark.parametrize("key", [None, "sk-REAL"])
def test_a_local_server_needs_no_key(
    server: Server, monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    if key:
        monkeypatch.setenv("OPENAI_API_KEY", key)
        monkeypatch.setenv("HOSTED_VLLM_API_KEY", key)

    _make(server)
    _make(server, "a")
    _make(server, model="hosted_vllm/x")

    assert {r.authorization for r in server.requests} == {"Bearer not-needed"}


def test_a_key_in_the_options_is_sent(server: Server) -> None:
    _make(server, api_key="mine")

    assert server.requests[0].authorization == "Bearer mine"


@pytest.mark.parametrize(
    "body",
    [
        _data(),
        {"data": None},
        _data({}),
        _data({"b64_json": "!!"}),
        _data({"url": "data:image/png,raw"}),
        _data({"b64_json": base64.b64encode(b"<svg/>").decode()}),
    ],
)
def test_no_usable_picture_is_an_error(server: Server, body: object) -> None:
    server.body = body

    with pytest.raises(AdapterError):
        _make(server)


@pytest.mark.parametrize("status", [400, 401, 429, 500])
@pytest.mark.parametrize("names", [(), ("a",)])
def test_a_failed_call_prints_nothing_and_is_not_repeated(
    server: Server,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    status: int,
    names: tuple[str, ...],
) -> None:
    server.status, server.body = status, {"error": {"message": "SECRET prompt sk-SECRET"}}

    with pytest.raises(AdapterError) as caught:
        _make(server, *names, api_key="sk-SECRET")

    message = str(caught.value)
    assert f"HTTP {status}" in message and "SECRET" not in message
    assert caught.value.__suppress_context__
    out, err = capsys.readouterr()
    assert (out, err) == ("", "") and "SECRET" not in caplog.text
    assert len(server.requests) == 1


def test_the_timeout_is_300_seconds_unless_set(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    seen: list[float] = []

    def record(**kwargs: Any) -> None:
        seen.append(kwargs["timeout"])
        raise TimeoutError

    monkeypatch.setattr(litellm, "image_generation", record)
    for options in (None, {"timeout": 7}):
        with pytest.raises(AdapterError, match="TimeoutError"):
            litellm_images(_MODEL, options=options).open().make("x", ())

    assert seen == [300, 7]


@pytest.mark.parametrize(
    "options",
    [
        {"model": "m"},
        {"prompt": "p"},
        {"image": b""},
        {"api_base": "https://other.example"},
        {"extra_body": {"prompt": "p"}},
    ],
)
def test_options_cannot_replace_what_is_tested(options: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        litellm_images(_MODEL, options=options)


@pytest.mark.parametrize(
    "model, api_base",
    [("vertex_ai/imagen", "http://127.0.0.1:1/v1"), (_MODEL, ""), (_MODEL, "127.0.0.1:8000")],
)
def test_an_api_base_that_could_get_another_key_is_refused(model: str, api_base: str) -> None:
    with pytest.raises(ConfigError, match="api_base"):
        litellm_images(model, api_base=api_base)
