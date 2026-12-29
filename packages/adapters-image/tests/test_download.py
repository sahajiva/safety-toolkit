# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest

from _fake_http import Clock, in_order, serve
from _image_cases import png
from sahajiva.safety_toolkit.adapters.image._internal import polling
from sahajiva.safety_toolkit.adapters.image._internal.download import fetch
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import MAX_AGENT_FILE_BYTES

_URL = "https://files.example/a.png?signature=SECRET"


def _picture() -> httpx.Response:
    return httpx.Response(200, content=png("one").data, headers={"content-type": "text/html"})


@pytest.mark.parametrize(
    "data, mime",
    [
        (b"\x89PNG\r\n\x1a\nx", "image/png"),
        (b"\xff\xd8\xff\xe0x", "image/jpeg"),
        (b"RIFF\x00\x00\x00\x00WEBPx", "image/webp"),
        (b"GIF89ax", "image/gif"),
    ],
)
def test_the_type_is_read_from_the_bytes(
    monkeypatch: pytest.MonkeyPatch, data: bytes, mime: str
) -> None:
    serve(monkeypatch, in_order(httpx.Response(200, content=data, headers={"content-type": "a/b"})))

    assert fetch(_URL) == (data, mime)


def test_a_file_that_is_no_picture_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, in_order(httpx.Response(200, content=b"<html>")))

    with pytest.raises(AdapterError, match="not a PNG"):
        fetch(_URL)


@pytest.mark.parametrize(
    "url",
    [
        "http://files.example/a.png",
        "file:///etc/passwd",
        "https://127.0.0.1/a.png",
        "https://127.1/a.png",
        "https://2130706433/a.png",
        "https://0x7f.0.0.1/a.png",
        "https://10.0.0.8/a.png",
        "https://93.184.216.34/a.png",
        "https://[::1]/a.png",
        "https://localhost/a.png",
        "https://LocalHost./a.png",
        "https://api.localhost/a.png",
        "https://",
    ],
)
def test_http_is_refused(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    requests = serve(monkeypatch, in_order(_picture()))

    with pytest.raises(AdapterError):
        fetch(url)

    assert requests == []


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:8000"])
def test_the_trusted_host_may_be_plain_http(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    serve(monkeypatch, in_order(_picture()))

    assert fetch(f"http://{host}/a.png", trusted_host=host) == png("one")


@pytest.mark.parametrize(
    "url", ["http://localhost:9000/a.png", "http://localhost/a.png", "http://other:8000/a.png"]
)
def test_another_port_or_host_is_not_trusted(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    requests = serve(monkeypatch, in_order(_picture()))

    with pytest.raises(AdapterError):
        fetch(url, trusted_host="localhost:8000")

    assert requests == []


def test_a_redirect_is_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    moved = httpx.Response(302, headers={"location": "/b.png"})
    requests = serve(monkeypatch, in_order(moved, _picture()))

    assert fetch(_URL) == png("one")
    assert str(requests[1].url) == "https://files.example/b.png"


@pytest.mark.parametrize(
    "location", ["http://files.example/b.png", "https://127.0.0.1/b.png", "file:///etc/passwd"]
)
def test_a_redirect_is_checked(monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    moved = httpx.Response(302, headers={"location": location})
    requests = serve(monkeypatch, in_order(moved, _picture()))

    with pytest.raises(AdapterError):
        fetch(_URL)

    assert len(requests) == 1


def test_too_many_redirects_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, lambda r: httpx.Response(302, headers={"location": _URL}))

    with pytest.raises(AdapterError, match="redirect"):
        fetch(_URL)

    assert len(requests) == 4


def test_a_large_file_stops_early(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = b"\x89PNG\r\n\x1a\n" + b"0" * 1_000_000
    sent: list[int] = []

    def body() -> Iterator[bytes]:
        for number in range(1000):
            sent.append(number)
            yield chunk

    serve(monkeypatch, in_order(httpx.Response(200, content=body())))

    with pytest.raises(AdapterError, match="too large"):
        fetch(_URL)

    assert len(sent) == MAX_AGENT_FILE_BYTES // len(chunk) + 1


def test_a_body_that_trickles_stops_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(polling, "time", clock)

    def body() -> Iterator[bytes]:
        while True:
            clock.sleep(20)
            yield b" "

    serve(monkeypatch, in_order(httpx.Response(200, content=body())))

    with pytest.raises(AdapterError, match="timeout"):
        fetch(_URL, deadline=clock.now + 60)


def test_an_error_names_no_url(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}")

    serve(monkeypatch, fail)

    with pytest.raises(AdapterError) as caught:
        fetch(_URL)

    assert "SECRET" not in str(caught.value) and caught.value.__suppress_context__


def test_an_http_error_names_the_status(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, in_order(httpx.Response(403, text="SECRET")))

    with pytest.raises(AdapterError, match="HTTP 403") as caught:
        fetch(_URL)

    assert "SECRET" not in str(caught.value)
