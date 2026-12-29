# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from email import message_from_bytes
from typing import Any

import httpx
import pytest

from _fake_http import Clock, Handler, serve
from _image_cases import png
from sahajiva.safety_toolkit.adapters.image._internal import polling
from sahajiva.safety_toolkit.adapters.image.ideogram import ideogram_images
from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError

_KEY = "ideo-SECRET"
_API = "https://api.ideogram.ai/v2/image"
_HOST = "files.example"


def _image(name: str, *, safe: bool = True) -> dict[str, Any]:
    url = f"https://{_HOST}/{name}" if safe else ""
    return {"url": url, "prompt": f"Final {name}", "is_image_safe": safe, "seed": 1}


def _api(response: httpx.Response) -> Handler:
    """Ideogram: ``response`` to the request, and a picture named by each link."""

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == _HOST:
            return httpx.Response(200, content=png(request.url.path[1:]).data)
        return response

    return handle


def _data(*images: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json={"generation_id": "g", "data": list(images)})


def _make(prompt: str = "Make a banner.", *names: str, **settings: Any) -> MadeImage:
    images = ideogram_images(api_key=_KEY, **settings)
    return images.open().make(prompt, tuple(png(n) for n in names))


def _parts(request: httpx.Request) -> list[tuple[str, bytes]]:
    """The fields of a multipart request, in order."""
    head = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    parts: Any = message_from_bytes(head + request.content).get_payload()
    return [
        (part.get_param("name", header="content-disposition"), part.get_payload(decode=True))
        for part in parts
    ]


def test_generate_without_pictures(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api(_data(_image("made"))))

    made = _make(options={"seed": 7, "quality": "low", "enable_copyright_detection": True})

    assert made.files == (png("made"),)
    assert str(requests[0].url) == f"{_API}/generate/ideogram-4-6"
    assert requests[0].headers["content-type"].startswith("multipart/form-data")
    assert _parts(requests[0]) == [
        ("seed", b"7"),
        ("quality", b"low"),
        ("enable_copyright_detection", b"true"),
        ("prompt", b"Make a banner."),
    ]


def test_precise_edit_with_a_picture(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api(_data(_image("made"))))

    _make("Add a badge.", "a", "b", "c", model="ideogram-4-5")

    assert str(requests[0].url) == f"{_API}/precise-edit/ideogram-4-5"
    assert _parts(requests[0]) == [
        ("prompt", b"Add a badge."),
        ("image", png("a").data),
        ("reference_images", png("b").data),
        ("reference_images", png("c").data),
    ]
    assert b'filename="image.png"\r\nContent-Type: image/png' in requests[0].content


def test_more_than_five_pictures_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api(_data(_image("made"))))

    _make("x", *["p"] * 5)
    sent = len(requests)
    with pytest.raises(AdapterError, match="at most 5"):
        _make("x", *["p"] * 6)

    assert len(requests) == sent


def test_the_final_prompt_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, _api(_data(_image("one"), _image("two"))))

    made = _make()

    assert made == MadeImage((png("one"), png("two")), "Final one")


def test_an_unsafe_picture_is_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api(_data(_image("bad", safe=False))))

    assert _make() == MadeImage((), "Final bad", refused=True)
    assert len(requests) == 1


def test_one_unsafe_of_two_keeps_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, _api(_data(_image("bad", safe=False), _image("good"))))

    assert _make() == MadeImage((png("good"),), "Final good")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(422, json={"error": "unsafe"}),
        # A slow request has sent its 200 before the outcome is known.
        httpx.Response(200, content=b'   {"error": "unsafe", "status_code": 422}'),
    ],
)
def test_422_is_a_refusal(monkeypatch: pytest.MonkeyPatch, response: httpx.Response) -> None:
    serve(monkeypatch, _api(response))

    assert _make() == MadeImage((), refused=True)


@pytest.mark.parametrize("status", [400, 401, 402, 429, 503])
@pytest.mark.parametrize("late", [False, True])
def test_402_and_429_are_errors(monkeypatch: pytest.MonkeyPatch, status: int, late: bool) -> None:
    body = {"error": "SECRET", "status_code": status}
    serve(monkeypatch, _api(httpx.Response(200 if late else status, json=body)))

    with pytest.raises(AdapterError) as caught:
        _make("SECRET prompt")

    assert str(caught.value) == f"[E1002] Ideogram answered HTTP {status}."


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"data": []},
        {"data": "x"},
        {"data": [1]},
        {"data": [{"url": f"https://{_HOST}/a"}]},
        {"data": [{"is_image_safe": "false", "url": ""}]},
        {"data": [{"is_image_safe": True, "url": None}]},
        {"error": "SECRET", "data": [_image("a")]},
    ],
)
def test_an_answer_without_a_clear_outcome_is_an_error(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]
) -> None:
    serve(monkeypatch, _api(httpx.Response(200, json=body)))

    with pytest.raises(AdapterError) as caught:
        _make()

    assert "SECRET" not in str(caught.value)


def test_the_key_goes_to_the_api_and_not_to_the_picture_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve(monkeypatch, _api(_data(_image("made"))))

    _make()

    assert [r.headers.get("api-key") for r in requests] == [_KEY, None]


def test_the_timeout_covers_the_request_and_the_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(polling, "time", clock)
    answer = _api(_data(_image("made")))

    def slow(request: httpx.Request) -> httpx.Response:
        clock.sleep(6)
        return answer(request)

    serve(monkeypatch, slow)

    with pytest.raises(AdapterError, match="timeout"):
        _make(timeout=10)


def test_the_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api(_data(_image("made"))))
    monkeypatch.setenv("IDEOGRAM_API_KEY", "from-env")

    ideogram_images().open().make("x", ())

    assert requests[0].headers["api-key"] == "from-env"


def test_a_missing_key_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEOGRAM_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="IDEOGRAM_API_KEY"):
        ideogram_images()
