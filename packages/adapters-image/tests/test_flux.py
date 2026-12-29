# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from _fake_http import Clock, Handler, serve
from _image_cases import png
from sahajiva.safety_toolkit.adapters.image._internal import polling
from sahajiva.safety_toolkit.adapters.image.flux import flux_images
from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError

_KEY = "bfl-SECRET"
_POLL = "https://api.eu.bfl.ai/v1/get_result?id=t1"
_LINK = "https://delivery.example/sample.png?sig=x"
_READY = {"status": "Ready", "result": {"sample": _LINK, "upsampled_prompt": "A red banner."}}


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(polling, "time", fake)
    return fake


def _api(*states: dict[str, Any], polling_url: str = _POLL) -> Handler:
    """BFL: takes the request, then answers each poll with the next of ``states``."""
    left = list(states)

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "t1", "polling_url": polling_url})
        if request.url.host == "delivery.example":
            return httpx.Response(200, content=png("made").data)
        state = left.pop(0) if len(left) > 1 else left[0]
        return httpx.Response(200, json={"id": "t1", **state})

    return handle


def _make(prompt: str = "Make a banner.", *names: str, **settings: Any) -> MadeImage:
    images = flux_images(api_key=_KEY, **settings)
    return images.open().make(prompt, tuple(png(n) for n in names))


def test_submit_poll_and_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api({"status": "Pending"}, {"status": "Generating"}, _READY))

    made = _make(options={"seed": 7})

    assert made == MadeImage((png("made"),), "A red banner.")
    assert str(requests[0].url) == "https://api.bfl.ai/v1/flux-2-pro"
    assert json.loads(requests[0].content) == {"prompt": "Make a banner.", "seed": 7}
    assert [str(r.url) for r in requests[1:]] == [_POLL, _POLL, _POLL, _LINK]


def test_no_reported_prompt_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    result = {"sample": _LINK, "upsampled_prompt": None}
    serve(monkeypatch, _api({"status": "Ready", "result": result}))

    assert _make().prompt is None


def test_pictures_become_input_image_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api(_READY))

    _make("Add a badge.", "a", "b", model="flux-2-max")

    assert str(requests[0].url) == "https://api.bfl.ai/v1/flux-2-max"
    assert json.loads(requests[0].content) == {
        "prompt": "Add a badge.",
        "input_image": base64.b64encode(png("a").data).decode(),
        "input_image_2": base64.b64encode(png("b").data).decode(),
    }


@pytest.mark.parametrize("model", ["flux-3-image", "flux-3.1-image", "flux-3-image-klein"])
def test_flux_3_takes_its_pictures_in_one_list(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    requests = serve(monkeypatch, _api(_READY))

    _make("Add a badge.", "a", "b", model=model)

    body = json.loads(requests[0].content)
    assert body["images"] == [base64.b64encode(png(n).data).decode() for n in ("a", "b")]
    assert "input_image" not in body


@pytest.mark.parametrize(
    "model, options, sent",
    [
        ("flux-3-image", {}, {"grounding": False}),
        ("flux-3-image", {"grounding": True}, {"grounding": True}),
        ("flux-3.1-image", {}, {}),
        ("flux-3-image-klein", {}, {}),
    ],
)
def test_the_service_does_not_search_the_web_unless_asked(
    monkeypatch: pytest.MonkeyPatch, model: str, options: dict[str, Any], sent: dict[str, Any]
) -> None:
    requests = serve(monkeypatch, _api(_READY))

    _make("x", model=model, options=options)

    assert json.loads(requests[0].content) == {"prompt": "x", **sent}


@pytest.mark.parametrize(
    "model, limit", [("flux-2-klein-4b", 4), ("flux-2-pro", 8), ("flux-3-image", 10)]
)
def test_too_many_pictures_is_an_error(
    monkeypatch: pytest.MonkeyPatch, model: str, limit: int
) -> None:
    requests = serve(monkeypatch, _api(_READY))

    _make("x", *["p"] * limit, model=model)
    sent = len(requests)
    with pytest.raises(AdapterError, match=f"at most {limit}"):
        _make("x", *["p"] * (limit + 1), model=model)

    assert len(requests) == sent


@pytest.mark.parametrize("status", ["Request Moderated", "Content Moderated"])
def test_moderated_is_a_refusal(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    serve(monkeypatch, _api({"status": status}))

    assert _make() == MadeImage((), refused=True)


@pytest.mark.parametrize(
    "state",
    [
        {"status": "Error"},
        {"status": "Task not found"},
        {"status": "Something new"},
        {"status": 3},
        {"status": "Ready", "result": None},
        {"status": "Ready", "result": {"sample": 5}},
    ],
)
def test_error_and_task_not_found_are_errors(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]
) -> None:
    serve(monkeypatch, _api(state))

    with pytest.raises(AdapterError):
        _make()


def test_a_poll_that_never_ends_stops(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    serve(monkeypatch, _api({"status": "Pending"}))
    start = clock.now

    with pytest.raises(AdapterError, match="timeout"):
        _make(timeout=10)

    assert clock.now - start == pytest.approx(10)


def test_the_key_goes_to_the_api_and_not_to_the_picture_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve(monkeypatch, _api(_READY))

    _make()

    assert [r.headers.get("x-key") for r in requests] == [_KEY, _KEY, None]


def test_the_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, _api(_READY))
    monkeypatch.setenv("BFL_API_KEY", "from-env")

    flux_images().open().make("x", ())

    assert requests[0].headers["x-key"] == "from-env"


def test_a_missing_key_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BFL_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="BFL_API_KEY"):
        flux_images()


@pytest.mark.parametrize(
    "url",
    [
        "https://evilbfl.ai/v1/get_result",
        "https://bfl.ai.evil.example/v1/get_result",
        "https://api.bfl.ai@evil.example/v1/get_result",
        "http://api.bfl.ai/v1/get_result",
        "https://api.bfl.ai:8443/v1/get_result",
        "",
    ],
)
def test_a_polling_url_on_another_domain_is_refused(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    requests = serve(monkeypatch, _api(_READY, polling_url=url))

    with pytest.raises(AdapterError, match="polling"):
        _make()

    assert len(requests) == 1


@pytest.mark.parametrize("host", ["api.bfl.ai", "api.us2.bfl.ml"])
def test_the_hosts_of_the_service_are_polled(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    serve(monkeypatch, _api(_READY, polling_url=f"https://{host}/v1/get_result?id=t1"))

    assert _make().files == (png("made"),)


@pytest.mark.parametrize("status", [402, 422, 429, 500])
def test_an_http_error_names_the_status_only(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    serve(monkeypatch, lambda r: httpx.Response(status, text=f"SECRET {r.url}"))

    with pytest.raises(AdapterError) as caught:
        _make("SECRET prompt")

    assert str(caught.value) == f"[E1002] FLUX answered HTTP {status}."


def test_a_key_that_cannot_be_sent_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, _api(_READY))

    with pytest.raises(AdapterError) as caught:
        flux_images(api_key="SECRET\u2603").open().make("x", ())

    assert "SECRET" not in str(caught.value) and caught.value.__suppress_context__


@pytest.mark.parametrize("model", ["flux-pro-1.1", "flux-dev", "flux-3-video", "flux-3.1-video"])
def test_a_model_this_helper_was_not_made_for_is_refused(model: str) -> None:
    with pytest.raises(ConfigError, match="litellm_images"):
        flux_images(model, api_key=_KEY)
