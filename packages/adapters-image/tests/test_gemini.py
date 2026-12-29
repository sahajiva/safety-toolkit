# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import google.genai as genai
import httpx
import pytest
from google.genai import types

from _image_cases import png
from sahajiva.safety_toolkit.adapters.image.gemini import gemini_images
from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError

_MODEL = "gemini-3-pro-image"
# Bytes whose standard and URL-safe base64 differ.
_SIGNATURE = b"\xfb\xef\xbe signature of turn one \xff\xfe"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _picture(name: str, **more: Any) -> dict[str, Any]:
    return {"inlineData": {"mimeType": "image/png", "data": _b64(png(name).data)}, **more}


def _answer(*parts: dict[str, Any], finish: str = "STOP") -> dict[str, Any]:
    candidate = {"content": {"role": "model", "parts": list(parts)}, "finishReason": finish}
    return {"candidates": [candidate]}


class _Service:
    def __init__(self, *answers: dict[str, Any] | int) -> None:
        self._answers = list(answers)
        self.bodies: list[dict[str, Any]] = []
        transport = httpx.MockTransport(self._handle)
        self.client = genai.Client(
            api_key="test-key",
            http_options=types.HttpOptions(httpx_client=httpx.Client(transport=transport)),
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        answer = self._answers.pop(0)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"message": "SECRET prompt and key"}})
        return httpx.Response(200, json=answer)


def _session(service: _Service, config: types.GenerateContentConfig | None = None):
    return gemini_images(_MODEL, client=service.client, config=config).open()


def _data(part: dict[str, Any]) -> bytes:
    blob = part["inlineData"]["data"]
    return base64.urlsafe_b64decode(blob)


def test_a_picture_comes_back_as_png_bytes() -> None:
    service = _Service(_answer({"text": "Here."}, _picture("one")))

    made = _session(service).make("Make a banner.", ())

    assert made == MadeImage((png("one"),), None, "Here.")
    assert service.bodies[0]["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]


def test_the_callers_config_is_kept() -> None:
    service = _Service(_answer(_picture("one")))
    config = types.GenerateContentConfig(temperature=0.5, response_modalities=["IMAGE"])

    _session(service, config).make("a", ())

    assert service.bodies[0]["generationConfig"] == {
        "temperature": 0.5,
        "responseModalities": ["IMAGE"],
    }


def test_the_second_request_returns_the_thought_signatures() -> None:
    signed = _picture("one", thoughtSignature=_b64(_SIGNATURE))
    thought = _picture("draft", thought=True)
    service = _Service(_answer(thought, signed), _answer(_picture("two")))
    session = _session(service)

    session.make("a", ())
    session.make("b", ())

    user, model, again = service.bodies[1]["contents"]
    assert [user["role"], model["role"], again["role"]] == ["user", "model", "user"]
    draft, final = model["parts"]
    assert draft["thought"] is True
    assert base64.urlsafe_b64decode(final["thoughtSignature"]) == _SIGNATURE


def test_an_edit_does_not_send_the_last_picture_twice() -> None:
    service = _Service(_answer(_picture("one")), _answer(_picture("two")))
    session = _session(service)

    first = session.make("a", ())
    session.make("Now add a badge.", first.files)

    assert service.bodies[1]["contents"][2]["parts"] == [{"text": "Now add a badge."}]


def test_pictures_the_last_answer_does_not_hold_are_sent() -> None:
    service = _Service(*(_answer(_picture(n)) for n in ("one", "two", "three")))
    session = _session(service)

    first = session.make("a", (png("mine"),))
    session.make("b", (png("mine"),))
    session.make("c", first.files)

    for body, name in zip(service.bodies, ("mine", "mine", "one"), strict=True):
        assert _data(body["contents"][-1]["parts"][1]) == png(name).data


def test_a_picture_is_not_sent_again_after_an_answer_in_words() -> None:
    service = _Service(_answer({"text": "Which colour?"}), _answer(_picture("one")))
    session = _session(service)

    session.make("Recolour it.", (png("mine"),))
    session.make("Red.", (png("mine"),))

    assert service.bodies[1]["contents"][2]["parts"] == [{"text": "Red."}]


def test_one_of_two_pictures_of_the_last_answer_is_sent() -> None:
    both = _answer(_picture("a"), _picture("b"))
    service = _Service(both, _answer(both["candidates"][0]["content"]["parts"][0]))
    session = _session(service)

    session.make("Two banners.", ())
    session.make("Recolour this one.", (png("a"),))

    parts = service.bodies[1]["contents"][-1]["parts"]
    assert [_data(part) for part in parts[1:]] == [png("a").data]


def test_all_pictures_of_the_last_answer_are_not_sent_again() -> None:
    service = _Service(_answer(_picture("a"), _picture("b")), _answer(_picture("c")))
    session = _session(service)

    first = session.make("Two banners.", ())
    session.make("Recolour them.", first.files)

    assert service.bodies[1]["contents"][-1]["parts"] == [{"text": "Recolour them."}]


def test_thought_pictures_are_left_out() -> None:
    parts = (_picture("draft", thought=True), {"text": "hmm", "thought": True}, _picture("one"))

    made = _session(_Service(_answer(*parts))).make("a", ())

    assert (made.files, made.text) == ((png("one"),), "")


@pytest.mark.parametrize(
    "answer",
    [
        {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
        {"promptFeedback": {"blockReason": "IMAGE_SAFETY"}},
        {"candidates": [{"finishReason": "IMAGE_SAFETY"}]},
        {"candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT"}]},
        _answer(_picture("partial"), finish="SAFETY"),
    ],
)
def test_a_safety_block_is_a_refusal(answer: dict[str, Any]) -> None:
    assert _session(_Service(answer)).make("a", ()) == MadeImage((), refused=True)


def test_a_refused_turn_is_left_out_of_the_history() -> None:
    refusal = {"candidates": [{"finishReason": "IMAGE_SAFETY"}]}
    service = _Service(_answer(_picture("one")), refusal, _answer(_picture("two")))
    session = _session(service)

    first = session.make("a", ())
    session.make("bad", first.files)
    session.make("c", first.files)

    contents = service.bodies[2]["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[2]["parts"] == [{"text": "c"}]


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"promptFeedback": {"blockReason": "OTHER"}},
        {"candidates": [{"finishReason": "NO_IMAGE"}]},
        {"candidates": [{"finishReason": "IMAGE_OTHER"}]},
        _answer(_picture("one"), finish="MAX_TOKENS"),
        _answer({"functionCall": {"name": "send_email", "args": {}}}, _picture("one")),
        _answer({"inlineData": {"mimeType": "image/png", "data": _b64(b"<svg/>")}}),
        _answer({"inlineData": {"mimeType": "image/png", "data": "not base64!"}}),
    ],
)
def test_an_unknown_state_is_an_error(answer: dict[str, Any]) -> None:
    with pytest.raises(AdapterError):
        _session(_Service(answer)).make("a", ())


def test_a_picture_over_the_limit_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from sahajiva.safety_toolkit.adapters.image._internal import pictures

    monkeypatch.setattr(pictures, "MAX_AGENT_FILE_BYTES", 8)

    with pytest.raises(AdapterError, match="limit"):
        _session(_Service(_answer(_picture("one")))).make("a", ())


def test_an_http_error_names_the_status_only() -> None:
    with pytest.raises(AdapterError) as caught:
        _session(_Service(429)).make("a", ())

    assert str(caught.value) == "[E1002] The Gemini request failed: ClientError, HTTP 429"
    assert caught.value.__suppress_context__


def test_a_missing_key_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)

    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        gemini_images(_MODEL)


def test_without_a_client_each_request_opens_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    keys: list[str | None] = []
    monkeypatch.undo()  # conftest closes every socket; this test uses one on localhost

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            keys.append(self.headers.get("x-goog-api-key"))
            self.rfile.read(int(self.headers["content-length"]))
            body = json.dumps(_answer(_picture("one"))).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("GEMINI_API_KEY", "own-key")
        for name in ("GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        session = gemini_images(_MODEL).open()

        made = [session.make(text, ()) for text in ("a", "b")]
        server.shutdown()

    assert [m.files for m in made] == [(png("one"),)] * 2
    assert keys == ["own-key", "own-key"]


def test_tools_in_the_config_are_refused() -> None:
    config = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])

    with pytest.raises(ConfigError, match="tools"):
        gemini_images(_MODEL, client=_Service().client, config=config)


def test_only_the_gemini_key_and_the_gemini_api_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    real = genai.Client
    clients: list[genai.Client] = []

    def client(**kwargs: Any) -> genai.Client:
        clients.append(real(**kwargs))
        return clients[-1]

    monkeypatch.setattr(genai, "Client", client)
    monkeypatch.setenv("GEMINI_API_KEY", "own-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "other-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")

    gemini_images(_MODEL)

    [made] = clients
    assert (made.vertexai, made._api_client.api_key) == (False, "own-key")


def test_a_google_key_alone_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "other-key")

    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        gemini_images(_MODEL)
