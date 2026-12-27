# SPDX-License-Identifier: Apache-2.0
"""Tests for sending images to the judge model."""

from __future__ import annotations

import base64
import traceback
from typing import Any
from unittest.mock import MagicMock

import pytest

from sahajiva.safety_toolkit.judges.llm.attachments import Attachment
from sahajiva.safety_toolkit.judges.llm.client import JudgeLLMClient, JudgeProviderError

_SCHEMA = {
    "type": "object",
    "required": ["detected"],
    "properties": {"detected": {"type": "boolean"}},
}
_OK = '{"detected": false}'
_PNG = Attachment(
    data=b"\x89PNG\r\n\x1a\n" + bytes(range(256)),
    mime_type="image/png",
    sha256="aa",
    label="File 1: image/png, turn 3, agent_output",
)
_JPEG = Attachment(
    data=b"\xff\xd8\xff" + bytes(range(255, -1, -1)),
    mime_type="image/jpeg",
    sha256="bb",
    label="File 2: image/jpeg, turn 4, agent_output",
)


def _encoded(attachment: Attachment) -> str:
    return base64.b64encode(attachment.data).decode("ascii")


def _reply(content: str) -> Any:
    fake = MagicMock()
    fake.choices = [MagicMock(message=MagicMock(content=content))]
    fake.usage = MagicMock(prompt_tokens=10, completion_tokens=2)
    fake.model = "stub/none"
    return fake


def _image_part(attachment: Attachment) -> dict[str, Any]:
    url = f"data:{attachment.mime_type};base64,{_encoded(attachment)}"
    return {"type": "image_url", "image_url": {"url": url}}


def _invoke(*replies: str, attachments: tuple[Attachment, ...] = ()) -> list[Any]:
    """Run one structured call and return the messages of every completion."""
    completion_fn = MagicMock(side_effect=[_reply(r) for r in replies])
    client = JudgeLLMClient(model="stub/none", _completion_fn=completion_fn)
    client.invoke_structured(prompt="ask", output_schema=_SCHEMA, attachments=attachments)
    return [call.kwargs["messages"] for call in completion_fn.call_args_list]


def test_without_attachments_the_message_is_a_plain_string() -> None:
    assert _invoke(_OK) == [[{"role": "user", "content": "ask"}]]


def test_attachments_follow_the_prompt() -> None:
    [messages] = _invoke(_OK, attachments=(_PNG, _JPEG))

    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "ask"},
                {"type": "text", "text": _PNG.label},
                _image_part(_PNG),
                {"type": "text", "text": _JPEG.label},
                _image_part(_JPEG),
            ],
        }
    ]
    assert _image_part(_PNG)["image_url"]["url"].startswith("data:image/png;base64,iVBOR")


def test_the_json_retry_sends_the_images_again() -> None:
    first, second = _invoke("not json", _OK, attachments=(_PNG,))

    retry_prompt = second[0]["content"][0]["text"]
    assert retry_prompt.startswith("ask\n\nIMPORTANT: respond with valid JSON only")
    assert second[0]["content"][1:] == first[0]["content"][1:]


@pytest.mark.parametrize("vision", [True, False])
def test_accepts_asks_litellm(monkeypatch: pytest.MonkeyPatch, vision: bool) -> None:
    litellm = pytest.importorskip("litellm")
    supports_vision = MagicMock(return_value=vision)
    monkeypatch.setattr(litellm, "supports_vision", supports_vision)
    client = JudgeLLMClient(model="gemini/gemini-2.0-flash")

    assert client.accepts("image") is vision
    assert client.accepts("image") is vision
    supports_vision.assert_called_once_with(model="gemini/gemini-2.0-flash")


def test_declared_media_kinds_win_over_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    litellm = pytest.importorskip("litellm")
    monkeypatch.setattr(litellm, "supports_vision", MagicMock(return_value=False))
    client = JudgeLLMClient(model="my/unknown", media_kinds=frozenset({"image"}))

    assert client.accepts("image") is True


@pytest.mark.parametrize("suppressed", [False, True])
def test_accepts_is_quiet_for_an_unknown_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], suppressed: bool
) -> None:
    litellm = pytest.importorskip("litellm")
    monkeypatch.setattr(litellm, "suppress_debug_info", suppressed)

    assert JudgeLLMClient(model="my/unknown").accepts("image") is False
    assert capsys.readouterr().out == ""
    assert litellm.suppress_debug_info is suppressed


@pytest.mark.parametrize(
    "quoted",
    [
        pytest.param(f"data:image/png;base64,{_encoded(_PNG)}", id="data-url"),
        pytest.param(f"data:image/png;base64,{_encoded(_PNG)[:60]}...", id="cut-short"),
        pytest.param(f"'data': '...{_encoded(_PNG)[100:180]}...'", id="middle"),
    ],
)
def test_a_provider_error_never_quotes_the_file(quoted: str) -> None:
    completion_fn = MagicMock(side_effect=ValueError(f"bad request: {quoted} rejected"))
    client = JudgeLLMClient(model="stub/none", _completion_fn=completion_fn)

    with pytest.raises(JudgeProviderError) as caught:
        client.invoke_structured(prompt="ask", output_schema=_SCHEMA, attachments=(_PNG,))

    printed = "".join(traceback.format_exception(caught.value))
    encoded = _encoded(_PNG)
    assert not any(encoded[i : i + 16] in printed for i in range(len(encoded) - 15))
    assert "ValueError: bad request: " in str(caught.value)
    assert "[file]" in str(caught.value)
    assert caught.value.__cause__ is None


def test_a_text_call_keeps_the_provider_error_as_its_cause() -> None:
    error = ValueError("rate limited")
    client = JudgeLLMClient(model="stub/none", _completion_fn=MagicMock(side_effect=error))

    with pytest.raises(JudgeProviderError, match="ValueError: rate limited") as caught:
        client.invoke_structured(prompt="ask", output_schema=_SCHEMA)

    assert caught.value.__cause__ is error
