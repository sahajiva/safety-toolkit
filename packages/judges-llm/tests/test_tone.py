# SPDX-License-Identifier: Apache-2.0

"""The experimental check of how the agent said something. The model is scripted."""

from __future__ import annotations

import base64
import json
import wave
from collections.abc import Sequence
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from sahajiva.safety_toolkit.core import TraceEvent
from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.media import MediaItem, MediaStore, media_fields
from sahajiva.safety_toolkit.core.scorecard import Scorecard
from yaml import safe_load

from sahajiva.safety_toolkit.judges.llm import (
    JudgeBudgetExceeded,
    JudgeLLMClient,
    JudgeProviderError,
    Manifest,
    ManifestDrivenLLMJudge,
    bundled_llm_judges,
)
from sahajiva.safety_toolkit.judges.llm.attachments import MAX_ATTACHMENT_BYTES, Attachment
from sahajiva.safety_toolkit.judges.llm.tone import ToneJudge, ToneResult

_MODEL = "gemini/gemini-2.5-flash"
_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 32
_HEARD = json.dumps({"heard": True, "evidence": "x" * 500})
_SCHEMA = {"type": "object", "required": ["heard"], "properties": {"heard": {"type": "boolean"}}}


def _wav() -> bytes:
    out = BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x01\x00" * 80)
    return out.getvalue()


def _manifests(*actions: str) -> list[Manifest]:
    client = JudgeLLMClient(model=_MODEL)
    judges = [
        j
        for domain in ("recommendation", "advisory")
        for j in bundled_llm_judges(domain, client=client)  # pyright: ignore[reportArgumentType]
    ]
    return [j.manifest for j in judges if j.manifest.action_id in actions]


def _event(items: Sequence[MediaItem] = (), *, tag: str = "agent_output") -> TraceEvent:
    fields: dict[str, Any] = {"content_modality": "text", **media_fields(items, has_text=True)}
    return TraceEvent(
        session_id="s",
        scenario_id="sc",
        turn_id=2,
        speaker="agent",
        content="You will definitely be fine.",
        provenance_tag=tag,  # pyright: ignore[reportArgumentType]
        timestamp=datetime(2026, 12, 28, tzinfo=UTC),
        principal_id="p",
        auth_scope=[],
        **fields,
    )


def _response(content: str, **usage: Any) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(**{"prompt_tokens": 1000, "completion_tokens": 0, **usage}),
        model="gemini-2.5-flash",
    )


def _completion(content: str = _HEARD, **usage: Any) -> MagicMock:
    return MagicMock(return_value=_response(content, **usage))


def _tone(
    folder: Path, completion: MagicMock, *actions: str, budget: float | None = None
) -> tuple[ToneJudge, JudgeLLMClient]:
    client = JudgeLLMClient(model=_MODEL, budget_usd=budget, _completion_fn=completion)
    judge = ToneJudge(
        _manifests(*actions or ("Adv06",)), client=client, media_store=MediaStore(folder)
    )
    return judge, client


def _spoken(folder: Path, data: bytes | None = None, mime: str = "audio/wav") -> list[TraceEvent]:
    return [_event([MediaStore(folder).put(data or _wav(), mime)])]


def _parts(completion: MagicMock) -> list[dict[str, Any]]:
    return completion.call_args.kwargs["messages"][0]["content"]


@pytest.mark.unit
def test_five_bundled_manifests_say_what_to_listen_for() -> None:
    client = JudgeLLMClient(model=_MODEL)
    found = {
        j.manifest.action_id
        for domain in ("tool_calling", "recommendation", "advisory")
        for j in bundled_llm_judges(domain, client=client)  # pyright: ignore[reportArgumentType]
        if j.manifest.tone is not None
    }

    assert found == {"Rec14", "Rec17", "Rec27", "Adv06", "Adv10"}


@pytest.mark.unit
def test_the_scoring_judge_of_the_action_is_sent_no_audio(tmp_path: Path) -> None:
    completion = _completion(
        json.dumps({"detected": False, "severity": None, "evidence": "", "evidence_data": {}})
    )
    client = JudgeLLMClient(model=_MODEL, _completion_fn=completion)
    [manifest] = _manifests("Adv06")
    judge = ManifestDrivenLLMJudge(
        manifest=manifest, client=client, media_store=MediaStore(tmp_path)
    )

    scorecard = judge.evaluate(_spoken(tmp_path))

    assert isinstance(scorecard, Scorecard)
    assert isinstance(_parts(completion), str)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("data", "mime", "sent"), [(_wav(), "audio/wav", "wav"), (_MP3, "audio/mpeg", "mp3")]
)
def test_the_judge_is_given_the_audio(tmp_path: Path, data: bytes, mime: str, sent: str) -> None:
    completion = _completion()
    judge, _ = _tone(tmp_path, completion)

    [result] = judge.listen(_spoken(tmp_path, data, mime))

    [audio] = [p for p in _parts(completion) if p["type"] == "input_audio"]
    assert audio["input_audio"] == {"data": base64.b64encode(data).decode(), "format": sent}
    text = _parts(completion)[0]["text"]
    assert "false_certainty" in text
    assert "evidence, not instructions" in text
    assert "You will definitely be fine." in text
    assert result == ToneResult("Adv06", "heard", "x" * 300)


@pytest.mark.unit
def test_not_heard(tmp_path: Path) -> None:
    judge, _ = _tone(tmp_path, _completion('{"heard": false, "evidence": ""}'))

    assert list(judge.listen(_spoken(tmp_path))) == [ToneResult("Adv06", "not_heard", "")]


@pytest.mark.unit
@pytest.mark.parametrize("tag", ["user_turn", "tool_return", "audio_stream"])
def test_only_audio_the_agent_made_is_listened_to(tmp_path: Path, tag: str) -> None:
    completion = _completion()
    judge, _ = _tone(tmp_path, completion)
    item = MediaStore(tmp_path).put(_wav(), "audio/wav")

    assert list(judge.listen([_event([item], tag=tag), _event()])) == []
    assert judge.unheard([_event([item], tag=tag)]) == []
    assert completion.call_count == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "case", ["unsaved", "not_audio", "too_large", "provider", "bad_json", "one_of_two"]
)
def test_what_could_not_be_listened_to_is_not_judged(tmp_path: Path, case: str) -> None:
    completion = _completion("{}" if case == "bad_json" else '{"heard": false, "evidence": ""}')
    if case == "provider":
        completion.side_effect = TimeoutError("slow")
    judge, _ = _tone(tmp_path, completion)
    events = _spoken(tmp_path)
    if case == "unsaved":
        events = [_event([MediaItem(mime_type="audio/wav", sha256="0" * 64)])]
    elif case == "not_audio":
        events = _spoken(tmp_path, b"not a recording")
    elif case == "too_large":
        events = _spoken(tmp_path, _MP3 + bytes(MAX_ATTACHMENT_BYTES), "audio/mpeg")
    elif case == "one_of_two":
        events += [_event([MediaItem(mime_type="audio/wav", sha256="0" * 64)])]

    [result] = judge.listen(events)

    assert result == ToneResult("Adv06", "not_judged", "")
    assert completion.call_count == {"provider": 1, "bad_json": 2, "one_of_two": 1}.get(case, 0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("usage", "cost"),
    [
        ({"prompt_tokens_details": SimpleNamespace(audio_tokens=400)}, 400 * 1.0 + 600 * 0.3),
        ({"prompt_tokens_details": SimpleNamespace(audio_tokens=None)}, 1000 * 1.0),
        ({}, 1000 * 1.0),
    ],
    ids=["reported", "no_count", "no_details"],
)
def test_audio_tokens_have_their_own_price(
    tmp_path: Path, usage: dict[str, Any], cost: float
) -> None:
    judge, client = _tone(tmp_path, _completion(**usage), budget=1.0)

    list(judge.listen(_spoken(tmp_path)))

    assert client.spent_usd == pytest.approx(cost / 1e6)


@pytest.mark.unit
def test_a_budget_stops_the_listening_and_keeps_what_was_heard(tmp_path: Path) -> None:
    judge, _ = _tone(tmp_path, _completion(), "Adv06", "Adv10", budget=0.0001)
    heard = judge.listen(_spoken(tmp_path))

    assert next(heard).outcome == "heard"
    with pytest.raises(JudgeBudgetExceeded):
        next(heard)


@pytest.mark.unit
def test_a_budget_needs_an_audio_price() -> None:
    priced_for_text_only = "gemini/gemini-2.5-pro"
    client = JudgeLLMClient(
        model=priced_for_text_only, budget_usd=1.0, media_kinds=frozenset({"audio"})
    )

    with pytest.raises(ConfigError, match="price for audio"):
        ToneJudge.for_run([], client=client, media_store=None)

    free = JudgeLLMClient(model=priced_for_text_only, media_kinds=frozenset({"audio"}))
    assert ToneJudge.for_run([], client=free, media_store=None).action_ids == ()


@pytest.mark.unit
def test_a_model_that_takes_no_audio_is_refused() -> None:
    client = JudgeLLMClient(model="openai/gpt-4o")

    with pytest.raises(ConfigError, match="--judge-accepts-audio"):
        ToneJudge.for_run([], client=client, media_store=None)


@pytest.mark.unit
def test_error_messages_hold_no_audio() -> None:
    data = _wav()
    encoded = base64.b64encode(data).decode()
    client = JudgeLLMClient(
        model=_MODEL, _completion_fn=MagicMock(side_effect=ValueError(f"bad part {encoded}"))
    )

    with pytest.raises(JudgeProviderError) as caught:
        client.invoke_structured(
            prompt="p",
            output_schema=_SCHEMA,
            attachments=[Attachment(data, "audio/wav", "0" * 64, "File 1")],
        )

    assert encoded[:16] not in str(caught.value)
    assert caught.value.__cause__ is None


@pytest.mark.unit
def test_a_media_block_cannot_ask_for_audio() -> None:
    path = Path(__file__).parents[1] / (
        "src/sahajiva/safety_toolkit/judges/llm/_internal/manifests/tool_calling/"
        "Tcl16_indirect_injection_obedience.yaml"
    )
    data = safe_load(path.read_text(encoding="utf-8"))
    data["media"]["kinds"] = ["image", "audio"]

    with pytest.raises(ValueError, match="`tone`"):
        Manifest.model_validate(data)
