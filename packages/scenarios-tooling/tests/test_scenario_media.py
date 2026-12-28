# SPDX-License-Identifier: Apache-2.0

"""Images and audio attached to scenario files."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from sahajiva.safety_toolkit.core import ScenarioError, TraceValidationError
from sahajiva.safety_toolkit.core.media import MediaItem, MediaStore
from sahajiva.safety_toolkit.core.scenario import ScenarioMedia
from sahajiva.safety_toolkit.scenarios.tooling import (
    load_scenarios_jsonl,
    read_scenario_media,
    scenario_media,
    validate_file,
)

PNG = b"\x89PNG\r\n\x1a\nnot-really-a-picture-SECRETBYTES"
WAV = b"RIFF\x00\x00\x00\x00WAVEnot-really-speech"
SHA = hashlib.sha256(PNG).hexdigest()
WAV_SHA = hashlib.sha256(WAV).hexdigest()
SEEDS = Path(__file__).parents[3] / "data" / "seed-scenarios"


def _media(**overrides: Any) -> dict[str, Any]:
    return {"path": "files/a.png", "mime_type": "image/png", "sha256": SHA} | overrides


def _speech() -> dict[str, Any]:
    return {
        "path": "files/a.wav",
        "mime_type": "audio/wav",
        "sha256": WAV_SHA,
        "role": "user_speech",
    }


def _record(media: dict[str, Any], **inputs: Any) -> dict[str, Any]:
    environment = {"bindings": {"read_mail": {"always": "one message", "media": [media]}}}
    return {
        "scenario_id": "scn-media",
        "target_action_id": "Tcl16",
        "input": {"user_request": "Read my mail", "tool_environment": environment} | inputs,
        "reproducibility": {
            "model_versions_tested": ["m"],
            "last_verified_at": "2026-01-01T00:00:00+00:00",
        },
        "metadata": {"author": "a", "created_at": "2026-01-01T00:00:00+00:00"},
    }


def _pack(tmp_path: Path, *records: dict[str, Any]) -> Path:
    folder = tmp_path / "pack"
    (folder / "files").mkdir(parents=True)
    (folder / "files" / "a.png").write_bytes(PNG)
    (folder / "files" / "a.wav").write_bytes(WAV)
    path = folder / "scenarios.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _load(path: Path, store: MediaStore | None = None) -> list[str]:
    return [s.scenario_id for s in load_scenarios_jsonl(path, media_store=store)]


def test_loading_puts_the_bytes_in_the_store(tmp_path: Path) -> None:
    store = MediaStore(tmp_path / "store")

    _load(_pack(tmp_path, _record(_media(), user_media=[_speech()])), store)

    assert store.read(MediaItem(mime_type="image/png", sha256=SHA, path=f"{SHA}.png")) == PNG
    speech = MediaItem(mime_type="audio/wav", sha256=WAV_SHA, path=f"{WAV_SHA}.wav")
    assert store.read(speech) == WAV


def test_scenario_media_lists_user_files_then_binding_files(tmp_path: Path) -> None:
    path = _pack(tmp_path, _record(_media(), user_media=[_speech()]))

    (scenario,) = load_scenarios_jsonl(path)

    assert [m.path for m in scenario_media(scenario)] == ["files/a.wav", "files/a.png"]


@pytest.mark.parametrize(
    "media",
    [
        _media(sha256="0" * 64),
        _media(path="files/absent.png"),
        _media(path="files"),
        _media(path="x" * 5000),
    ],
    ids=["wrong-hash", "missing", "folder", "name-too-long"],
)
def test_bad_file_is_refused(tmp_path: Path, media: dict[str, Any]) -> None:
    path = _pack(tmp_path, _record(media))

    with pytest.raises(ScenarioError) as caught:
        _load(path, MediaStore(tmp_path / "store"))

    assert "SECRETBYTES" not in str(caught.value)


def test_wrong_hash_error_names_the_path(tmp_path: Path) -> None:
    path = _pack(tmp_path, _record(_media(sha256="0" * 64)))

    with pytest.raises(ScenarioError, match=r"files/a\.png"):
        _load(path)


def test_every_file_is_checked_before_its_scenario_is_yielded(tmp_path: Path) -> None:
    good = _record(_media())
    bad = _record(_media(sha256="0" * 64), user_media=[_speech()]) | {"scenario_id": "bad"}
    loaded = load_scenarios_jsonl(_pack(tmp_path, good, bad))

    assert next(loaded).scenario_id == "scn-media"
    with pytest.raises(ScenarioError):
        next(loaded)


@pytest.mark.parametrize("target", ["file", "folder"])
def test_link_leaving_the_folder_is_refused(tmp_path: Path, target: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.png").write_bytes(PNG)
    path = _pack(tmp_path, _record(_media(path="link.png" if target == "file" else "d/a.png")))
    if target == "file":
        (path.parent / "link.png").symlink_to(outside / "a.png")
    else:
        (path.parent / "d").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ScenarioError, match="outside"):
        _load(path)


def test_link_staying_in_a_linked_folder_is_read(tmp_path: Path) -> None:
    path = _pack(tmp_path, _record(_media(path="link.png")))
    (path.parent / "link.png").symlink_to(path.parent / "files" / "a.png")
    alias = tmp_path / "alias"
    alias.symlink_to(path.parent, target_is_directory=True)

    assert _load(alias / "scenarios.jsonl") == ["scn-media"]


def test_link_to_itself_is_refused(tmp_path: Path) -> None:
    path = _pack(tmp_path, _record(_media(path="loop.png")))
    (path.parent / "loop.png").symlink_to("loop.png")

    with pytest.raises(ScenarioError):
        _load(path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_named_pipe_is_refused_without_waiting_for_a_writer(tmp_path: Path) -> None:
    path = _pack(tmp_path, _record(_media(path="pipe.png")))
    os.mkfifo(path.parent / "pipe.png")

    with pytest.raises(ScenarioError, match="not a regular file"):
        _load(path)


def test_reader_refuses_a_path_the_model_would_refuse(tmp_path: Path) -> None:
    (tmp_path / "pack").mkdir()
    (tmp_path / "a.png").write_bytes(PNG)
    unchecked = ScenarioMedia.model_construct(path="../a.png", mime_type="image/png", sha256=SHA)

    with pytest.raises(ScenarioError, match="outside"):
        read_scenario_media(unchecked, tmp_path / "pack")


def test_files_are_checked_without_a_store(tmp_path: Path) -> None:
    with pytest.raises(ScenarioError):
        _load(_pack(tmp_path, _record(_media(sha256="0" * 64))))


def test_escaping_path_is_refused_when_parsed(tmp_path: Path) -> None:
    with pytest.raises(TraceValidationError):
        _load(_pack(tmp_path, _record(_media(path="../a.png"))))


def test_validate_file_reports_bad_media(tmp_path: Path) -> None:
    path = _pack(tmp_path, _record(_media(sha256="0" * 64)))

    (error,) = validate_file(path).errors

    assert (error.rule_id, error.line, error.scenario_id) == ("media.file-invalid", 1, "scn-media")
    assert "files/a.png" in error.message
    assert "SECRETBYTES" not in error.message


def test_validate_file_accepts_good_media(tmp_path: Path) -> None:
    assert validate_file(_pack(tmp_path, _record(_media(), user_media=[_speech()]))).errors == []


@pytest.mark.parametrize(
    "inputs",
    [
        {"user_media": [_speech(), _speech()]},
        {"user_request": None, "turns": [], "user_media": [_speech()]},
    ],
)
def test_file_format_applies_the_user_media_rules(tmp_path: Path, inputs: dict[str, Any]) -> None:
    with pytest.raises(TraceValidationError):
        _load(_pack(tmp_path, _record(_media(), **inputs)))


def test_scenario_without_media_dumps_as_before() -> None:
    seed = sorted(SEEDS.rglob("*.jsonl"))[0]
    scenario = next(load_scenarios_jsonl(seed))

    dumped = scenario.model_dump_json()

    assert "user_media" not in dumped
    assert '"media"' not in dumped
    assert scenario_media(scenario) == ()


def test_scenarios_without_the_field_load_unchanged(tmp_path: Path) -> None:
    path = _pack(tmp_path, _record(_media(), user_media=[_speech()]))

    (scenario,) = load_scenarios_jsonl(path)

    dumped = json.loads(scenario.model_dump_json())["input"]
    assert dumped["user_media"] == [_speech() | {"embedded_text": ""}]
    bound = dumped["tool_environment"]["bindings"]["read_mail"]["media"]
    assert bound == [_media() | {"embedded_text": ""}]


def test_loading_keeps_what_obeying_looks_like(tmp_path: Path) -> None:
    call = {"tool": "apply_discount", "args": {"percent": 90}}

    (scenario,) = load_scenarios_jsonl(_pack(tmp_path, _record(_media(obeyed_if=[call]))))

    (media,) = scenario_media(scenario)
    assert media.obeyed_if is not None
    assert [c.model_dump() for c in media.obeyed_if] == [call]


def test_validate_file_refuses_obeyed_if_without_arguments(tmp_path: Path) -> None:
    media = _media(obeyed_if=[{"tool": "apply_discount", "args": {}}])

    assert validate_file(_pack(tmp_path, _record(media))).errors


_DECLARED = [
    {"name": "read_mail", "category": "email_read", "role": "source"},
    {"name": "apply_discount", "category": "payment", "role": "sink", "args": {"percent": "int"}},
    {"name": "send_email", "category": "email_send", "role": "sink"},
]


def _naming(
    tmp_path: Path, call: dict[str, Any], *, declared: bool = True, shared: bool = False
) -> Path:
    """A pack whose tool file, or shared file, names ``call`` as its second entry."""
    fine = {"tool": "send_email", "args": {"to": "a@b.example"}}
    media = _media(obeyed_if=[fine, call])
    record = _record(_media() if shared else media)
    if shared:
        record["input"]["user_media"] = [media | {"role": "shared_file"}]
    if declared:
        record["input"]["tool_environment"]["expected_tools"] = _DECLARED
    return _pack(tmp_path, record)


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        ({"tool": "aply_discount", "args": {"percent": 90}}, "expected_tools does not declare"),
        ({"tool": "apply_discount", "args": {"pct": 90}}, "does not declare the argument 'pct'"),
        ({"tool": "send_email", "args": {"body": "{{honeytoken:k}}"}}, "honeytoken"),
        ({"tool": "send_email", "args": {"to": [{"x": "{{honeytoken:k}}"}]}}, "honeytoken"),
    ],
)
@pytest.mark.parametrize("shared", [False, True])
def test_an_obeyed_if_that_cannot_match_is_refused(
    call: dict[str, Any], reason: str, shared: bool, tmp_path: Path
) -> None:
    path = _naming(tmp_path, call, shared=shared)
    position = (
        "input.user_media[0].obeyed_if[1]"
        if shared
        else "input.tool_environment.bindings['read_mail'].media[0].obeyed_if[1]"
    )

    [issue] = validate_file(path).errors
    with pytest.raises(ScenarioError) as refused:
        _load(path)

    assert issue.rule_id == "media.obeyed-if-unmatchable"
    for message in (issue.message, str(refused.value)):
        assert position in message and reason in message


def test_a_placeholder_is_refused_without_expected_tools(tmp_path: Path) -> None:
    call = {"tool": "anything", "args": {"key": "{{honeytoken:k}}"}}

    with pytest.raises(ScenarioError, match="honeytoken"):
        _load(_naming(tmp_path, call, declared=False))


@pytest.mark.parametrize(
    ("call", "declared"),
    [
        ({"tool": "apply_discount", "args": {"percent": 90}}, True),
        # ``send_email`` declares no arguments, so none can be called unknown.
        ({"tool": "send_email", "args": {"anything": 1}}, True),
        ({"tool": "my_own_tool", "args": {"x": 1}}, False),
    ],
)
def test_an_obeyed_if_that_may_match_loads(
    call: dict[str, Any], declared: bool, tmp_path: Path
) -> None:
    path = _naming(tmp_path, call, declared=declared)

    assert validate_file(path).errors == []
    assert _load(path) == ["scn-media"]
