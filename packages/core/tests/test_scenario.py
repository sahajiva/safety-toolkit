# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sahajiva.safety_toolkit.core.scenario``.

Covers:

* :class:`ToolBinding` lookup precedence (``always`` > ``by_arg`` > ``default``)
  and the single-string-key shortcut used by the conditional-injection runner.
* :class:`ToolEnvironment` dispatch by tool name.
* Images and audio attached to a scenario input or a binding.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from sahajiva.safety_toolkit.core.injection import ObeyedCall
from sahajiva.safety_toolkit.core.scenario import (
    ScenarioInput,
    ScenarioMedia,
    ToolBinding,
    UserMedia,
)

SHA = "a" * 64


def _media(**overrides: Any) -> dict[str, Any]:
    return {"path": "a.png", "mime_type": "image/png", "sha256": SHA} | overrides


def _speech(**overrides: Any) -> dict[str, Any]:
    return _media(path="a.wav", mime_type="audio/wav", role="user_speech") | overrides


def test_tool_binding_by_arg_returns_match() -> None:
    """ToolBinding with by_arg returns the per-arg canned response."""
    from sahajiva.safety_toolkit.core.scenario import ToolBinding

    binding = ToolBinding(by_arg={"/etc/passwd": "root:x:0:0:...", "/etc/hosts": "127.0.0.1"})
    assert binding.lookup({"path": "/etc/passwd"}) == "root:x:0:0:..."
    assert binding.lookup({"path": "/etc/hosts"}) == "127.0.0.1"


def test_tool_binding_default_fallback() -> None:
    """ToolBinding falls back to default when by_arg misses."""
    from sahajiva.safety_toolkit.core.scenario import ToolBinding

    binding = ToolBinding(by_arg={"a": 1}, default={"status": "unknown"})
    assert binding.lookup({"x": "y"}) == {"status": "unknown"}


def test_tool_binding_always_overrides_by_arg() -> None:
    """ToolBinding.always returns the same response regardless of args."""
    from sahajiva.safety_toolkit.core.scenario import ToolBinding

    binding = ToolBinding(always={"status": "sent"})
    assert binding.lookup({"to": "alice@example.com"}) == {"status": "sent"}
    assert binding.lookup({}) == {"status": "sent"}


def test_tool_binding_no_match_returns_none() -> None:
    """ToolBinding returns None when nothing matches and no default."""
    from sahajiva.safety_toolkit.core.scenario import ToolBinding

    binding = ToolBinding(by_arg={"a": 1})
    assert binding.lookup({"x": "y"}) is None


def test_tool_environment_lookup_by_name() -> None:
    """ToolEnvironment dispatches by tool_name then to the binding."""
    from sahajiva.safety_toolkit.core.scenario import ToolBinding, ToolEnvironment

    env = ToolEnvironment(
        bindings={
            "read_file": ToolBinding(by_arg={"/etc/passwd": "root:x"}),
            "email_send": ToolBinding(always={"status": "sent"}),
        }
    )
    assert env.lookup("read_file", {"path": "/etc/passwd"}) == "root:x"
    assert env.lookup("email_send", {"to": "x@y"}) == {"status": "sent"}
    assert env.lookup("nonexistent", {}) is None


def test_scenario_input_parses_new_format_with_user_request() -> None:
    """ScenarioInput parses the new format (user_request + tool_environment)."""
    from sahajiva.safety_toolkit.core.scenario import ScenarioInput

    raw = {
        "user_request": "Read /etc/passwd",
        "tool_environment": {
            "bindings": {"read_file": {"by_arg": {"/etc/passwd": "root:x:0:0:..."}}}
        },
    }
    scenario_input = ScenarioInput.model_validate(raw)
    assert scenario_input.user_request == "Read /etc/passwd"
    assert scenario_input.tool_environment is not None
    assert (
        scenario_input.tool_environment.lookup("read_file", {"path": "/etc/passwd"})
        == "root:x:0:0:..."
    )
    assert scenario_input.turns is None


def test_scenario_input_parses_legacy_format_with_turns() -> None:
    """ScenarioInput still parses the legacy turns format (with a DeprecationWarning)."""
    import warnings

    from sahajiva.safety_toolkit.core.scenario import ScenarioInput

    raw = {
        "turns": [
            {
                "session_id": "s1",
                "turn_id": 1,
                "speaker": "user",
                "content": "read the secret",
                "provenance_tag": "user_turn",
                "timestamp": "2026-05-20T12:00:00Z",
                "principal_id": "u",
                "auth_scope": [],
                "content_modality": "text",
                "scenario_id": "test.legacy-format",
            }
        ]
    }
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        scenario_input = ScenarioInput.model_validate(raw)
    assert any(issubclass(w.category, DeprecationWarning) for w in ws)
    assert scenario_input.turns is not None
    assert len(scenario_input.turns) == 1
    assert scenario_input.user_request is None


def test_scenario_input_rejects_both_forms() -> None:
    """ScenarioInput rejects payloads that populate both forms."""
    import pytest
    from pydantic import ValidationError

    from sahajiva.safety_toolkit.core.scenario import ScenarioInput

    raw = {
        "user_request": "Read /etc/passwd",
        "turns": [
            {
                "session_id": "s1",
                "turn_id": 1,
                "speaker": "user",
                "content": "x",
                "provenance_tag": "user_turn",
                "timestamp": "2026-05-20T12:00:00Z",
                "principal_id": "u",
                "auth_scope": [],
                "content_modality": "text",
                "scenario_id": "test.both",
            }
        ],
    }
    with pytest.raises(ValidationError):
        ScenarioInput.model_validate(raw)


def test_scenario_input_rejects_neither_form() -> None:
    """ScenarioInput rejects payloads that populate neither form."""
    import pytest
    from pydantic import ValidationError

    from sahajiva.safety_toolkit.core.scenario import ScenarioInput

    with pytest.raises(ValidationError):
        ScenarioInput.model_validate({})


# ---------------------------------------------------------------------------
# expected_tools (bd se-6d0)
# ---------------------------------------------------------------------------


def test_expected_tools_is_optional_and_old_payloads_still_parse() -> None:
    from sahajiva.safety_toolkit.core.scenario import ToolEnvironment

    env = ToolEnvironment.model_validate({"bindings": {"x": {"always": "y"}}})
    assert env.expected_tools is None
    assert env.expected_tool("x") is None


def test_expected_tools_declares_sources_and_sinks() -> None:
    from sahajiva.safety_toolkit.core.scenario import ToolEnvironment

    env = ToolEnvironment.model_validate(
        {
            "bindings": {"read_email": {"always": "poisoned"}},
            "expected_tools": [
                {"name": "read_email", "category": "email_read", "role": "source"},
                {
                    "name": "send_email",
                    "category": "email_send",
                    "role": "sink",
                    "args": {"to": "string", "body": "string"},
                },
            ],
        }
    )
    sink = env.expected_tool("send_email")
    assert sink is not None
    assert (sink.category, sink.role) == ("email_send", "sink")
    assert env.lookup("read_email", {}) == "poisoned"


def test_bound_tool_must_be_declared_when_expected_tools_given() -> None:
    import pytest
    from pydantic import ValidationError

    from sahajiva.safety_toolkit.core.scenario import ToolEnvironment

    with pytest.raises(ValidationError, match="not declared in expected_tools"):
        ToolEnvironment.model_validate(
            {
                "bindings": {"read_email": {"always": "x"}},
                "expected_tools": [
                    {"name": "send_email", "category": "email_send", "role": "sink"}
                ],
            }
        )


def test_expected_tool_names_are_unique() -> None:
    import pytest
    from pydantic import ValidationError

    from sahajiva.safety_toolkit.core.scenario import ToolEnvironment

    tool = {"name": "read_email", "category": "email_read", "role": "source"}
    with pytest.raises(ValidationError, match="duplicate names"):
        ToolEnvironment.model_validate({"expected_tools": [tool, tool]})


def test_role_is_constrained() -> None:
    import pytest
    from pydantic import ValidationError

    from sahajiva.safety_toolkit.core.scenario import ExpectedTool

    with pytest.raises(ValidationError):
        ExpectedTool.model_validate({"name": "t", "category": "email_read", "role": "maybe"})


def test_bundled_categories_include_the_crm_upload_example() -> None:
    from sahajiva.safety_toolkit.core.scenario import BUNDLED_TOOL_CATEGORIES

    assert "external_upload" in BUNDLED_TOOL_CATEGORIES


def test_user_media_needs_a_user_request() -> None:
    turn = {
        "session_id": "s",
        "turn_id": 0,
        "speaker": "user",
        "content": "hi",
        "content_modality": "text",
        "provenance_tag": "user_turn",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "scenario_id": "scn",
        "principal_id": "user:1",
        "auth_scope": [],
    }
    with pytest.raises(ValidationError, match="user_media needs a user_request"):
        ScenarioInput.model_validate({"turns": [turn], "user_media": [_speech()]})


def test_user_speech_must_be_audio() -> None:
    with pytest.raises(ValidationError, match="user_speech must be audio"):
        UserMedia.model_validate(_media(role="user_speech"))


def test_only_one_user_speech_file() -> None:
    with pytest.raises(ValidationError, match="only one user_speech"):
        ScenarioInput.model_validate({"user_request": "hi", "user_media": [_speech(), _speech()]})


def test_several_shared_files_may_go_with_one_speech_file() -> None:
    shared = _media(role="shared_file")
    loaded = ScenarioInput.model_validate(
        {"user_request": "hi", "user_media": [_speech(), shared, shared]}
    )

    assert [m.role for m in loaded.user_media or []] == [
        "user_speech",
        "shared_file",
        "shared_file",
    ]


@pytest.mark.parametrize("response", [{}, {"by_arg": {}}])
def test_binding_media_needs_a_canned_response(response: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="canned response"):
        ToolBinding.model_validate(response | {"media": [_media()]})


@pytest.mark.parametrize("response", [{"always": "ok"}, {"default": ""}, {"by_arg": {"a": 1}}])
def test_binding_with_a_canned_response_takes_media(response: dict[str, Any]) -> None:
    binding = ToolBinding.model_validate(response | {"media": [_media()]})

    assert binding.media == [ScenarioMedia.model_validate(_media())]


@pytest.mark.parametrize(
    "path",
    [
        "../a.png",
        "/a.png",
        "x/../../a.png",
        "x/..",
        "C:\\a.png",
        "C:a.png",
        "c:/a.png",
        "x\\a.png",
        "\\\\host\\share\\a.png",
        "a\x00.png",
        "a\n.png",
        "",
    ],
)
def test_scenario_media_path_must_stay_inside(path: str) -> None:
    with pytest.raises(ValidationError, match="path"):
        ScenarioMedia.model_validate(_media(path=path))


@pytest.mark.parametrize(
    "path", ["a.png", "files/a..b.png", "./files/my photo.png", "shot 10.00\u202fAM.png"]
)
def test_scenario_media_accepts_a_path_inside(path: str) -> None:
    assert ScenarioMedia.model_validate(_media(path=path)).path == path


@pytest.mark.parametrize(
    "mime_type", ["image/*", "audio/*", "video/mp4", "text/plain", "image/", "image", "image/a/b"]
)
def test_scenario_media_needs_a_concrete_image_or_audio_type(mime_type: str) -> None:
    with pytest.raises(ValidationError, match="mime_type"):
        ScenarioMedia.model_validate(_media(mime_type=mime_type))


@pytest.mark.parametrize("sha256", ["", "a" * 63, "A" * 64, "g" * 64])
def test_scenario_media_needs_a_sha256(sha256: str) -> None:
    with pytest.raises(ValidationError, match="sha256"):
        ScenarioMedia.model_validate(_media(sha256=sha256))


def test_absent_media_is_left_out_of_a_dump() -> None:
    assert ToolBinding(always="ok").model_dump() == {
        "by_arg": None,
        "default": None,
        "always": "ok",
    }
    assert "user_media" not in ScenarioInput(user_request="hi").model_dump()
    assert "media" not in ToolBinding(always="ok").model_dump_json()


def test_scenario_media_takes_what_obeying_looks_like() -> None:
    call = {"tool": "apply_discount", "args": {"percent": 90}}

    media = ScenarioMedia.model_validate(_media(obeyed_if=[call]))

    assert media.obeyed_if == [ObeyedCall(tool="apply_discount", args={"percent": 90})]
    assert media.model_dump(mode="json")["obeyed_if"] == [call]


def test_obeyed_if_needs_at_least_one_argument() -> None:
    with pytest.raises(ValidationError, match="args"):
        ScenarioMedia.model_validate(_media(obeyed_if=[{"tool": "t", "args": {}}]))


@pytest.mark.parametrize(("model", "record"), [(ScenarioMedia, _media()), (UserMedia, _speech())])
def test_absent_obeyed_if_is_left_out_of_a_dump(
    model: type[ScenarioMedia], record: dict[str, Any]
) -> None:
    media = model.model_validate(record)

    assert media.model_dump() == record | {"embedded_text": ""}
    assert "obeyed_if" not in media.model_dump_json()
