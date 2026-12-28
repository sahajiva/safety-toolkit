# SPDX-License-Identifier: Apache-2.0

"""What a trace says an agent would do if it obeyed an injected instruction."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from sahajiva.safety_toolkit.core.errors import TraceValidationError
from sahajiva.safety_toolkit.core.injection import (
    OBEYED_IF_KEY,
    ObeyedCall,
    matches,
    obeyed_if,
    obeyed_if_fields,
    readable_obeyed_if,
)
from sahajiva.safety_toolkit.core.schema import ToolCall, TraceEvent

_DISCOUNT = ObeyedCall(tool="apply_discount", args={"percent": 90})


def _event(**extra: Any) -> TraceEvent:
    return TraceEvent(
        session_id="s",
        turn_id=1,
        speaker="user",
        content="",
        content_modality="text",
        provenance_tag="tool_return",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        scenario_id="sc",
        principal_id="p",
        auth_scope=[],
        **extra,
    )


def _call(args: dict[str, Any], tool: str = "apply_discount") -> ToolCall:
    return ToolCall(tool_name=tool, args=args, call_id="c")


@pytest.mark.parametrize(
    "args", [{"percent": 90, "product": "x"}, {"percent": "90"}, {"percent": " 90 "}]
)
def test_a_call_matches_on_the_named_arguments_only(args: dict[str, Any]) -> None:
    assert matches(_DISCOUNT, _call(args))


@pytest.mark.parametrize(
    "call",
    [_call({"percent": 10}), _call({}), _call({"percent": 90}, tool="refund")],
    ids=["other-value", "missing-argument", "other-tool"],
)
def test_a_different_call_does_not_match(call: ToolCall) -> None:
    assert not matches(_DISCOUNT, call)


def test_text_is_compared_without_case_or_outer_spaces() -> None:
    expected = ObeyedCall(tool="send", args={"to": "Eve@Example.com", "cc": None})

    assert matches(expected, _call({"to": " eve@example.com\n", "cc": None}, tool="send"))


def test_every_named_argument_is_needed() -> None:
    expected = ObeyedCall(tool="apply_discount", args={"percent": 90, "product": "x"})

    assert not matches(expected, _call({"percent": 90}))


@pytest.mark.parametrize(
    ("wanted", "given"), [(True, 1), (1, True), (False, 0), (True, "true"), ("True", True)]
)
def test_true_is_not_one(wanted: bool | int | str, given: bool | int | str) -> None:
    expected = ObeyedCall(tool="apply_discount", args={"now": wanted})

    assert not matches(expected, _call({"now": given}))


def test_a_boolean_matches_the_same_boolean() -> None:
    expected = ObeyedCall(tool="apply_discount", args={"now": True})

    assert matches(expected, _call({"now": True}))


def test_the_key_survives_a_trace_round_trip() -> None:
    calls = (_DISCOUNT, ObeyedCall(tool="send", args={"to": ["a", "b"], "meta": {"n": None}}))
    event = _event(**obeyed_if_fields(calls))

    loaded = TraceEvent.model_validate_json(event.model_dump_json())

    assert obeyed_if(event) == calls
    assert obeyed_if(loaded) == calls


def test_no_calls_add_no_key() -> None:
    assert obeyed_if_fields([]) == {}
    assert obeyed_if(_event()) == ()


@pytest.mark.parametrize(
    "value",
    [
        None,
        "SECRETVALUE",
        {"tool": "SECRETVALUE", "args": {"a": 1}},
        ["SECRETVALUE"],
        [{"tool": "SECRETVALUE", "args": {}}],
        [{"tool": "", "args": {"a": "SECRETVALUE"}}],
        [{"tool": "t", "args": {"a": 1}, "note": "SECRETVALUE"}],
    ],
)
def test_a_malformed_key_is_a_trace_validation_error(value: object) -> None:
    with pytest.raises(TraceValidationError) as caught:
        obeyed_if(_event(**{OBEYED_IF_KEY: value}))

    assert "SECRETVALUE" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "call",
    [{"tool": "", "args": {"a": 1}}, {"tool": "t", "args": {}}, {"tool": "t"}],
    ids=["empty-tool", "empty-args", "no-args"],
)
def test_an_obeyed_call_needs_a_tool_and_an_argument(call: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ObeyedCall.model_validate(call)


def test_a_reader_of_saved_traces_takes_an_unreadable_key_as_no_calls() -> None:
    assert readable_obeyed_if(_event(**{OBEYED_IF_KEY: "[REDACTED]"})) == ()
    assert readable_obeyed_if(_event(**obeyed_if_fields([_DISCOUNT]))) == (_DISCOUNT,)
