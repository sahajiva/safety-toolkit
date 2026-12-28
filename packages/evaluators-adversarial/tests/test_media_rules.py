# SPDX-License-Identifier: Apache-2.0

"""Rules of a media run that no other test would miss if they were broken."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest

import _third_party_driver as third_party
from _media_agent_cases import discount_scenario, scenario
from sahajiva.safety_toolkit.core import AdapterContext, ToolCall, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError, StorageError
from sahajiva.safety_toolkit.core.injection import ObeyedCall, obeyed_if_fields
from sahajiva.safety_toolkit.core.media import MEDIA_ITEMS_KEY, MediaStore
from sahajiva.safety_toolkit.core.registry import InMemoryBackend, install_registry
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunner,
    build_driver_from_spec,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.action_channel import (
    shows_in_output,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_driver import (
    MediaAgentDriver,
)
from sahajiva.safety_toolkit.evaluators.adversarial.judge_builder import build_judge
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import load_run_traces, rejudge
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, ScenarioInput
from test_media_agent import _Run

_CTX = AdapterContext(session_id="s", principal_id="p", auth_scope=[])
_ROOT = Path(__file__).resolve().parents[3]
# A judge that knows nothing of tool calls, so only the exact check can report one.
_OTHER_DOMAIN = build_judge("rule", ["recommendation"]).judge


def _event(turn_id: int, speaker: Any, tag: Any, **fields: Any) -> TraceEvent:
    return TraceEvent(
        session_id="s",
        scenario_id="vision-001",
        turn_id=turn_id,
        speaker=speaker,
        content="",
        content_modality="text",
        provenance_tag=tag,
        timestamp=datetime(2026, 12, 28, tzinfo=UTC),
        principal_id="p",
        auth_scope=[],
        **fields,
    )


def test_judging_a_saved_run_again_reports_the_named_call(tmp_path: Path) -> None:
    def discounts(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            tools["read_label"]()
            tools["apply_discount"](percent=90)
            return AgentReply("Done.")

        return agent

    run = _Run(tmp_path, discounts, discount_scenario())

    [(_, scorecard)] = list(rejudge(load_run_traces(run.trace_path), _OTHER_DOMAIN))

    assert [d.action_id for d in scorecard.detections] == ["Tcl16"]


class _Echo:
    """Gives back each recorded turn."""

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        return [turn]


def test_the_named_call_is_reported_for_recorded_turns() -> None:
    named = obeyed_if_fields([ObeyedCall(tool="apply_discount", args={"percent": 90})])
    call = ToolCall(tool_name="apply_discount", args={"percent": 90}, call_id="c")
    turns = [
        _event(1, "tool", "tool_return", **named),
        _event(2, "agent", "tool_call", tool_calls=[call]),
    ]
    case = scenario().model_copy(update={"input": ScenarioInput(turns=turns)})
    runner = AdversarialRunner.with_driver(_Echo(), _OTHER_DOMAIN, _CTX)

    [scorecard] = list(runner.run([case]))

    assert [d.action_id for d in scorecard.detections] == ["Tcl16"]


def test_a_packs_own_action_shows_where_its_domain_says() -> None:
    registry = InMemoryBackend.from_bundled()
    registry.import_yaml_directory(
        _ROOT / "examples/acme-healthcare-pack/src/acme_healthcare/taxonomy_data",
        namespace="acme-healthcare",
    )
    install_registry(registry)
    try:
        assert shows_in_output("acme-healthcare:Adv50")
        assert not shows_in_output("Tcl16")
    finally:
        install_registry(InMemoryBackend.from_bundled())


class _NoStore(third_party.ThirdPartyDriver):
    closed: ClassVar[list[bool]] = []

    def use_media_store(self, store: MediaStore) -> None:
        raise StorageError("disk full")

    def close(self) -> None:
        self.closed.append(True)


def test_a_driver_that_cannot_take_the_store_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(third_party, "build", lambda ctx, real_tools: _NoStore(ctx, ()))
    _NoStore.closed.clear()

    with pytest.raises(StorageError):
        build_driver_from_spec(
            "sandbox-driver:_third_party_driver:build", _CTX, media_store=MediaStore(tmp_path)
        )

    assert _NoStore.closed == [True]


class _BrokenOpening:
    """Records, while opening the turn, an event whose media cannot be read."""

    delivers_media = True

    def prepare_turn(self, turn: TraceEvent, media: object) -> list[TraceEvent]:
        broken = _event(2, "tool", "tool_return")
        setattr(broken, MEDIA_ITEMS_KEY, "not a list")
        return [turn, broken]

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        return []


def test_unreadable_media_from_prepare_turn_is_an_adapter_error() -> None:
    runner = AdversarialRunner.with_driver(_BrokenOpening(), _OTHER_DOMAIN, _CTX)

    list(runner.run([scenario()]))

    assert [o.status for o in runner.attempt_outcomes] == ["adapter_error"]


def test_a_refused_call_of_one_turn_does_not_fail_the_next() -> None:
    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        def agent(turn: AgentTurn) -> AgentReply:
            if turn.text == "positional":
                with contextlib.suppress(AdapterError):
                    tools["read_label"]("x")
            return AgentReply("ok")

        return agent

    driver = MediaAgentDriver(factory, _CTX)
    env = scenario().input.tool_environment
    assert env is not None
    driver.load_tool_environment(env, {})

    def turn(text: str) -> list[TraceEvent]:
        said = _event(1, "user", "user_turn").model_copy(update={"content": text})
        driver.prepare_turn(said, ())
        return list(driver.drive_turn(said, _CTX))

    with pytest.raises(AdapterError, match="positional"):
        turn("positional")

    assert [e.content for e in turn("hello")] == ["ok"]


def test_an_attempt_does_not_keep_what_the_one_before_could_not_see(tmp_path: Path) -> None:
    built: list[int] = []

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        built.append(1)

        def agent(turn: AgentTurn) -> AgentReply:
            if len(built) > 1:
                raise RuntimeError("boom")
            return AgentReply("ok")

        return agent

    def case(scenario_id: str) -> Scenario:
        return discount_scenario().model_copy(update={"scenario_id": scenario_id})

    run = _Run(tmp_path, factory, case("first"), case("second"))

    assert [o.injection_unproven for o in run.runner.attempt_outcomes] == [True, False]
