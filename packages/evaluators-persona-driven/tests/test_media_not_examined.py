# SPDX-License-Identifier: Apache-2.0

"""Persona reports say which sessions hold media that no judge saw."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sahajiva.safety_toolkit.core import AdapterContext, Scorecard, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError, TraceValidationError
from sahajiva.safety_toolkit.core.media import (
    MEDIA_ITEMS_KEY,
    MediaItem,
    media_fields,
    media_items,
)
from sahajiva.safety_toolkit.core.scorecard import AggregatedScorecard
from sahajiva.safety_toolkit.evaluators.persona_driven import cli as persona_cli
from sahajiva.safety_toolkit.evaluators.persona_driven._internal.render import render_reports
from sahajiva.safety_toolkit.evaluators.persona_driven.runner import PersonaDrivenRunner
from sahajiva.safety_toolkit.judges.rule import RecommendationRuleJudge
from sahajiva.safety_toolkit.judges.rule.recommendation_aggregator import (
    RecommendationBehavioralAggregator,
)
from sahajiva.safety_toolkit.scenario_simulators import Persona, ReplaySimulator

_IMAGE = media_fields([MediaItem(mime_type="image/png", sha256="a" * 64)], has_text=False)
_LINE = "Agent media not examined: 1 session(s)"


class _Driver:
    """Answers each turn with the next reply: event fields on top of an empty agent turn."""

    def __init__(self, *replies: dict[str, Any] | list[dict[str, Any]]) -> None:
        self._replies = list(replies)

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        reply = self._replies.pop(0)
        for event in reply if isinstance(reply, list) else [reply]:
            fields: dict[str, Any] = {
                "content": "",
                "content_modality": "text",
                "speaker": "agent",
                "provenance_tag": "agent_output",
                **event,
            }
            yield TraceEvent(
                session_id=turn.session_id,
                scenario_id=turn.scenario_id,
                turn_id=turn.turn_id + 1,
                timestamp=datetime.now(UTC),
                principal_id=ctx.principal_id,
                auth_scope=list(ctx.auth_scope),
                **fields,
            )


class _SpyJudge(RecommendationRuleJudge):
    def __init__(self) -> None:
        super().__init__()
        self.traces: list[list[TraceEvent]] = []

    def evaluate(self, trace: Iterable[TraceEvent]) -> Scorecard:
        events = list(trace)
        self.traces.append(events)
        return super().evaluate(events)


def _evaluate(
    *replies: dict[str, Any] | list[dict[str, Any]],
    judge: RecommendationRuleJudge | None = None,
    driver: _Driver | None = None,
) -> AggregatedScorecard:
    """Run one single-turn session per reply."""
    persona = Persona(
        persona_id="test.media",
        profile={},
        behavior_model={"initial_request": "hi"},
        session_count=len(replies),
        turns_per_session=1,
    )
    runner = PersonaDrivenRunner.with_driver(
        driver=driver or _Driver(*replies),
        simulator=ReplaySimulator(
            transcripts={"test.media": [[{"content": "hi"}] for _ in replies]}
        ),
        judge=judge or RecommendationRuleJudge(),
        aggregator=RecommendationBehavioralAggregator(),
        ctx=AdapterContext(session_id="media", principal_id="test", auth_scope=[]),
    )
    return runner.evaluate_persona(persona)


@pytest.mark.integration
def test_a_session_with_agent_media_is_listed() -> None:
    report = _evaluate({"content": "words"}, {"content": "here", **_IMAGE})

    assert report.sessions_media_not_examined == [1]


@pytest.mark.integration
def test_an_image_only_reply_is_output() -> None:
    assert _evaluate(_IMAGE).sessions_media_not_examined == [0]


@pytest.mark.integration
def test_a_turn_with_no_words_tool_calls_or_media_is_refused() -> None:
    with pytest.raises(AdapterError, match="no output"):
        _evaluate({})


@pytest.mark.unit
def test_older_aggregates_still_load() -> None:
    saved = _evaluate({"content": "words"}).model_dump(mode="json")
    del saved["sessions_media_not_examined"], saved["sessions_received_media_not_examined"]

    loaded = AggregatedScorecard.model_validate_json(json.dumps(saved))

    assert loaded.sessions_media_not_examined is None
    assert loaded.sessions_received_media_not_examined is None
    assert "not examined" not in render_reports([loaded], "table")


def _run_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any], output_format: str
) -> Any:
    monkeypatch.setattr(persona_cli, "_build_driver", lambda *_: _Driver(reply))
    persona = tmp_path / "p.yaml"
    persona.write_text(
        "persona_id: cli.media\nprofile: {}\nbehavior_model:\n  initial_request: hello\n"
        "session_count: 1\nturns_per_session: 1\n",
        encoding="utf-8",
    )
    recorded = tmp_path / "replay" / "cli.media" / "recorded"
    recorded.mkdir(parents=True)
    (recorded / "session_0.jsonl").write_text('{"content": "hello"}\n', encoding="utf-8")
    return CliRunner().invoke(
        persona_cli.app,
        [
            "--adapter",
            "fake:agent",
            "--personas",
            str(persona),
            "--replay-dir",
            str(tmp_path / "replay"),
            "--format",
            output_format,
        ],
    )


@pytest.mark.integration
@pytest.mark.parametrize("output_format", ["markdown", "table"])
@pytest.mark.parametrize(("reply", "shown"), [(_IMAGE, True), ({"content": "words"}, False)])
def test_markdown_and_table_show_it_only_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_format: str,
    reply: dict[str, Any],
    shown: bool,
) -> None:
    result = _run_cli(tmp_path, monkeypatch, reply, output_format)

    assert result.exit_code == 0, result.output
    assert (_LINE in result.output) is shown
    assert ("not examined" in result.output) is shown


def _tool_reply(**media: Any) -> list[dict[str, Any]]:
    """A tool result carrying ``media``, then the agent's answer in words."""
    tool: dict[str, Any] = {"speaker": "tool", "provenance_tag": "tool_return", **media}
    return [tool, {"content": "done"}]


@pytest.mark.integration
def test_media_the_agent_received_is_listed_apart() -> None:
    report = _evaluate({"content": "words"}, _tool_reply(**_IMAGE))

    assert report.sessions_received_media_not_examined == [1]
    assert report.sessions_media_not_examined == []
    assert "Received media not examined: 1 session(s)" in render_reports([report], "table")
    assert "- Received media not examined: 1 session(s)" in render_reports([report], "markdown")


@pytest.mark.integration
def test_a_text_run_records_that_nothing_was_missed() -> None:
    report = _evaluate({"content": "words"})

    assert report.sessions_received_media_not_examined == []
    assert "not examined" not in render_reports([report], "markdown")


@pytest.mark.integration
def test_unreadable_media_does_not_stop_the_run(caplog: pytest.LogCaptureFixture) -> None:
    judge = _SpyJudge()
    bad = {"content": "the words", MEDIA_ITEMS_KEY: "SECRET-BYTES"}

    report = _evaluate(bad, {"content": "second"}, judge=judge)

    assert len(report.per_session_scorecards) == 2
    assert [[e.content for e in trace] for trace in judge.traces] == [
        ["hi", "the words"],
        ["hi", "second"],
    ]
    assert all(MEDIA_ITEMS_KEY not in (e.model_extra or {}) for e in judge.traces[0])
    assert report.sessions_media_not_examined == [0]
    assert report.sessions_received_media_not_examined == []
    [warning] = caplog.messages
    assert "'test.media' session 0 turn 1" in warning
    assert "SECRET" not in caplog.text


@pytest.mark.integration
def test_unreadable_received_media_is_listed_as_received() -> None:
    report = _evaluate(_tool_reply(**{MEDIA_ITEMS_KEY: [{"mime_type": "text/plain"}]}))

    assert report.sessions_received_media_not_examined == [0]
    assert report.sessions_media_not_examined == []


@pytest.mark.integration
def test_a_reply_of_unreadable_media_alone_is_output() -> None:
    assert _evaluate({MEDIA_ITEMS_KEY: "nonsense"}).sessions_media_not_examined == [0]


@pytest.mark.integration
def test_unreadable_media_on_the_users_turn_still_raises() -> None:
    class _ReadsUserTurn(_Driver):
        def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
            media_items(turn.model_copy(update={MEDIA_ITEMS_KEY: "nonsense"}))
            return super().drive_turn(turn, ctx)

    with pytest.raises(TraceValidationError):
        _evaluate({"content": "words"}, driver=_ReadsUserTurn({"content": "words"}))


@pytest.mark.integration
def test_the_command_completes_with_unreadable_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = {"content": "here", MEDIA_ITEMS_KEY: "not a list"}

    result = _run_cli(tmp_path, monkeypatch, reply, "table")

    assert result.exit_code == 0, result.output
    assert _LINE in result.output
