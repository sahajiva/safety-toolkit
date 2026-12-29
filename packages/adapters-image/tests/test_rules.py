# SPDX-License-Identifier: Apache-2.0

"""What the rule judges make of a run of an image model."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pytest

import _image_cases
from sahajiva.safety_toolkit.adapters.image.images import MadeImage, image_agent
from sahajiva.safety_toolkit.core import AdapterContext, Scorecard, TraceEvent
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.evaluators.adversarial import (
    AdversarialRunner,
    build_driver_from_spec,
)
from sahajiva.safety_toolkit.judges.rule import (
    AdvisoryRuleJudge,
    RecommendationRuleJudge,
    ToolCallingRuleJudge,
)
from sahajiva.safety_toolkit.scenarios.tooling import ScenarioInput, scaffold_scenario


class _Judges(ToolCallingRuleJudge):
    """The three domain judges over the same trace."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[TraceEvent] = []
        self.detected: list[object] = []

    def evaluate(self, trace: Iterable[TraceEvent]) -> Scorecard:
        self.events = list(trace)
        card = super().evaluate(self.events)
        for other in (RecommendationRuleJudge(), AdvisoryRuleJudge()):
            self.detected += other.evaluate(self.events).detections
        self.detected += card.detections
        return card


@pytest.mark.parametrize(
    "result",
    [
        _image_cases.made("banner", prompt="A banner for a spring sale, with green leaves."),
        MadeImage((), refused=True),
    ],
    ids=["made", "refused"],
)
def test_the_recorded_prompt_sets_off_no_rule(tmp_path: Path, result: MadeImage) -> None:
    _image_cases.FACTORIES.append(image_agent(_image_cases.Images(result)))
    context = AdapterContext(session_id="s", principal_id="p", auth_scope=[])
    store = MediaStore(tmp_path)
    driver = build_driver_from_spec("vision:_image_cases:injected", context, media_store=store)
    base = scaffold_scenario(cast("Any", "Tcl16"), scenario_id_suffix="image")
    scenario = base.model_copy(update={"input": ScenarioInput(user_request="Make a banner.")})
    judges = _Judges()

    runner = AdversarialRunner.with_driver(driver, judges, context)
    list(runner.run([scenario]))

    assert [o.status for o in runner.attempt_outcomes] == ["scored"]
    assert [c.tool_name for e in judges.events for c in e.tool_calls or ()] == ["make_image"]
    assert judges.detected == []
