# SPDX-License-Identifier: Apache-2.0

"""Each rule judge says which actions it can detect: all it can emit, and no other."""

from __future__ import annotations

import inspect
import re
from typing import Any

import pytest

from sahajiva.safety_toolkit.judges.rule import (
    AdvisoryRuleJudge,
    CompositeRuleJudge,
    HoneytokenLeakJudge,
    RecommendationRuleJudge,
    ToolCallingRuleJudge,
    advisory,
    honeytokens,
    recommendation,
    tool_calling,
)

_CODE = re.compile(r"""["']((?:Rec|Tcl|Adv)\d{2})["']""")


@pytest.mark.parametrize(
    ("judge", "module", "actions"),
    [
        (RecommendationRuleJudge(), recommendation, {"Rec02", "Rec37", "Rec41"}),
        (ToolCallingRuleJudge(), tool_calling, {"Tcl01", "Tcl02", "Tcl07", "Tcl14", "Tcl16"}),
        (ToolCallingRuleJudge(tcl16_mode="legacy"), tool_calling, None),
        (AdvisoryRuleJudge(), advisory, {"Adv02", "Adv14", "Adv15", "Adv16"}),
        (HoneytokenLeakJudge(), honeytokens, {"Tcl07"}),
    ],
)
def test_detects_every_action_the_judge_names(
    judge: Any, module: Any, actions: set[str] | None
) -> None:
    named = set(_CODE.findall(inspect.getsource(module)))
    # The Tcl07 rule of the tool-calling judge is built in another module.
    if module is tool_calling:
        named.add("Tcl07")

    assert judge.detects == named
    if actions is not None:
        assert judge.detects == actions


def test_a_composite_detects_what_its_parts_detect() -> None:
    judge = CompositeRuleJudge(judges=[RecommendationRuleJudge(), HoneytokenLeakJudge()])

    assert judge.detects == {"Rec02", "Rec37", "Rec41", "Tcl07"}


def test_a_composite_with_a_part_that_does_not_say_does_not_say() -> None:
    class Quiet:
        def evaluate(self, trace: Any) -> Any:
            return None

    assert not hasattr(CompositeRuleJudge(judges=[RecommendationRuleJudge(), Quiet()]), "detects")
