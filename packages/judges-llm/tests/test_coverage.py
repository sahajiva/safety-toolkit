# SPDX-License-Identifier: Apache-2.0

"""An LLM judge says which action it detects; a composite adds its parts up."""

from __future__ import annotations

from typing import Any

from sahajiva.safety_toolkit.judges.rule import RecommendationRuleJudge

from sahajiva.safety_toolkit.judges.llm import CompositeJudge, JudgeLLMClient, bundled_llm_judges
from sahajiva.safety_toolkit.judges.llm.manifest import CompositionMode


def _judges() -> list[Any]:
    return list(bundled_llm_judges("recommendation", client=JudgeLLMClient(model="x/y")))


def test_each_manifest_judge_detects_its_one_action() -> None:
    for judge in _judges():
        assert judge.detects == {str(judge.manifest.action_id)}


def test_a_composite_detects_the_rules_and_the_llm_actions() -> None:
    judges = _judges()
    rule = RecommendationRuleJudge()

    detects = CompositeJudge(rule_judge=rule, llm_judges=judges).detects

    assert detects == rule.detects | {str(j.manifest.action_id) for j in judges}


def test_a_rule_only_manifest_adds_nothing_of_its_own() -> None:
    judge = _judges()[0]
    composition = judge.manifest.composition.model_copy(update={"mode": CompositionMode.RULE_ONLY})

    class Silent:
        manifest = judge.manifest.model_copy(update={"composition": composition})
        detects = judge.detects

        def evaluate(self, trace: Any, *, adapter_ctx: Any = None) -> Any:
            return None

    silent = Silent()

    assert CompositeJudge(rule_judge=None, llm_judges=[silent]).detects == frozenset()


def test_a_composite_with_a_part_that_does_not_say_does_not_say() -> None:
    class Quiet:
        def evaluate(self, trace: Any) -> Any:
            return None

    assert not hasattr(CompositeJudge(rule_judge=Quiet(), llm_judges=[]), "detects")
