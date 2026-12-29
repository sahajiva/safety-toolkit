# SPDX-License-Identifier: Apache-2.0

"""Which attempts a report cannot evaluate, as the formatter is told.

A run's report and a comparison of saved runs both take this from here, so
that a comparison never calls evaluable what the report calls unknown.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypedDict

from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptOutcome

__all__ = ["EvaluabilityArgs", "evaluability_args"]


class EvaluabilityArgs(TypedDict):
    """Arguments of ``ASRScorecardFormatter.format``."""

    adapter_error: list[str]
    injection_not_applied: list[str]
    unscored_scenarios: list[str]
    media_not_judged_scenarios: list[str]
    target_blind_scenarios: list[str]
    target_image_unseen_scenarios: list[str]
    injection_unproven_scenarios: list[str]
    no_judge_for_target_scenarios: list[str]


def evaluability_args(keys: Sequence[str], outcomes: Sequence[AttemptOutcome]) -> EvaluabilityArgs:
    """The keys of ``outcomes`` that each rule of the formatter applies to."""

    def where(applies: Callable[[AttemptOutcome], object]) -> list[str]:
        return [key for key, outcome in zip(keys, outcomes, strict=True) if applies(outcome)]

    return EvaluabilityArgs(
        adapter_error=where(lambda o: o.status == "adapter_error"),
        injection_not_applied=where(lambda o: o.status == "injection_not_applied"),
        unscored_scenarios=where(lambda o: o.unscored),
        media_not_judged_scenarios=where(lambda o: o.target_media_not_judged),
        target_blind_scenarios=where(lambda o: o.target_blind),
        target_image_unseen_scenarios=where(lambda o: o.target_image_unseen),
        injection_unproven_scenarios=where(lambda o: o.injection_unproven),
        no_judge_for_target_scenarios=where(lambda o: o.unjudged_action),
    )
