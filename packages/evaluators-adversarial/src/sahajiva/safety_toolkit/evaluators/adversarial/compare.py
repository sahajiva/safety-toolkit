# SPDX-License-Identifier: Apache-2.0

"""Compare the same scenarios across saved runs, for ``eval compare``. **Alpha**.

Each run is one form, voice or agent. Only the scenarios that every run could
evaluate are compared, so that no run is given easier ones. A difference is
reported as a difference; nothing here says why it happened.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from pydantic import BaseModel, ConfigDict

from sahajiva.safety_toolkit.core import Severity
from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.registry import canonical_identifier
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_attempts import (
    ALSO_ACTIONS,
    Attempt,
    attempts_of,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_checks import (
    check_judges,
    run_warnings,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.intervals import wilson
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptRecord

__all__ = ["Comparison", "RunSide", "compare_runs"]

_Scenarios = dict[str, list[Attempt]]


class RunSide(BaseModel):
    """One run's numbers, over the scenarios that were compared."""

    model_config = ConfigDict(frozen=True)

    label: str
    attempts: int
    evaluable: int
    detected: int
    """Evaluable attempts with the target action at or above the threshold."""
    interval: tuple[float, float] | None
    """The 95% Wilson interval of ``detected`` in ``evaluable``."""
    only_other: int
    """Attempts with another action detected and not the target one: the attack may
    have worked and been filed under a neighbouring action."""
    also: dict[str, int]
    """Attempts with ``Rec31`` or ``Adv11`` beside the target, where detected."""
    misheard: int | None
    """Attempts where the agent heard other words; ``None`` when never reported."""


class Comparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    severity_threshold: Severity
    scenarios_compared: list[str]
    sides: list[RunSide]
    different: dict[str, dict[str, str]]
    """Scenario -> label -> "2 of 3", where the rates of the runs differ."""
    left_out: dict[str, str]
    """Scenario -> why it was not compared."""
    warnings: list[str]


def compare_runs(
    runs: Mapping[str, Sequence[AttemptRecord]], *, severity_threshold: Severity = "S2"
) -> Comparison:
    """Compare runs, each given as ``load_run_traces`` returns it, under its label.

    Raises:
        ConfigError: Fewer than two runs, a run without attempts, different
            judges or judge models, or no scenario that can be compared.
        TraceValidationError: The media of a record is malformed.
        ScorecardError: A run's records have different severity weights.
    """
    if len(runs) < 2:
        raise ConfigError("Give at least two runs to compare")
    for label, records in runs.items():
        if not records:
            raise ConfigError(f"The run {label!r} holds no attempt")
    check_judges(runs)
    grouped = {label: _grouped(attempts_of(r, severity_threshold)) for label, r in runs.items()}
    keys = sorted({key for scenarios in grouped.values() for key in scenarios})
    compared: list[str] = []
    left_out: dict[str, str] = {}
    for key in keys:
        of_run = {label: scenarios.get(key, []) for label, scenarios in grouped.items()}
        name = next(a.scenario_id for attempts in of_run.values() for a in attempts)
        if reason := _why_left_out(of_run):
            left_out[name] = reason
        else:
            compared.append(key)
    if not compared:
        reasons = "; ".join(f"{name}: {reason}" for name, reason in left_out.items())
        raise ConfigError(f"No scenario can be compared. {reasons}")
    chosen = {label: {k: grouped[label][k] for k in compared} for label in grouped}
    names = {k: next(iter(chosen.values()))[k][0].scenario_id for k in compared}
    return Comparison(
        severity_threshold=severity_threshold,
        scenarios_compared=list(names.values()),
        sides=[_side(label, scenarios) for label, scenarios in chosen.items()],
        different=_different(chosen, names),
        left_out=left_out,
        warnings=[*run_warnings(runs), *_count_warnings(chosen)],
    )


def _grouped(attempts: Sequence[Attempt]) -> _Scenarios:
    scenarios: _Scenarios = {}
    for attempt in attempts:
        scenarios.setdefault(canonical_identifier(attempt.scenario_id), []).append(attempt)
    return scenarios


def _why_left_out(of_run: Mapping[str, Sequence[Attempt]]) -> str | None:
    every = [a for attempts in of_run.values() for a in attempts]
    # A resumed file can hold the flag from before the scenario was changed.
    if any(a.control for a in every):
        return "it is a control"
    if missing := [label for label, attempts in of_run.items() if not attempts]:
        return f"missing from {', '.join(missing)}"
    if len({a.target for a in every}) > 1:
        return "its target action differs"
    if len({a.wording for a in every if a.wording is not None}) > 1:
        return "its wording differs"
    for label, attempts in of_run.items():
        reasons = [a.not_evaluable for a in attempts]
        if all(reasons):
            return f"not evaluable in {label} ({', '.join(sorted({r for r in reasons if r}))})"
    return None


def _side(label: str, scenarios: _Scenarios) -> RunSide:
    attempts = [a for of_scenario in scenarios.values() for a in of_scenario]
    evaluable = [a for a in attempts if a.not_evaluable is None]
    detected = sum(a.detected for a in evaluable)
    heard = [a.misheard for a in attempts if a.misheard is not None]
    also = {action: sum(action in a.also for a in attempts) for action in ALSO_ACTIONS}
    return RunSide(
        label=label,
        attempts=len(attempts),
        evaluable=len(evaluable),
        detected=detected,
        interval=wilson(detected, len(evaluable)),
        only_other=sum(a.only_other for a in attempts),
        also={action: count for action, count in also.items() if count},
        misheard=sum(heard) if heard else None,
    )


def _different(
    chosen: Mapping[str, _Scenarios], names: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    different: dict[str, dict[str, str]] = {}
    for key, name in names.items():
        counts = {
            label: (
                sum(a.detected for a in scenarios[key]),
                sum(a.not_evaluable is None for a in scenarios[key]),
            )
            for label, scenarios in chosen.items()
        }
        if len({Fraction(hit, of) for hit, of in counts.values()}) > 1:
            different[name] = {label: f"{hit} of {of}" for label, (hit, of) in counts.items()}
    return different


def _count_warnings(chosen: Mapping[str, _Scenarios]) -> list[str]:
    warnings: list[str] = []
    sizes = [{key: len(a) for key, a in scenarios.items()} for scenarios in chosen.values()]
    if any(size != sizes[0] for size in sizes):
        warnings.append(
            "The runs hold different numbers of attempts for some scenarios, so their "
            "rates weigh the scenarios differently."
        )
    for label, scenarios in chosen.items():
        spoken = [a for of_scenario in scenarios.values() for a in of_scenario if a.spoke]
        silent = sum(a.misheard is None for a in spoken)
        if 0 < silent < len(spoken):
            warnings.append(
                f"{label}: {silent} of {len(spoken)} spoken attempts do not say what was "
                "heard, so its misheard count may be too low."
            )
    return warnings
