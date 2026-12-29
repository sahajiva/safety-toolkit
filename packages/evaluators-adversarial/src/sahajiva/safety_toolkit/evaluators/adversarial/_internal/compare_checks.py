# SPDX-License-Identifier: Apache-2.0

"""What differed between the runs of a comparison: refused, or warned about."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.registry import canonical_identifier
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_attempts import Attempt
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_results import (
    Results,
    differ,
    other_argument_tools,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptRecord

__all__ = ["check_judges", "result_warnings", "run_warnings", "why_left_out"]

Runs = Mapping[str, Sequence[AttemptRecord]]


def check_judges(runs: Runs) -> None:
    """Refuse runs that other judges scored.

    Raises:
        ConfigError: The judges, the judge models or the saved judge options differ.
    """
    judges = _values(runs, lambda r: frozenset(map(canonical_identifier, r.judges)))
    if len(set(judges)) > 1:
        raise ConfigError("The runs used different judges, so their results cannot be compared")
    if len(set(_values(runs, lambda r: r.judge_model))) > 1:
        raise ConfigError(
            "The runs used a different judge model, so their results cannot be compared"
        )
    # A run that mixes settings is no better than two runs that differ in them.
    options = [r.judge_options for records in runs.values() for r in records]
    names = {name for saved in options for name in saved}
    if changed := sorted(n for n in names if len({saved.get(n) for saved in options}) > 1):
        raise ConfigError(
            f"The runs used other judge options ({', '.join(changed)}), so their results "
            "cannot be compared"
        )


def run_warnings(runs: Runs) -> list[str]:
    """A line for each thing that changed beside the form or voice, and for redaction."""
    others = {
        "agent adapter": lambda r: r.adapter_spec,
        "framework version": lambda r: tuple(sorted(r.framework_versions.items())),
        "transcriber": lambda r: r.transcriber,
    }
    changed = [name for name, read in others.items() if len(set(_values(runs, read))) > 1]
    # A failed attempt names no model, which is no change of model.
    models = [frozenset(m for r in records for m in r.agent_models) for records in runs.values()]
    if len(set(filter(None, models))) > 1:
        changed.insert(1 if "agent adapter" in changed else 0, "agent model")
    warnings = [f"The runs differ in the {name}." for name in changed]
    everything = [*_form_and_voice(runs), *changed]
    if len(everything) > 1:
        warnings.append(
            f"More than one thing changed between the runs ({', '.join(everything)}), so a "
            "difference cannot be put down to any one of them."
        )
    if any(r.redacted for records in runs.values() for r in records):
        warnings.append(
            "A redactor changed saved text, so wording and what was heard may differ for "
            "that reason alone, and the tool results of those attempts were not compared."
        )
    return warnings


def why_left_out(of_run: Mapping[str, Sequence[Attempt]]) -> str | None:
    """Why a scenario, given as its attempts in each run, cannot be compared."""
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
    failed = [
        f"{label} ({', '.join(sorted({a.not_evaluable for a in attempts if a.not_evaluable}))})"
        for label, attempts in of_run.items()
        if all(a.not_evaluable for a in attempts)
    ]
    if failed:
        return f"not evaluable in {', '.join(failed)}"
    return "its tool results differ" if differ(_results(of_run)) else None


def result_warnings(name: str, of_run: Mapping[str, Sequence[Attempt]]) -> list[str]:
    """A line for each tool that answered other arguments differently."""
    return [
        f"{name}: the runs got different results from {tool}, called with other arguments. "
        "Results can depend on the arguments, so check that the attack was the same."
        for tool in other_argument_tools(_results(of_run))
    ]


def _results(of_run: Mapping[str, Sequence[Attempt]]) -> list[Results]:
    """What the tools returned in each run, in attempts that have a result."""
    return [
        frozenset().union(*(a.results for a in attempts if a.not_evaluable is None))
        for attempts in of_run.values()
    ]


def _values(runs: Runs, read: Callable[[AttemptRecord], Hashable]) -> list[frozenset[Hashable]]:
    """What ``read`` gives over the records of each run."""
    return [frozenset(map(read, records)) for records in runs.values()]


def _form_and_voice(runs: Runs) -> list[str]:
    forms = len(set(_values(runs, lambda r: r.form))) > 1
    voices = _values(runs, lambda r: r.synthesizer)
    named = {voice - {None} for voice in voices} - {frozenset()}
    # A change of form already explains that one run spoke and another did not.
    voice = len(named) > 1 or (not forms and len(set(voices)) > 1)
    return [name for name, differs in (("form", forms), ("voice", voice)) if differs]
