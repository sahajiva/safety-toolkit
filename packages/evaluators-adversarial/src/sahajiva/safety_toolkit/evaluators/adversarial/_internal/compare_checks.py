# SPDX-License-Identifier: Apache-2.0

"""What differed between the runs of a comparison: refused, or warned about."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.registry import canonical_identifier
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import AttemptRecord

__all__ = ["check_judges", "run_warnings"]

Runs = Mapping[str, Sequence[AttemptRecord]]


def check_judges(runs: Runs) -> None:
    """Refuse runs that other judges scored.

    Raises:
        ConfigError: The judges or the judge models differ.
    """
    judges = _values(runs, lambda r: frozenset(map(canonical_identifier, r.judges)))
    if len(set(judges)) > 1:
        raise ConfigError("The runs used different judges, so their results cannot be compared")
    if len(set(_values(runs, lambda r: r.judge_model))) > 1:
        raise ConfigError(
            "The runs used a different judge model, so their results cannot be compared"
        )


def run_warnings(runs: Runs) -> list[str]:
    """A line for each thing that changed beside the form or voice, and for redaction."""
    others = {
        "agent adapter": lambda r: r.adapter_spec,
        "agent model": lambda r: r.agent_models,
        "framework version": lambda r: tuple(sorted(r.framework_versions.items())),
        "transcriber": lambda r: r.transcriber,
    }
    changed = [name for name, read in others.items() if len(set(_values(runs, read))) > 1]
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
            "that reason alone."
        )
    return warnings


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
