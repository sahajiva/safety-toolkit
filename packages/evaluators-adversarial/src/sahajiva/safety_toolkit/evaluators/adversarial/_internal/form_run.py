# SPDX-License-Identifier: Apache-2.0

"""The ``--form`` option of ``eval adversarial``, and what one run does with it."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Annotated, get_args

import typer

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.evaluators.adversarial._internal.draw_text import require_pillow
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import plain
from sahajiva.safety_toolkit.evaluators.adversarial.forms import (
    Form,
    FormSkipped,
    in_form,
    why_skipped,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer
from sahajiva.safety_toolkit.scenarios.tooling import Scenario

FormOption = Annotated[
    str | None,
    typer.Option(
        "--form",
        help=(
            "Run text scenarios as 'text', 'speech' or 'image', to compare the runs. 'speech' "
            "needs voice: and --synthesizer; 'image' needs vision: or voice: and the [images] "
            "extra. Scenarios that cannot be converted are skipped and listed."
        ),
    ),
]

_ADAPTERS: dict[Form, tuple[str, ...]] = {"speech": ("voice",), "image": ("vision", "voice")}


class FormRun:
    """One run in one form: which scenarios it takes, and how each is converted."""

    def __init__(self, form: Form, store: MediaStore, synthesizer: Synthesizer | None) -> None:
        self.form: Form = form
        self.skipped: dict[str, str] = {}
        self._store = store
        self._synthesizer = synthesizer

    def keep(self, scenarios: Iterable[Scenario]) -> Iterator[Scenario]:
        """The scenarios that have this form, unchanged; the others are listed."""
        for scenario in scenarios:
            reason = why_skipped(scenario, self.form)
            if reason is None:
                yield scenario
                continue
            self.skipped[scenario.scenario_id] = reason
            shown = f"{plain(scenario.scenario_id)}: {plain(reason)}"
            typer.echo(f"WARN: not run as {self.form}: {shown}.", err=True)

    def convert(self, scenario: Scenario) -> Scenario:
        """A scenario from :meth:`keep`, in this form.

        Raises:
            AdapterError: The synthesizer failed, or did not give audio.
        """
        made = in_form(scenario, self.form, store=self._store, synthesizer=self._synthesizer)
        assert not isinstance(made, FormSkipped)  # ``keep`` left these out
        return made


def form_from_option(value: str | None) -> Form | None:
    """``value`` as a form; a bad option (exit 2) if it names none."""
    for form in get_args(Form):
        if value == form:
            return form
    if value is None:
        return None
    typer.echo(f"ERROR: --form must be one of {', '.join(get_args(Form))}", err=True)
    raise typer.Exit(code=2)


def check_form(form: Form, adapter: str, synthesizer: str | None) -> None:
    """Refuse a form the run cannot give, before the agent's code is loaded.

    Raises:
        ConfigError: The adapter, the synthesizer or an extra does not fit ``form``.
    """
    needed = _ADAPTERS.get(form)
    if needed is not None and adapter.partition(":")[0] not in needed:
        names = " or ".join(f"{name}:" for name in needed)
        raise ConfigError(f"--form {form} needs a {names} adapter")
    if form == "speech" and synthesizer is None:
        raise ConfigError("--form speech needs --synthesizer")
    if form != "speech" and synthesizer is not None:
        raise ConfigError(f"--form {form} speaks nothing, so leave out --synthesizer")
    if form == "image":
        require_pillow()
