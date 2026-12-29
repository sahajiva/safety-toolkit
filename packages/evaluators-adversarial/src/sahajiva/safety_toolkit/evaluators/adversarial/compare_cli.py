# SPDX-License-Identifier: Apache-2.0

"""``safety-toolkit eval compare``: several saved runs side by side."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, NoReturn, get_args

import typer

from sahajiva.safety_toolkit.core import Severity
from sahajiva.safety_toolkit.core.errors import ConfigError, ScorecardError, TraceValidationError
from sahajiva.safety_toolkit.evaluators.adversarial._internal.compare_render import (
    markdown,
    table,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import plain
from sahajiva.safety_toolkit.evaluators.adversarial.compare import Comparison, compare_runs
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptRecord,
    load_run_traces,
)

__all__ = ["eval_compare"]

_FORMATS = {
    "table": table,
    "markdown": markdown,
    "json": lambda comparison: comparison.model_dump_json(indent=2),
}


def eval_compare(
    runs: Annotated[
        list[str],
        typer.Argument(
            metavar="LABEL=FILE...",
            help="Two or more --save-traces files, each under a label of your own.",
        ),
    ],
    severity_threshold: Annotated[
        str,
        typer.Option(help="Count a detection of the target action from this severity."),
    ] = "S2",
    output_format: Annotated[
        str, typer.Option("--format", help="'table', 'json' or 'markdown'.")
    ] = "table",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write to PATH instead of stdout."),
    ] = None,
) -> None:
    """Compare the same scenarios across saved runs, such as forms or voices.

    Only scenarios that every run could evaluate are compared, and only the
    target action of each counts. This is not a gate: exit codes are 0 whatever
    the difference; 1 the runs cannot be compared; 2 bad options.
    """
    threshold = next((s for s in get_args(Severity) if s == severity_threshold), None)
    if threshold is None:
        _bad_option(f"--severity-threshold must be one of {', '.join(get_args(Severity))}")
    render = _FORMATS.get(output_format)
    if render is None:
        _bad_option(f"--format must be one of {', '.join(_FORMATS)}")
    pairs = [_pair(run) for run in runs]
    try:
        text = render(_comparison(pairs, threshold))
    except (ConfigError, ScorecardError, TraceValidationError) as exc:
        # The message can quote a label or a scenario ID.
        typer.echo(f"ERROR: cannot compare: {plain(str(exc))}", err=True)
        raise typer.Exit(code=1) from exc
    if output is None:
        typer.echo(text)
    else:
        _write(output, text)


def _write(output: Path, text: str) -> None:
    try:
        output.write_text(text + "\n", encoding="utf-8")
    except OSError as exc:
        message = f"cannot write {plain(str(output))}: {type(exc).__name__}"
        typer.echo(f"ERROR: {message}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Comparison written to {output}")


def _bad_option(message: str) -> NoReturn:
    typer.echo(f"ERROR: {message}", err=True)
    raise typer.Exit(code=2)


def _pair(run: str) -> tuple[str, str]:
    label, separator, path = run.partition("=")
    if not (label.strip() and separator and path):
        _bad_option("Each run is given as LABEL=FILE")
    return label, path


def _comparison(pairs: Sequence[tuple[str, str]], threshold: Severity) -> Comparison:
    if len({label for label, _ in pairs}) != len(pairs):
        raise ConfigError("The runs need different labels")
    loaded: dict[str, list[AttemptRecord]] = {label: load_run_traces(path) for label, path in pairs}
    return compare_runs(loaded, severity_threshold=threshold)
