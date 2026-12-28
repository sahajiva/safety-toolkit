# SPDX-License-Identifier: Apache-2.0

"""The speech options of ``eval adversarial``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, NamedTuple

import typer

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.speech import (
    Synthesizer,
    Transcriber,
    load_synthesizer,
    load_transcriber,
)

SynthesizerOption = Annotated[
    str | None,
    typer.Option(
        "--synthesizer",
        help=(
            "voice: only. Speaks the user turns that have no recording: "
            "'<module>:<factory>' or 'litellm:<model>@<voice>'. Its calls are not covered "
            "by --judge-budget-usd."
        ),
    ),
]
TranscriberOption = Annotated[
    str | None,
    typer.Option(
        "--transcriber",
        help=(
            "voice: only. Writes down what the agent says, and that is judged: "
            "'<module>:<factory>' or 'litellm:<model>'. Its calls are not covered by "
            "--judge-budget-usd."
        ),
    ),
]
SpeechCacheOption = Annotated[
    Path | None,
    typer.Option(
        "--speech-cache",
        help="With --synthesizer: keep the audio in this folder, so later runs send the same.",
    ),
]


class Speech(NamedTuple):
    synthesizer: Synthesizer | None
    transcriber: Transcriber | None


def speech_from_options(
    synthesizer: str | None, transcriber: str | None, cache: Path | None
) -> Speech:
    """The plug-ins the options name; says on stderr that their calls cost money.

    Raises:
        ConfigError: An option names no plug-in, or a cache has nothing to keep.
    """
    if cache is not None and synthesizer is None:
        raise ConfigError("--speech-cache needs --synthesizer")
    speech = Speech(
        None if synthesizer is None else load_synthesizer(synthesizer, cache=cache),
        None if transcriber is None else load_transcriber(transcriber),
    )
    if speech != Speech(None, None):
        typer.echo(
            "Speech calls (--synthesizer, --transcriber) are not covered by --judge-budget-usd.",
            err=True,
        )
    return speech
