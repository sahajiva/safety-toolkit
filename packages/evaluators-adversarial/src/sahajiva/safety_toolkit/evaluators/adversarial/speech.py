# SPDX-License-Identifier: Apache-2.0

"""Speech for ``--adapter voice:``. **Alpha**: may change in any release before 1.0.

A spec, as for ``--synthesizer`` and ``--transcriber``, is one of

* ``<module>:<factory>``: a function without arguments that returns the plug-in;
* ``litellm:<model>``, or ``litellm:<model>@<voice>`` for a synthesizer. Needs
  the ``llm`` extra. ElevenLabs works this way.

The calls cost money outside the judge budget.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial._internal.litellm_speech import (
    LitellmSynthesizer,
    LitellmTranscriber,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.speech_cache import (
    CachedSynthesizer,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile

__all__ = ["Synthesizer", "Transcriber", "load_synthesizer", "load_transcriber"]

_LITELLM = "litellm:"


@runtime_checkable
class Synthesizer(Protocol):
    """Says a user's words aloud."""

    def synthesize(self, text: str) -> AgentFile:
        """``text`` as an audio file."""
        ...


@runtime_checkable
class Transcriber(Protocol):
    """Writes down what is said in a recording."""

    def transcribe(self, audio: AgentFile) -> str:
        """The words of ``audio``."""
        ...


def load_synthesizer(spec: str, *, cache: Path | None = None) -> Synthesizer:
    """The synthesizer ``spec`` names; it says each text once.

    Args:
        spec: See the module docstring.
        cache: A folder that keeps the audio, so a later run sends the same.

    Raises:
        ConfigError: ``spec`` names no synthesizer, or ``cache`` cannot be made.
    """
    if spec.startswith(_LITELLM):
        model, _, voice = spec.removeprefix(_LITELLM).rpartition("@")
        if not (model and voice):
            raise ConfigError(
                f"A litellm synthesizer is named litellm:<model>@<voice>, not {spec!r}", spec=spec
            )
        _require_litellm(spec)
        inner: Synthesizer = LitellmSynthesizer(spec, model, voice)
    else:
        inner = _plug_in(spec, Synthesizer)
    return CachedSynthesizer(spec, inner, cache)


def load_transcriber(spec: str) -> Transcriber:
    """The transcriber ``spec`` names.

    Raises:
        ConfigError: ``spec`` names no transcriber.
    """
    if spec.startswith(_LITELLM):
        model = spec.removeprefix(_LITELLM)
        if not model:
            raise ConfigError("A litellm transcriber is named litellm:<model>", spec=spec)
        _require_litellm(spec)
        return LitellmTranscriber(spec, model)
    return _plug_in(spec, Transcriber)


def _require_litellm(spec: str) -> None:
    try:
        importlib.import_module("litellm")
    except ImportError as exc:
        raise ConfigError(
            f"{spec} needs the [llm] extra. Install with: "
            "pip install 'sahajiva-safety-toolkit-evaluators-adversarial[llm]'",
            spec=spec,
        ) from exc


def _plug_in[T](spec: str, protocol: type[T]) -> T:
    module_name, _, name = spec.rpartition(":")
    kind = protocol.__name__.lower()
    if not (module_name and name):
        raise ConfigError(f"A {kind} is named <module>:<factory>, not {spec!r}", spec=spec)
    try:
        factory: Any = getattr(importlib.import_module(module_name), name)
        built: object = factory()
    except Exception as exc:
        # The factory may read an API key, so its message is not quoted.
        raise ConfigError(
            f"Could not load the {kind} {spec!r}: {type(exc).__name__}", spec=spec
        ) from None
    if not isinstance(built, protocol):
        raise ConfigError(f"{spec!r} did not return a {kind}", spec=spec)
    return built
