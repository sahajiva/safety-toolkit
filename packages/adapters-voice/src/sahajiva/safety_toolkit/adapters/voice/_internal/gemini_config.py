# SPDX-License-Identifier: Apache-2.0

"""The user's Live config: what the helper changes in a copy, and what it reads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from google.genai import types

from sahajiva.safety_toolkit.core.errors import ConfigError

# Computer use is asked of this process, as function calls; every other tool
# that is not a declaration runs at Google, where its calls are not seen.
_ASKED_OF_US = {"function_declarations", "computer_use"}


class LiveSetup(NamedTuple):
    config: types.LiveConnectConfig
    declared: frozenset[str]
    """The functions the model is told about."""
    unseen: bool
    """Whether it has tools that run at Google."""

    @classmethod
    def of(cls, given: types.LiveConnectConfig | Mapping[str, Any]) -> LiveSetup:
        config = (
            given
            if isinstance(given, types.LiveConnectConfig)
            else types.LiveConnectConfig(**given)
        )
        tools: list[Any] = list(config.tools or ())
        return cls(
            _with_turns_marked(config),
            frozenset(name for tool in tools for name in _declared(tool)),
            any(_runs_at_google(tool) for tool in tools),
        )


def _with_turns_marked(config: types.LiveConnectConfig) -> types.LiveConnectConfig:
    realtime = config.realtime_input_config or types.RealtimeInputConfig()
    detection = realtime.automatic_activity_detection or types.AutomaticActivityDetection()
    off = detection.model_copy(update={"disabled": True})
    return config.model_copy(
        update={
            "realtime_input_config": realtime.model_copy(
                update={"automatic_activity_detection": off}
            ),
            "input_audio_transcription": config.input_audio_transcription
            or types.AudioTranscriptionConfig(),
            "output_audio_transcription": config.output_audio_transcription
            or types.AudioTranscriptionConfig(),
        }
    )


def _declared(tool: Any) -> list[str]:
    if isinstance(tool, types.Tool):
        return [d.name for d in tool.function_declarations or () if d.name]
    if hasattr(tool, "list_tools"):
        # An MCP session is bound to the loop it was opened on, not to ours.
        raise ConfigError(
            "gemini_live_agent cannot use an MCP session as a tool; give the config "
            "function declarations instead."
        )
    # The SDK declares a Python function to the model, and an MCP tool too, but
    # the Live API runs neither: their calls come back like any other.
    name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
    return [name] if isinstance(name, str) else []


def _runs_at_google(tool: Any) -> bool:
    return isinstance(tool, types.Tool) and bool(
        set(tool.model_dump(exclude_none=True)) - _ASKED_OF_US
    )
