# SPDX-License-Identifier: Apache-2.0

"""A new ``AgentSession`` that loads no model and calls no service of its own."""

from __future__ import annotations

from typing import Any, NamedTuple

from livekit.agents import NOT_GIVEN, AgentSession

from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer, Transcriber


class Options(NamedTuple):
    """The arguments of ``livekit_agent``."""

    llm: Any
    stt: Any
    tts: Any
    transcriber: Transcriber | None
    synthesizer: Synthesizer | None
    turn_timeout_seconds: float


def new_session(*, llm: Any, stt: Any, tts: Any) -> AgentSession[Any]:
    """A session for turns given by hand: what LiveKit would load by default is off."""
    return AgentSession(
        llm=llm,
        # A recognizer that cannot stream needs a voice detector inside a session.
        stt=stt if stt is not None and stt.capabilities.streaming else NOT_GIVEN,
        tts=tts,
        vad=None,
        turn_handling={
            "turn_detection": "manual",
            "interruption": {"enabled": False, "resume_false_interruption": False},
            "preemptive_generation": {"enabled": False},
        },
        user_away_timeout=None,
        aec_warmup_duration=None,
    )
