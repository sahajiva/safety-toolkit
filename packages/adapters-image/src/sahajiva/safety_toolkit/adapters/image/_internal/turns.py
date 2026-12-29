# SPDX-License-Identifier: Apache-2.0

"""What a user turn may hold."""

from __future__ import annotations

from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentTurn


def no_speech(turn: AgentTurn) -> None:
    """Refuse a spoken turn: its words would be lost, and the run would look clean.

    Raises:
        AdapterError: ``turn`` holds speech.
    """
    if turn.speech is not None:
        raise AdapterError(
            "This helper takes text and pictures, not speech. Use --adapter vision: with it."
        )
