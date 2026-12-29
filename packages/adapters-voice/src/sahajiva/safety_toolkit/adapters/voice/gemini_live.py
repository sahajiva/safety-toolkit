# SPDX-License-Identifier: Apache-2.0

"""An agent built on the Gemini Live API behind ``--adapter voice:``. **Alpha**: may change
before 1.0.

Name the factory that :func:`gemini_live_agent` returns in the spec::

    # my_eval.py, run with --adapter voice:my_eval:agent
    agent = gemini_live_agent("<live model>", my_live_config)

Needs the ``[gemini]`` extra.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sahajiva.safety_toolkit.adapters.voice._internal.extras import needs_extra
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

with needs_extra("gemini"):
    import google.genai as genai
    from google.genai import types

    from sahajiva.safety_toolkit.adapters.voice._internal.gemini_agent import GeminiLiveAgent
    from sahajiva.safety_toolkit.adapters.voice._internal.gemini_config import LiveSetup

__all__ = ["gemini_live_agent"]


def gemini_live_agent(
    model: str,
    config: types.LiveConnectConfig | Mapping[str, Any],
    *,
    transcriber: Transcriber | None = None,
    client: genai.Client | None = None,
    turn_timeout_seconds: float = 60.0,
) -> MediaAgentFactory:
    """A factory that talks to ``model`` with the config of your agent.

    One Live session serves each scenario. A declared function that the scenario
    has is answered by the scenario's tool; any other is not run.

    ``AgentReply.heard`` of a spoken turn is the session's input transcription.
    A transcription model beside the agent writes it, so it can differ from what
    the agent itself understood.

    Args:
        model: A Live model.
        config: The ``LiveConnectConfig`` of your agent, or the same as a dict,
            with its instructions and function declarations. It is not changed.
            The copy that is sent has input and output transcription on and
            automatic activity detection off, so that each turn's end can be marked.
        transcriber: Writes down recordings that a user shares or a tool returns; the
            agent gets the words. Spoken turns go in as audio.
        client: Makes the connections. By default ``genai.Client()``, which
            takes its key from the environment.
        turn_timeout_seconds: How long one turn may take, the first including
            connecting.

    Raises:
        ConfigError: The config has a tool whose functions cannot be listed.
    """
    setup = LiveSetup.of(config)

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        return GeminiLiveAgent(model, setup, client, tools, turn_timeout_seconds, transcriber)

    return factory
