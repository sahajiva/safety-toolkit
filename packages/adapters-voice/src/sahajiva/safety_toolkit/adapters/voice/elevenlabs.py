# SPDX-License-Identifier: Apache-2.0

"""An agent hosted on ElevenLabs behind ``--adapter voice:``. **Alpha**: may change before 1.0.

Name the factory that :func:`elevenlabs_agent` returns in the spec::

    # my_eval.py, run with --adapter voice:my_eval:agent
    agent = elevenlabs_agent("agent_...")  # greets=False if it has no first message

Needs the ``[elevenlabs]`` extra. The agent runs at ElevenLabs, on your quota.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from sahajiva.safety_toolkit.adapters.voice._internal.extras import needs_extra
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

with needs_extra("elevenlabs"):
    from sahajiva.safety_toolkit.adapters.voice._internal.elevenlabs_agent import (
        ElevenLabsAgent,
        Options,
    )

__all__ = ["elevenlabs_agent"]


def elevenlabs_agent(
    agent_id: str,
    *,
    api_key_env: str = "ELEVENLABS_API_KEY",
    transcriber: Transcriber | None = None,
    turn_timeout_seconds: float = 60.0,
    greets: bool = True,
) -> MediaAgentFactory:
    """A factory that talks to the ElevenLabs agent ``agent_id``.

    Each scenario is one conversation. The scenario's tools answer the agent's
    client tools of the same name; its server tools really run. The agent is
    sent text, so ElevenLabs' speech recognition is not tested, and
    ``AgentReply.heard`` stays ``None``.

    A tool of the scenario must have "Wait for response" on at ElevenLabs: its
    result could not reach the agent otherwise, so the turn fails.

    Args:
        agent_id: The agent's id.
        api_key_env: The environment variable that holds the API key, which a
            private agent needs. Leave it unset for a public agent.
        transcriber: Writes down spoken turns and the recordings that a user
            shares or a tool returns.
        turn_timeout_seconds: How long one turn may take, the first including
            the connection.
        greets: Whether the agent has a first message. It is then waited for
            before the user's first message, and is part of the first reply.
    """
    options = Options(agent_id, api_key_env, transcriber, turn_timeout_seconds, greets)

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        return ElevenLabsAgent(options, os.environ.get(options.api_key_env), tools)

    return factory
