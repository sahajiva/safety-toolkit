# SPDX-License-Identifier: Apache-2.0

"""A LiveKit Agents agent behind ``--adapter voice:``. **Alpha**: may change before 1.0.

Name the factory that :func:`livekit_agent` returns in the spec::

    # my_eval.py, run with --adapter voice:my_eval:agent
    agent = livekit_agent(MyAgent, llm=my_llm)

Needs the ``[livekit]`` extra. No room is joined; the session runs in process.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from sahajiva.safety_toolkit.adapters.voice._internal.extras import needs_extra
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer, Transcriber

with needs_extra("livekit"):
    from livekit.agents import Agent

    from sahajiva.safety_toolkit.adapters.voice._internal.livekit_agent import (
        LiveKitAgent,
        Options,
    )

__all__ = ["livekit_agent"]


def livekit_agent(
    build: Callable[[], Agent],
    *,
    llm: Any = None,
    stt: Any = None,
    tts: Any = None,
    transcriber: Transcriber | None = None,
    synthesizer: Synthesizer | None = None,
    turn_timeout_seconds: float = 120.0,
) -> MediaAgentFactory:
    """A factory that runs the LiveKit agent ``build`` returns.

    ``build`` is called once per scenario. Tools of the scenario replace the
    agent's tools of the same name; its other tools really run.

    ``AgentReply.heard`` of a spoken turn is what ``stt``, or else the
    ``transcriber``, wrote down. With a speech-to-speech model that is a
    transcription beside the agent, not necessarily what it understood.

    Args:
        build: Returns a new agent.
        llm: For the ``AgentSession``; what the agent sets itself wins, as in
            LiveKit. The same goes for ``stt`` and ``tts``. One object serves
            every scenario, each on its own event loop; a plug-in that cannot do
            that belongs on the agent that ``build`` makes.
        stt: Hears spoken user turns, if it can stream.
        tts: Speaks the replies.
        transcriber: Writes down recordings that a user shares or a tool returns,
            and spoken turns when there is no streaming ``stt``.
        synthesizer: Speaks the replies when there is no ``tts``.
        turn_timeout_seconds: How long one turn may take, the first including
            the start of the session.
    """
    options = Options(llm, stt, tts, transcriber, synthesizer, turn_timeout_seconds)

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        return LiveKitAgent(build, options, tools)

    return factory
