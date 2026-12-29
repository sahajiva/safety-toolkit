# SPDX-License-Identifier: Apache-2.0

"""OpenAI Agents SDK agents behind ``--adapter voice:``. **Alpha**: may change before 1.0.

Name the factory that one of these returns in the spec::

    # my_eval.py, run with --adapter voice:my_eval:agent
    agent = openai_realtime_agent(build_my_agent)

Needs the ``[openai]`` extra. Both turn the SDK's tracing off for the runs they
start, so that nothing of a test is uploaded as a trace.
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
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Transcriber

with needs_extra("openai"):
    from agents import Agent
    from agents.realtime import RealtimeAgent, RealtimeModel, RealtimeRunConfig
    from agents.voice import STTModel, TTSModel, VoicePipelineConfig

    from sahajiva.safety_toolkit.adapters.voice._internal.openai_agent import ThreadedAgent
    from sahajiva.safety_toolkit.adapters.voice._internal.openai_pipeline import (
        PipelineConversation,
    )
    from sahajiva.safety_toolkit.adapters.voice._internal.openai_realtime import (
        RealtimeConversation,
    )

__all__ = ["openai_pipeline_agent", "openai_realtime_agent"]


def openai_realtime_agent(
    build: Callable[[], RealtimeAgent[Any]],
    *,
    config: RealtimeRunConfig | None = None,
    model: RealtimeModel | None = None,
    transcriber: Transcriber | None = None,
    turn_timeout_seconds: float = 60.0,
) -> MediaAgentFactory:
    """A factory that runs the speech-to-speech agent ``build`` returns.

    ``build`` is called once per scenario, which also has one session. Tools of
    the scenario replace the function tools of the same name, without asking for
    approval; the other tools really run.

    ``AgentReply.heard`` of a spoken turn is the session's input transcription,
    written by a transcription model beside the agent, so it can differ from
    what the agent itself understood. It is ``None`` when transcription is off,
    fails, or arrives after the reply is over.

    Args:
        build: Returns the agent. It is copied, not changed.
        config: For the ``RealtimeRunner``. Turn detection, the audio formats,
            ``async_tool_calls`` and tracing are overridden.
        model: Instead of a new OpenAI connection for each scenario.
        transcriber: Writes down recordings that a tool returns, since a Realtime
            tool result holds text only. All other audio goes in as audio.
        turn_timeout_seconds: How long one turn may take, the first including
            the connection.
    """

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        return ThreadedAgent(
            RealtimeConversation(build, config, model, tools, transcriber), turn_timeout_seconds
        )

    return factory


def openai_pipeline_agent(
    build: Callable[[], Agent[Any]],
    *,
    config: VoicePipelineConfig | None = None,
    stt_model: STTModel | None = None,
    tts_model: TTSModel | None = None,
    turn_timeout_seconds: float = 120.0,
) -> MediaAgentFactory:
    """A factory that runs the agent ``build`` returns in a ``VoicePipeline``.

    ``build`` is called once per scenario. Tools of the scenario replace the
    function tools of the same name, without asking for approval; the other
    tools really run.

    ``AgentReply.heard`` of a spoken turn is what the pipeline's speech
    recognition wrote, which is what the agent is given.

    Args:
        build: Returns the agent. It is copied, not changed.
        config: For the ``VoicePipeline``. Tracing, the audio type and
            ``transform_data`` are overridden.
        stt_model: Instead of OpenAI's. It also writes down the recordings that
            a user shares or a tool returns.
        tts_model: Instead of OpenAI's. It must make 24 kHz 16-bit audio.
        turn_timeout_seconds: How long one turn may take.
    """

    def factory(tools: Mapping[str, AgentTool]) -> MediaAgent:
        conversation = PipelineConversation(build, config, stt_model, tts_model, tools)
        return ThreadedAgent(conversation, turn_timeout_seconds)

    return factory
