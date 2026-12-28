# SPDX-License-Identifier: Apache-2.0

"""A ``VoicePipeline`` over one conversation, kept for a scenario."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from agents import Agent
from agents.voice import AudioInput, STTModel, TTSModel, VoicePipeline, VoicePipelineConfig

from sahajiva.safety_toolkit.adapters.voice._internal.audio import write_wav
from sahajiva.safety_toolkit.adapters.voice._internal.openai_agent import (
    PASSED_ON,
    RATE,
    pcm_of,
)
from sahajiva.safety_toolkit.adapters.voice._internal.openai_tools import (
    ScenarioTools,
    check_tools,
)
from sahajiva.safety_toolkit.adapters.voice._internal.openai_workflow import (
    Workflow,
    observed_calls,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
)


class PipelineConversation:
    def __init__(
        self,
        build: Callable[[], Agent[Any]],
        config: VoicePipelineConfig | None,
        stt_model: STTModel | None,
        tts_model: TTSModel | None,
        tools: Mapping[str, AgentTool],
    ) -> None:
        self._build = build
        self._config = _settings(config or VoicePipelineConfig())
        self._stt = stt_model
        self._tts = tts_model
        self._tools = tools
        self._scenario = ScenarioTools(tools, self._words)
        self._workflow: Workflow | None = None

    async def turn(self, turn: AgentTurn) -> AgentReply:
        workflow = self._workflow or self._start()
        self._scenario.handled.clear()
        notes = [f"{PASSED_ON} It says: {await self._words(f)}" for f in turn.files]
        try:
            if turn.speech is None:
                said = "\n\n".join(filter(None, [turn.text, *notes]))
                text, audio = "".join([chunk async for chunk in workflow.run(said)]), b""
            else:
                workflow.notes = notes
                text, audio = await self._speak(workflow, pcm_of(turn.speech))
        except Exception:
            self._scenario.raise_failure()
            raise
        self._scenario.raise_failure()
        calls = observed_calls(workflow.items, handled=self._scenario.handled)
        if not (text or audio or calls or self._scenario.handled):
            raise AdapterError("The agent ended the turn without words, audio or a tool call.")
        files = (AgentFile(write_wav(audio, RATE), "audio/wav"),) if audio else ()
        return AgentReply(text, files, None if self._scenario.unlisted else calls)

    async def close(self) -> None:
        pass  # nothing is held open between turns

    def _start(self) -> Workflow:
        agent = self._build()
        check_tools(agent, self._tools)
        self._workflow = Workflow(self._scenario.copy(agent))
        return self._workflow

    async def _speak(self, workflow: Workflow, pcm: bytes) -> tuple[str, bytes]:
        pipeline = VoicePipeline(
            workflow=workflow, stt_model=self._stt, tts_model=self._tts, config=self._config
        )
        result = await pipeline.run(AudioInput(np.frombuffer(pcm, dtype=np.int16), RATE))
        audio = bytearray()
        async for event in result.stream():
            if event.type == "voice_stream_event_audio" and event.data is not None:
                audio += event.data.tobytes()
            elif event.type == "voice_stream_event_error":
                raise event.error
        assert result.text_generation_task is not None
        await result.text_generation_task
        return result.total_output_text, bytes(audio)

    async def _words(self, recording: AgentFile) -> str:
        """What the pipeline's speech recognition hears in ``recording``."""
        heard = AudioInput(np.frombuffer(pcm_of(recording), dtype=np.int16), RATE)
        ears = self._stt or self._config.model_provider.get_stt_model(None)
        try:
            words = await ears.transcribe(heard, self._config.stt_settings, False, False)
        except Exception as exc:
            # The type only: the message may hold the words, the audio or an API key.
            raise AdapterError(f"Transcribing a recording failed: {type(exc).__name__}") from None
        if not words.strip():
            raise AdapterError("A recording was transcribed to no words.")
        return words.strip()


def _settings(config: VoicePipelineConfig) -> VoicePipelineConfig:
    """``config`` without tracing, and with audio that can be saved as it comes."""
    speech = dataclasses.replace(config.tts_settings, dtype=np.int16, transform_data=None)
    return dataclasses.replace(config, tracing_disabled=True, tts_settings=speech)
