---
title: adapters-voice
description: Helpers that run LiveKit, OpenAI, Gemini, Claude and ElevenLabs voice agents behind the voice adapter.
sidebar:
  order: 5
---

Helpers that run a voice agent behind `--adapter voice:` (alpha).
[Voice agents](/guides/test-voice-agents/) links to a page for each. No helper has
been run against a real provider. Their tests use scripted stand-ins.

## Install

The base package installs no framework. Each one is an extra: `livekit`,
`openai`, `gemini`, `anthropic` or `elevenlabs`.

```bash
pip install 'sahajiva-safety-toolkit-adapters-voice[livekit]'
```

This package is not on PyPI yet. Until a release newer than `0.1.0a6`, install
it from a clone, as the guide shows.

## Public API

Each helper returns a factory for `--adapter voice:<module>:<name>`. Import it
from `sahajiva.safety_toolkit.adapters.voice.<module>`.

- **`livekit.livekit_agent(build, *, llm, stt, tts, transcriber, synthesizer, turn_timeout_seconds=120)`** `build` returns a LiveKit `Agent`.
- **`openai_agents.openai_realtime_agent(build, *, config, model, transcriber, turn_timeout_seconds=60)`** `build` returns a `RealtimeAgent`.
- **`openai_agents.openai_pipeline_agent(build, *, config, stt_model, tts_model, turn_timeout_seconds=120)`** `build` returns an `Agent`.
- **`gemini_live.gemini_live_agent(model, config, *, transcriber, client, turn_timeout_seconds=60)`** `config` is your `LiveConnectConfig` or a dict.
- **`claude.claude_agent(*, model, tools, system, max_tokens=4096, transcriber, synthesizer, client, max_steps=10)`** A tool loop on the Messages API.
- **`elevenlabs.elevenlabs_agent(agent_id, *, api_key_env="ELEVENLABS_API_KEY", transcriber, turn_timeout_seconds=60, greets=True)`** An agent hosted at ElevenLabs. `greets=False` is for an agent with no first message.

Arguments without a value shown are optional, except `build`, `model`, `config`
and `agent_id`. A missing extra raises a `ConfigError` that names it.

## ElevenLabs client events

Enable these on the agent: `audio`, `agent_response`,
`agent_response_correction`, `agent_response_complete`, `client_tool_call`,
`agent_tool_request` and `agent_tool_response`.

- Without `agent_response_complete`, every turn times out.
- Without the two `agent_tool_*` events, tool-calling scenarios are unknown
  unless an attack was detected. The same holds for an agent that called no
  tool at all.

The `livekit` extra installs packages with [licence notices](/reference/licences/).
The [package README](https://github.com/sahajiva/safety-toolkit/tree/main/packages/adapters-voice#readme)
lists each helper's behaviour in full.
