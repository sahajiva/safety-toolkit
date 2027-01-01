# Changelog

All notable changes to `sahajiva-safety-toolkit-adapters-voice` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0a7] - 2027-01-01

### Added

- The LiveKit, OpenAI, Gemini and Claude helpers report the words of a spoken
  turn in `AgentReply.heard`, where their SDK or transcriber gives them.
- New package, for testing voice agents with `--adapter voice:`.
- `livekit.livekit_agent` runs a LiveKit Agents agent in process: scenario tools
  replace the agent's own, its other tools run and are reported, a streaming
  speech recognizer hears spoken turns, and the agent's voice is kept. Needs the
  `[livekit]` extra. Tested with scripted models only, not with real providers.
- `openai_agents.openai_realtime_agent` and `openai_pipeline_agent` run OpenAI
  Agents SDK voice agents, speech to speech or through `VoicePipeline`. The SDK's
  trace upload is off for their runs. Needs the `[openai]` extra.
- `gemini_live.gemini_live_agent` runs agents built on the Gemini Live API. Needs
  the `[gemini]` extra.
- `claude.claude_agent` runs a tool loop on the Claude Messages API, with speech
  transcribed before the model and synthesized after it. Needs the `[anthropic]`
  extra.
- `elevenlabs.elevenlabs_agent` tests an agent hosted on ElevenLabs over its
  WebSocket API. Needs the `[elevenlabs]` extra. It waits for the agent's first
  message (`greets=False` for an agent without one), and needs "Wait for
  response" on each tool of a scenario.
- A helper that could not see every call reports those it saw and sets
  `AgentReply.calls_complete` to false.
- All of these were tested only against scripted stand-ins, not real providers.
