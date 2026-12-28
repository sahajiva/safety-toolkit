# Changelog

All notable changes to `sahajiva-safety-toolkit-adapters-voice` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- New package, for testing voice agents with `--adapter voice:`.
- `livekit.livekit_agent` runs a LiveKit Agents agent in process: scenario tools
  replace the agent's own, its other tools run and are reported, a streaming
  speech recognizer hears spoken turns, and the agent's voice is kept. Needs the
  `[livekit]` extra. Tested with scripted models only, not with real providers.
