# Changelog

All notable changes to `sahajiva-safety-toolkit-evaluators-persona-driven` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0a7] - 2027-01-01

### Added

- Reports list `sessions_media_not_examined` and
  `sessions_received_media_not_examined`: sessions where the agent produced or
  received images or audio. The persona judges read words only. Markdown and
  table output show each count when it is not zero. An older report loads with
  `null`: not recorded.
- Media from the agent that cannot be read does not stop the run. The words are
  judged, the session is listed and a warning is logged.
- A reply that holds only media counts as output.
- `--adapter vision:<module>:<factory>` (alpha) runs an image agent. It needs
  `--allow-real-tools`. The personas send no images, and only words are judged.
- `--adapter voice:<module>:<factory>` (alpha) runs a voice agent, also with
  `--allow-real-tools`. `--synthesizer` speaks the personas' turns,
  `--transcriber` writes down what the agent says and `--speech-cache` keeps the
  audio. These calls may cost money. Only words are judged.
- A driver with `prepare_turn` says which events a user turn is recorded as.
  Returning none is an adapter error.
- The command warns when the agent's tool calls could not be seen in a session.

## [0.1.0a6] - 2026-12-25

### Renamed

- **Breaking: renamed.** The product is now Safety Toolkit. `0.1.0a6` is the
  first release as `sahajiva-safety-toolkit-evaluators-persona-driven`;
  `0.1.0a5` was the last under the
  old name `safety-engineer-evaluators-persona-driven`, which stays on PyPI
  and gets no new versions. Import it as
  `sahajiva.safety_toolkit.evaluators.persona_driven`.
- The command is `safety-toolkit eval persona-driven`.
- The entries below use the new names, also for what was released before.

First published as `0.1.0a5`, on 2026-12-23. This changelog starts here: it summarises
what the package contains today, not how it got there. Alpha: Python APIs and
command lines may change before 1.0.

### Added

- `PersonaDrivenRunner`, which runs a simulated persona against an agent over
  many sessions, judges each session and aggregates across them.
- `safety-toolkit eval persona-driven`, registered into the `safety-toolkit`
  command from `sahajiva-safety-toolkit-evaluators-adversarial` (install that package
  to get the command). The only judge kind today is `rule`. It drives the
  agent with the adversarial evaluator's drivers, with the same
  `--allow-real-tools` and `--real-tool` rules.
- `PersonaDrivenRunner.with_driver`. A turn with no agent output raises
  `AdapterError`.
