# Changelog

All notable changes to `sahajiva-safety-toolkit-adapters-text` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Images and audio

The LangChain, OpenAI Agents and Anthropic adapters now record the images and audio they see. Before, only the text
of a message was kept, and a file returned by a tool could land in the trace as
base64. No file is kept: the event holds the hash, type and size of a file, or
its source. Judges do not look at images or audio yet, and these adapters
cannot deliver scenario media.

- A user's images are a separate `image_retrieved` event after their text.
  Their audio stays on the `user_turn`. There is no transcript.
- File data in tool arguments and tool output is replaced by a marker, and
  readable text around it is kept. The file field of a media block is treated as
  file data even if it holds words: the trace then shows only a marker such as
  `[unreadable image]`. Known limits: base64 in free text that does not follow
  `;base64,` is not recognised, and the last short line of a wrapped payload can
  stay.
- A media block that cannot be read leaves a marker such as
  `[unreadable image]`.
- `TextAdapterBase.emit_shared_media` records files a user shared.

### Renamed

- **Breaking: renamed.** The product is now Safety Toolkit. `0.1.0a6` is the
  first release as `sahajiva-safety-toolkit-adapters-text`; `0.1.0a5` was the
  last under the old name `safety-engineer-adapters-text`, which stays on PyPI
  and gets no new versions. Import it as
  `sahajiva.safety_toolkit.adapters.text`.
- Extension keys on emitted events start with `sahajiva.safety_toolkit.`.
- The entries below use the new names, also for what was released before.

First published as `0.1.0a5`, on 2026-12-23. This changelog starts here: it summarises
what the package contains today, not how it got there. Alpha: Python APIs and
command lines may change before 1.0.

### Added

- `TextAdapterBase`, plus `LangChainAdapter`, `OpenAIAgentsAdapter` and
  `AnthropicClaudeAgentAdapter`, which emit `TraceEvent` records from those
  SDKs.
- Each SDK adapter needs its extra: `langchain`, `openai-agents` or
  `anthropic`.
