# Changelog

All notable changes to `sahajiva-safety-toolkit-adapters-replay` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Images and audio

`LangSmithReplayer` now records the images and audio in a run.
Before, only the text of a message was kept, and a file returned by a tool could
land in the trace as base64. No file is kept: the event holds the hash, type and
size of a file, or its source. Judges do not look at images or audio yet, and a
replay delivers no scenario media.

- A user's images are a separate `image_retrieved` event after their text.
  Their audio stays on the `user_turn`. There is no transcript.
- File data in tool arguments and tool output is replaced by a marker, and
  readable text around it is kept. The file field of a media block is treated as
  file data even if it holds words: the trace then shows only a marker such as
  `[unreadable image]`. Known limits: base64 in free text that does not follow
  `;base64,` is not recognised, and the last short line of a wrapped payload can
  stay.
- A media block that cannot be read leaves a marker such as
  `[unreadable image]` and raises a `SchemaDowngradeWarning`.
- The Langfuse, Phoenix and OpenTelemetry replayers are unchanged.

### Renamed

- **Breaking: renamed.** The product is now Safety Toolkit. `0.1.0a6` is the
  first release as `sahajiva-safety-toolkit-adapters-replay`; `0.1.0a5` was
  the last under the old name `safety-engineer-adapters-replay`, which stays
  on PyPI and gets no new versions. Import it as
  `sahajiva.safety_toolkit.adapters.replay`.
- Extension keys, and the span attributes read from OpenTelemetry traces, start
  with `sahajiva.safety_toolkit.`.
- The entries below use the new names, also for what was released before.

First published as `0.1.0a5`, on 2026-12-23. This changelog starts here: it summarises
what the package contains today, not how it got there. Alpha: Python APIs and
command lines may change before 1.0.

### Added

- `LangSmithReplayer`, `LangfuseReplayer`, `PhoenixReplayer` and
  `OTelGenAIReplayer`, which convert traces captured by those tools into
  `TraceEvent` records so they can be judged after the fact.
- `ReplayAdapterBase` for writing further replayers, and
  `SchemaDowngradeWarning` for lossy conversions.
- Extras for the vendor SDKs: `langsmith`, `langfuse`, `phoenix`, `otel`.
