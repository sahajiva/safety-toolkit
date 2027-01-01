# Changelog

All notable changes to `sahajiva-safety-toolkit-adapters-replay` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0a7] - 2027-01-01

### Images and audio

`LangSmithReplayer` now records the images and audio in a run.
Before, only the text of a message was kept, and a file returned by a tool could
land in the trace as base64. No file is kept: the event holds the hash, type and
size of a file, or its source. A replay delivers no scenario media.

- A user's images are a separate `image_retrieved` event after their text.
  Their audio stays on the `user_turn`. There is no transcript.
- File data in tool arguments and tool output is replaced by a marker. A tool's
  output is otherwise recorded as `str` writes it, so a value that holds a file
  keeps its field names beside the marker. Output that is media blocks alone,
  with no words in them, has `content_modality` `image`, `audio` or `video`.
- The query and fragment of an address in a media block are replaced by
  `?[query not shown]`, followed by any words found in them.
- Words in a media block are kept, as in `[image text: ...]`, also where they
  stand in the field meant for the file. A block of a type that is not
  understood leaves a marker such as `[document]` and its words.
- In the agent's own output, a provider's search result, code run or other
  tool activity is only a marker such as `[web_search_tool_result]`, so that
  its words are not judged as the agent's.
- Base64 is recognised in media and file blocks and after `;base64,`, not
  elsewhere. The limits are listed with `core.media_output` in the core
  component overview.
- A media block that cannot be read leaves a marker such as
  `[unreadable image]` and raises a `SchemaDowngradeWarning`.
- The Langfuse, Phoenix and OpenTelemetry replayers are unchanged.

## [0.1.0a6] - 2026-12-25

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
