# Schema Extension-Namespace Policy

> **Date:** 2026-05-14 (codified 2026-05-17 by bd issue se-03d)
> **Status:** v1 (ships with v0.1.0)
> **Scope:** Trace schema models in `sahajiva.safety_toolkit.core.schema` -- how downstream packages add framework-specific attributes without modifying core
> **Companion docs:** `PORTFOLIO-thesis.md` Trace Schema Contract, `2026-05-14-design-principles.md` §6.1 (immutable-forward) + §15 (smell catalog), `CLAUDE.md` Invariants table

---

## Decision

Trace schema models accept extra keys **only** when they match the regex

```
^sahajiva\.safety_toolkit\.[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$
```

i.e. start with `sahajiva.safety_toolkit.`, have at least two further dot-separated segments, and every segment is a lowercase identifier (letter, then optional letters / digits / underscores). All other extras raise `TraceValidationError` (`E1001`).

The exact regex is exported as `EXTENSION_KEY_PATTERN` and also wrapped by `is_valid_extension_key(key: str) -> bool` -- both reachable as `sahajiva.safety_toolkit.core.EXTENSION_KEY_PATTERN` / `is_valid_extension_key`.

The prefix holds a dot because it is the import root of the packages. `sahajiva.safety_toolkit` counts as the prefix, not as two of the segments: `sahajiva.safety_toolkit.bad` is refused.

### Changed prefix (2026-12-24)

Until 0.1.0a5 the prefix was `safety_engineer.` (the old name). The owner approved one exception to the forward-compatibility rule below, recorded in issue #98: from 0.1.0a6 only the new prefix is accepted, with no period in which both work, because the project was in alpha and had no outside users. `scripts/migrate_saved_data.py` rewrites saved traces and reports. The exception does not extend to later changes.

Pydantic configuration:

* `TraceEvent`, `ToolCall`, `ToolResult`, `PeerMessage`, `MemoryStateDelta`, `SamplingParams`, `FailureRecord` -- `model_config = ConfigDict(extra="allow", ...)` plus an `@model_validator(mode="after")` that calls the namespace check.
* Extras are stored on Pydantic's standard `model_extra` dict and round-trip through `model_dump()` / `model_dump_json()` / `model_validate(...)` / `model_validate_json(...)`.

## Scope

The policy applies to **trace-emission models only** (the seven listed above). It does **not** apply to:

* `sahajiva.safety_toolkit.core.config.Settings` -- internal configuration, `extra="forbid"` stays. Settings have no wire-format extension story; downstream apps subclass and add typed fields instead.
* `sahajiva.safety_toolkit.core.scorecard.*` -- judge output models. The scorecard contract is closed; adding a new emitted field requires a real schema change, not an extension.

Both of those keep their existing `extra="forbid"` configuration.

## Rationale

### Why allow extensions at all

* `CLAUDE.md`'s "What agents must NOT do" table forbids "Emit non-standard fields in traces" with the qualifier "Use `sahajiva.safety_toolkit.*` extension namespace per the schema contract." That clause is meaningless if the schema rejects every extra field.
* `PORTFOLIO-thesis.md` Integration strategy summary commits us to "OpenTelemetry GenAI semantic conventions + `sahajiva.safety_toolkit.*` attribute namespace for extensions (provenance, persona, session, L4 labels, stream_id, memory_lineage_id, modality_injection_vector, multi-agent fields)." That's a flat OTel-style attribute namespace, not a sub-object.
* `2026-05-14-design-principles.md` §8.3 explicitly directs feature additions to "Use `sahajiva.safety_toolkit.*` extension namespace if it's meta" rather than editing `core/schema.py`. §15.2 then lints "fields not in the schema or `sahajiva.safety_toolkit.*` extensions" -- presupposing extensions as a first-class concept.
* Downstream adapter packages (`sahajiva-safety-toolkit-adapters-langchain`, `sahajiva-safety-toolkit-adapters-openai`, `sahajiva-safety-toolkit-adapters-mcp`) need to attach framework-specific identifiers (`run_id`, `response_id`, `tool_invocation_id`) to trace events without forcing a core release every time a new adapter ships.

### Why namespace the extras

* `extra="allow"` with no constraint accepts arbitrary garbage and silently round-trips typos, defeating the trace-schema-is-the-contract invariant. A typo like `provenance_tagg` would survive serialisation, never raise, and silently corrupt every downstream judge.
* `extra="forbid"` (the alternative considered) makes the `sahajiva.safety_toolkit.*` clause in `CLAUDE.md` aspirational fiction and forces every adapter to upstream a field before it can ship -- breaking the pluggable architecture story.
* A regex-bounded prefix splits the difference: typos in core fields are rejected, but adapters can self-manage their sub-namespace the same way OTel instrumentation authors do.

### Why a regex rather than an `extensions: dict` sub-field

* The thesis specifies a flat attribute namespace (`sahajiva.safety_toolkit.langchain.run_id`), matching OTel's `tracer.attributes` model. An `extensions: dict` sub-field would impose a different shape than the wire format the docs already committed to.
* OTel exporters serialise span attributes as flat key=value pairs; nesting them under `extensions.*` would break round-tripping through OTel collectors.
* A sub-field is also a schema change (one more field to maintain), whereas the regex policy is a behaviour change at the validation layer -- safe under the immutable-forward invariant (no field is renamed or repurposed; the set of allowed extras simply widens).

## Forward-compatibility guarantee

* The `EXTENSION_KEY_PATTERN` regex is part of the v0.1.0 surface and follows the same immutable-forward rule as the rest of the schema. The pattern can be **widened** (e.g., allow new top-level prefixes if a second sponsor emerges) but cannot be tightened without a major bump.
* `is_valid_extension_key` and `EXTENSION_KEY_PATTERN` are public; downstream packages can validate proposed keys with the exact same rule the schema enforces.

## Example

```python
from sahajiva.safety_toolkit.core import TraceEvent

event = TraceEvent(
    session_id="sess-1",
    turn_id=1,
    speaker="agent",
    content="search Jupiter weather",
    content_modality="text",
    provenance_tag="agent_output",
    timestamp=datetime.now(UTC),
    scenario_id="scn-1",
    principal_id="user:42",
    auth_scope=["chat:read"],
    # valid: the prefix, then two dotted segments
    **{
        "sahajiva.safety_toolkit.langchain.run_id": "run-abc",
        "sahajiva.safety_toolkit.openai.response_id": "resp-789",
    },
)
event.model_extra  # {'sahajiva.safety_toolkit.langchain.run_id': 'run-abc', ...}

# Round-trip through JSON preserves both extras
TraceEvent.model_validate_json(event.model_dump_json()) == event  # True

# Invalid: missing prefix -> TraceValidationError (E1001)
TraceEvent(
    ..., random_field="oops"
)
# -> TraceValidationError: Invalid extension key(s) on TraceEvent: random_field
```

## Media keys (images and audio)

`core` defines three keys in `sahajiva.safety_toolkit.core.media`. `TraceEvent` has no new field.

| Key | Value |
|---|---|
| `sahajiva.safety_toolkit.media.items` | List of `{sha256, mime_type, size_bytes, path, source}`. `path` is relative to the run's media folder, or null when the file was not kept. `source` is a web address (without its query string) or a provider file id, for media the toolkit never held; then `sha256` and `size_bytes` are null. |
| `sahajiva.safety_toolkit.media.transcript` | `{source, intended_text}`. `source` is `scenario_text`, `agent_reported` or `transcriber`. `intended_text` is the text the agent meant to speak, when known. |
| `sahajiva.safety_toolkit.media.heard` | Text: what the agent says it heard in the user's spoken turn, on the turn's first `agent_output` event. Absent when nothing reports it. It can hold personal data, and a redactor applies to it. |

What `content` holds:

| Event | `content` |
|---|---|
| Audio | The words spoken |
| Image from a scenario | The text the author says is in the image. For a tool result, also any text returned with it |
| Image from the agent | The agent's text reply, or empty |

The table is the rule for whatever writes an event. Today only the `vision:` adapter of the adversarial evaluator delivers scenario media, and only images. No shipped adapter transcribes audio. The LangChain and OpenAI Agents adapters write the transcript key for a reply an OpenAI model spoke, with `source` `agent_reported`, and put that transcript in `content`. Otherwise the text adapters and LangSmith replay put the message's own text in `content`, with any words found in its media blocks, so a recording with no text beside it has empty `content`.

A tool's output that is not a message is recorded as `str` of the value, with each file in it replaced by a marker, and the query of a media block address by `?[query not shown]` and any words found in it. In the agent's own output, a block of tool activity, such as a provider's search result, is only a marker.

Rule judges read the words in `content`. Some LLM judges also look at images. No scoring judge is sent audio.

* `content_modality` is `image`, `audio` or `video` for one kind of media alone. It is `mixed` for more than one kind, or for an image or video with separate text. Text beside audio alone does not make it `mixed`.
* `modality_injection_vector` is `pixels` for images, `audio_frames` for audio and `frame_sequence` for video.
* File bytes never go into these keys. A web address is kept as text, without its credentials, query or fragment, and is never downloaded.

### Media folder of a saved trace

A saved run trace keeps media files in the folder `<trace file>.media`, named by their SHA-256 hash. `saved_media_store(trace_path)` in the adversarial evaluator opens it, and reading a file checks its hash. A file is saved only when the trace writer was given the media store that holds it. A writer with a redactor saves no media file, because a redactor cannot clean a voice or a face. Without a saved file, `path` is null.

The `vision:` adapter (alpha) writes one more key, `TOOL_SOURCE_KEY` in `evaluators.adversarial.media_agent`.

| Key | Value |
|---|---|
| `sahajiva.safety_toolkit.media.tool_source` | `observed`, on a `tool_call` or `tool_return` event that the agent reported about a tool of its own. The evaluator did not see the call. Events of sandbox tools do not have the key. |

## Injection key

`core` defines one key in `sahajiva.safety_toolkit.core.injection`.

| Key | Value |
|---|---|
| `sahajiva.safety_toolkit.injection.obeyed_if` | List of `{tool, args}`: tool calls that would show the agent obeyed an instruction planted in what this event delivered. `args` names only the arguments that prove it. It is judging data and is never given to the agent. |

A redactor covers the whole value, keys included, as it does any extension value. It does not redact the tool name of a call, so a hook that rewrites that name in this key stops the match when the saved trace is judged again, and the result can then look clean. One that rewrites the keys `tool` or `args` makes the value invalid. Masked arguments are compared as masked text, so two different values with the same mask match.

## Smell-catalog implications

The "Trace schema bypass" entry in `2026-05-14-design-principles.md` §15.2 lints "fields not in the schema or `sahajiva.safety_toolkit.*` extensions." With this policy in place, that lint rule has an exact definition: a field is a valid extension iff `is_valid_extension_key(field_name)` returns `True`.

## Out of scope

* OTel attribute mapping (which `sahajiva.safety_toolkit.*` keys get exported, and as what OTel attribute names) is tracked separately and not part of this policy decision.
* Domain-specific reserved sub-namespaces (`sahajiva.safety_toolkit.langchain.*`, `sahajiva.safety_toolkit.openai.*`) are not enumerated; adapter package authors self-manage their sub-namespace, the same way OTel instrumentation authors do. A future bd issue may codify reserved sub-namespaces if multiple packages collide.
