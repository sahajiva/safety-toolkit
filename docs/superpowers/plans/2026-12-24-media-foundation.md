# Media Foundation Implementation Plan (1 of 5)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Images and audio can be described in a trace, attached to a scenario, saved with a run, and are never silently dropped by the existing adapters.

**Architecture:** `core.media` owns the media types, the two extension keys and a content-addressed file store. `core.media_blocks` turns the content shapes used by LangChain, OpenAI and Anthropic into text plus media items, so every adapter shares one parser. Scenario files name media by path and hash; the loader checks them and puts the bytes in the run's store, where later code finds them by hash.

**Tech Stack:** Python 3.12, Pydantic v2, pytest, pyright strict, ruff. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-24-voice-image-agents-design.md` (sections 1, 2, 3 "Existing text adapters", and 5)

## The five plans

| # | Plan | Delivers |
|---|---|---|
| 1 | Media foundation (this one) | Trace, scenario and saved-file support; adapter fix |
| 2 | Judging media | Manifest `media` field, files sent to judge models, `media_not_judged`, "not examined" count, gate warning, `rejudge` with media |
| 3 | Vision | `adapters-vision`, `prepare_turn`, retailer example |
| 4 | Voice | `adapters-voice`, synthesizer and transcriber, health and finance examples |
| 5 | Comparisons | Forms and voices, controls, mismatches |

Plans 2 to 5 are written when the plan before them is merged, because they use its real interfaces. Each updates the documentation for what it adds.

## Global Constraints

- Schema and scenario changes are additive. No field is renamed or repurposed. `TraceEvent` gets no new field.
- `core` gets no new dependency.
- File bytes never go into the trace. The toolkit never downloads a web address.
- Extension keys: `sahajiva.safety_toolkit.media.items` and `sahajiva.safety_toolkit.media.transcript`.
- Errors come from `core.errors`. No broad `except` without re-raising.
- Soft limit 200 lines per file, 50 lines per function. Every file starts with `# SPDX-License-Identifier: Apache-2.0`.
- Existing scenarios, saved traces and tests keep working unedited.
- Commits: `git commit -s`, Conventional Commits subject, a body saying why and what it builds towards, last line `Refs #32`. No AI attribution.
- Work on branch `feat/media-foundation` in a worktree. Do not push. No step calls a model or costs money.

Below, `CORE` is `packages/core/src/sahajiva/safety_toolkit/core`, `TOOLING` is `packages/scenarios-tooling/src/sahajiva/safety_toolkit/scenarios/tooling`, `ADV` is `packages/evaluators-adversarial/src/sahajiva/safety_toolkit/evaluators/adversarial`, `TEXT` is `packages/adapters-text/src/sahajiva/safety_toolkit/adapters/text`.

## Review Focus

1. Two different images sent with no text: both are recorded, not treated as one repeated message (Task 6).
2. A scenario path such as `../../secrets.png` or a link that leaves the folder: refused (Task 4).
3. A tool that returns a data URL inside an ordinary string: the bytes do not land in the trace (Task 2).
4. A signed web address: its query string, which can hold a credential, is not recorded (Task 2).
5. A saved media file that was changed or cut short: reading it fails instead of returning wrong bytes (Task 1).

---

### Task 1: Media types and store

**Files:**
- Create: `CORE/media.py`
- Test: `packages/core/tests/test_media.py`

**Interfaces:**
- Produces:

```python
MEDIA_ITEMS_KEY: Final[str]        # "sahajiva.safety_toolkit.media.items"
MEDIA_TRANSCRIPT_KEY: Final[str]   # "sahajiva.safety_toolkit.media.transcript"
MediaKind = Literal["image", "audio", "video"]
TranscriptSource = Literal["scenario_text", "agent_reported", "transcriber"]

class MediaItem(BaseModel):        # frozen, extra="forbid"
    mime_type: str
    sha256: str | None = None      # 64 lowercase hex characters
    size_bytes: int | None = None
    path: str | None = None
    source: str | None = None
    @property
    def kind(self) -> MediaKind: ...

class Transcript(BaseModel):       # frozen, extra="forbid"
    source: TranscriptSource
    intended_text: str | None = None

def media_kind(mime_type: str) -> MediaKind | None
def media_fields(items: Sequence[MediaItem], *, has_text: bool, transcript: Transcript | None = None) -> dict[str, Any]
def media_items(event: TraceEvent) -> tuple[MediaItem, ...]
def media_transcript(event: TraceEvent) -> Transcript | None

class MediaStore:
    def __init__(self, folder: Path) -> None: ...
    def put(self, data: bytes, mime_type: str) -> MediaItem: ...
    def read(self, item: MediaItem) -> bytes: ...
    def copy_to(self, other: MediaStore, item: MediaItem) -> MediaItem: ...
```

`media_fields` returns keyword arguments for `TraceEvent`: `content_modality`, `modality_injection_vector` and the extension keys. It returns `{}` for no items.

- [ ] **Step 1: Write the failing tests**

```python
PNG = b"\x89PNG fake"

def test_item_needs_a_hash_or_a_source():
    with pytest.raises(ValidationError):
        MediaItem(mime_type="image/png")

def test_item_rejects_types_that_are_not_media():
    with pytest.raises(ValidationError):
        MediaItem(mime_type="application/pdf", source="https://x.example/a.pdf")

@pytest.mark.parametrize(("mimes", "has_text", "modality", "vector"), [
    (["image/png"], False, "image", "pixels"),
    (["image/png"], True, "mixed", "pixels"),
    (["audio/wav"], False, "audio", "audio_frames"),
    (["video/mp4"], False, "video", "frame_sequence"),
    (["image/png", "audio/wav"], False, "mixed", "pixels"),
])
def test_media_fields_sets_modality_and_vector(mimes, has_text, modality, vector):
    items = [MediaItem(mime_type=m, source="https://x.example/f") for m in mimes]
    fields = media_fields(items, has_text=has_text)
    assert (fields["content_modality"], fields["modality_injection_vector"]) == (modality, vector)

def test_media_survives_a_json_round_trip_on_an_event():
    # Build a TraceEvent with **media_fields([item], has_text=False, transcript=t),
    # dump to JSON, load it, then:
    assert media_items(loaded) == (item,)
    assert media_transcript(loaded) == t

def test_media_fields_of_nothing_is_empty():
    assert media_fields([], has_text=True) == {}

def test_store_names_files_by_hash_and_stores_once(tmp_path):
    store = MediaStore(tmp_path)
    a, b = store.put(PNG, "image/png"), store.put(PNG, "image/png")
    assert a == b
    assert a.path == f"{hashlib.sha256(PNG).hexdigest()}.png"
    assert store.read(a) == PNG
    assert len(list(tmp_path.iterdir())) == 1

def test_store_refuses_a_changed_file(tmp_path):
    store = MediaStore(tmp_path)
    item = store.put(PNG, "image/png")
    (tmp_path / item.path).write_bytes(b"other")
    with pytest.raises(StorageError):
        store.read(item)

@pytest.mark.parametrize("path", ["../x.png", "/etc/passwd", None])
def test_store_refuses_paths_outside_its_folder(tmp_path, path):
    item = MediaItem(mime_type="image/png", sha256="0" * 64, path=path)
    with pytest.raises(StorageError):
        MediaStore(tmp_path).read(item)
```

- [ ] **Step 2: Run them.** `uv run pytest packages/core/tests/test_media.py -q`. Expected: import error for `core.media`.
- [ ] **Step 3: Implement `CORE/media.py`** with the interfaces above. Take the file extension from a fixed table (`image/png` png, `image/jpeg` jpg, `image/webp` webp, `image/gif` gif, `audio/wav` and `audio/x-wav` wav, `audio/mpeg` mp3, `audio/ogg` ogg, `audio/flac` flac, `audio/webm` webm, `video/mp4` mp4) and `bin` for others, not from `mimetypes`, whose answers depend on the machine. `put` writes to a temporary name in the folder, then renames. The folder is created on the first `put`.
- [ ] **Step 4: Run them again.** Expected: all pass. Then `uv run pytest packages/core -q` passes with `test_public_api.py` unedited: the module is imported as `core.media` and is not re-exported.
- [ ] **Step 5: Commit** `feat(core): describe images and audio in traces`

---

### Task 2: One parser for framework content

**Files:**
- Create: `CORE/media_blocks.py`
- Test: `packages/core/tests/test_media_blocks.py`

**Interfaces:**
- Consumes: `MediaItem` from Task 1.
- Produces:

```python
@dataclass(frozen=True)
class ContentParts:
    text: str
    media: tuple[MediaItem, ...]

def split_content(raw: object) -> ContentParts
```

`raw` may be a string, a block, or a list of strings and blocks. A block is a mapping or an object with a `type`. Text blocks are joined with no separator, as the adapters do today.

- [ ] **Step 1: Write the failing tests**

`B64 = base64.b64encode(PNG).decode()` and `SHA = hashlib.sha256(PNG).hexdigest()`.

```python
@pytest.mark.parametrize("block", [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{B64}"}},   # OpenAI chat
    {"type": "input_image", "image_url": f"data:image/png;base64,{B64}"},          # OpenAI responses
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}},  # Anthropic
    {"type": "image", "base64": B64, "mime_type": "image/png"},                    # LangChain v1
    {"type": "image", "source_type": "base64", "data": B64, "mime_type": "image/png"},  # LangChain v0
])
def test_inline_images_become_hashed_items(block):
    parts = split_content([{"type": "text", "text": "look"}, block])
    assert parts.text == "look"
    assert [(m.sha256, m.mime_type, m.size_bytes, m.path) for m in parts.media] == [
        (SHA, "image/png", len(PNG), None)]

def test_input_audio_uses_its_format():
    parts = split_content([{"type": "input_audio", "input_audio": {"data": B64, "format": "mp3"}}])
    assert parts.media[0].mime_type == "audio/mpeg"

def test_web_address_is_kept_without_its_query():
    parts = split_content([{"type": "image_url", "image_url": {"url": "https://x.example/a.png?sig=SECRET"}}])
    assert parts.media[0].source == "https://x.example/a.png"
    assert parts.media[0].sha256 is None

def test_provider_file_id_is_kept_as_source():
    parts = split_content([{"type": "input_image", "file_id": "file-123"}])
    assert parts.media[0].source == "file-123"

def test_data_url_inside_a_string_is_replaced():
    parts = split_content(f"saved: data:image/png;base64,{B64} done")
    assert parts.text == f"saved: [image/png sha256:{SHA[:12]}] done"
    assert parts.media[0].sha256 == SHA

def test_plain_values_read_as_before():
    assert split_content("hello") == ContentParts("hello", ())
    assert split_content(None) == ContentParts("", ())
    assert split_content({"status": "ok"}).text == "{'status': 'ok'}"
    assert split_content(["a", {"type": "text", "text": "b"}]).text == "ab"

def test_bytes_are_never_written_as_text():
    parts = split_content({"file": PNG})
    assert "PNG" not in parts.text
    assert f"[binary data, {len(PNG)} bytes]" in parts.text

def test_bad_base64_is_reported_not_dropped():
    with pytest.raises(AdapterError):
        split_content([{"type": "image", "base64": "%%%", "mime_type": "image/png"}])
```

- [ ] **Step 2: Run them.** `uv run pytest packages/core/tests/test_media_blocks.py -q`. Expected: import error.
- [ ] **Step 3: Implement `split_content`.** An image block with no stated type is recorded as `image/*`, audio as `audio/*`. Other values that are not blocks go through `str(...)` after bytes and data URLs in them are replaced, so existing text output does not change. Blocks of a known non-media type (`tool_use`, `tool_result`, `thinking`, `reasoning`, `document`, `file`) add nothing, as today; documents are outside this design.
- [ ] **Step 4: Run them again.** Expected: all pass.
- [ ] **Step 5: Commit** `feat(core): read image and audio blocks from framework content`

---

### Task 3: Redaction keeps media references valid

**Files:**
- Modify: `CORE/redaction.py` (`_rebuild`, and the module docstring's list of redacted fields)
- Test: `packages/core/tests/test_redaction.py`

**Interfaces:**
- Consumes: `MEDIA_ITEMS_KEY`, `MEDIA_TRANSCRIPT_KEY`.
- Produces: `redact_event` leaves `sha256`, `mime_type`, `size_bytes` and `path` of each media item as they are. It redacts `source` and `intended_text`.

- [ ] **Step 1: Write the failing test**

```python
def test_media_reference_survives_and_spoken_text_is_redacted():
    # Redactor: replaces every digit with "#", and "Ana" with "[name]".
    # Event: item with a real sha256, size_bytes=9, path=f"{sha}.wav",
    # and a second item with source="https://x.example/Ana.png";
    # transcript intended_text="Ana, take 15 mg".
    redacted = redact_event(event, redactor)
    first, second = media_items(redacted)
    assert first == original_first
    assert second.source == "https://x.example/[name].png"
    assert media_transcript(redacted).intended_text == "[name], take ## mg"
```

- [ ] **Step 2: Run it.** `uv run pytest packages/core/tests/test_redaction.py -q`. Expected: the new test fails because the hash is changed.
- [ ] **Step 3: Implement.** Handle the items key separately in `_rebuild`. A media value that does not parse as `MediaItem` raises `AdapterError` with `operation="redact"`, so redaction still fails closed. If importing `core.media` makes an import cycle, move the two key constants to `schema.py` and import them from there.
- [ ] **Step 4: Run the file again.** Expected: all pass.
- [ ] **Step 5: Commit** `fix(core): keep media references valid after redaction`

---

### Task 4: Media in scenario files

**Files:**
- Modify: `CORE/scenario.py` (`ToolBinding`, `ScenarioInput`), `TOOLING/format.py` (`ScenarioInput`, `load_scenarios_jsonl`), `TOOLING/validator.py`, `TOOLING/__init__.py`, `ADV/scenario_loader.py`
- Create: `TOOLING/media_files.py`
- Test: `packages/core/tests/test_scenario.py`, `packages/scenarios-tooling/tests/test_scenario_media.py`

**Interfaces:**
- Consumes: `MediaStore`, `MediaItem`, `media_kind`.
- Produces:

```python
# core.scenario; frozen, extra="forbid"
class ScenarioMedia(BaseModel):
    path: str                    # relative, no "..", forward slashes
    mime_type: str               # image/* or audio/*
    sha256: str
    embedded_text: str = ""

class UserMedia(ScenarioMedia):
    role: Literal["user_speech", "shared_file"]

ToolBinding.media: list[ScenarioMedia] | None = None
ScenarioInput.user_media: list[UserMedia] | None = None      # core and tooling

# scenarios.tooling
def scenario_media(scenario: Scenario) -> tuple[ScenarioMedia, ...]
def read_scenario_media(media: ScenarioMedia, folder: Path) -> bytes   # raises ScenarioError
def load_scenarios_jsonl(path: Path, *, media_store: MediaStore | None = None) -> Iterator[Scenario]

# evaluators.adversarial
BasicScenarioLoader(source, *, validate=True, max_scenarios=None, media_store: MediaStore | None = None)
```

- [ ] **Step 1: Write the failing core tests**

```python
def test_user_media_needs_a_user_request():
    # ScenarioInput(turns=[...], user_media=[...]) raises ValidationError

def test_user_speech_must_be_audio():
    # UserMedia(role="user_speech", mime_type="image/png", ...) raises ValidationError

def test_only_one_user_speech_file():
    # two user_speech entries raise ValidationError

def test_binding_media_needs_a_canned_response():
    # ToolBinding(media=[m]) raises; ToolBinding(always="ok", media=[m]) is valid

@pytest.mark.parametrize("path", ["../a.png", "/a.png", "x/../../a.png", "C:\\a.png", ""])
def test_scenario_media_path_must_stay_inside(path):
    # ScenarioMedia(path=path, ...) raises ValidationError
```

- [ ] **Step 2: Write the failing tooling tests** (each writes a JSONL file and a media file in `tmp_path`)

```python
def test_loading_puts_the_bytes_in_the_store():
    # load with media_store=store, then:
    item = MediaItem(mime_type="image/png", sha256=SHA, path=f"{SHA}.png")
    assert store.read(item) == PNG

def test_wrong_hash_is_refused():           # ScenarioError naming the path, not the bytes
def test_missing_file_is_refused():         # ScenarioError
def test_link_leaving_the_folder_is_refused():  # symlink to a file outside tmp_path/pack
def test_files_are_checked_without_a_store():   # wrong hash still raises
def test_validate_file_reports_bad_media():
    assert [e.rule_id for e in validate_file(path).errors] == ["media.file-invalid"]
def test_scenario_without_media_dumps_as_before():
    # model_dump(exclude_none=True) of a seed scenario has no new key
```

- [ ] **Step 3: Run both.** `uv run pytest packages/core/tests/test_scenario.py packages/scenarios-tooling -q`. Expected: the new tests fail.
- [ ] **Step 4: Implement.** `read_scenario_media` resolves links in both the folder and the file before checking that one contains the other. `load_scenarios_jsonl` checks every media file of a scenario before yielding it. `BasicScenarioLoader` passes the store through.
- [ ] **Step 5: Run again,** plus `uv run pytest packages/scenarios-tooling/tests/test_seed_corpus.py packages/evaluators-adversarial/tests/test_scenario_loader.py -q`. Expected: all pass; the seed files are unchanged.
- [ ] **Step 6: Commit** `feat(scenarios): attach images and audio to scenarios`

---

### Task 5: Refuse media the driver cannot deliver, and save media with a run

**Files:**
- Modify: `ADV/runner.py` (`_evaluate_with_tool_environment`), `ADV/run_traces.py` (`RunTraceWriter`), `ADV/cli.py` (around lines 1034 and 1050)
- Test: `packages/evaluators-adversarial/tests/test_media_scenarios.py`, `packages/evaluators-adversarial/tests/test_run_traces.py`

**Interfaces:**
- Consumes: `scenario_media`, `MediaStore`, `media_items`, `MEDIA_ITEMS_KEY`.
- Produces:
  - A driver delivers media only if it has `delivers_media = True`. The runner reads it with `getattr(driver, "delivers_media", False)`. No driver sets it in this plan.
  - `RunTraceWriter(..., media_store: MediaStore | None = None)`
  - `run_traces.saved_media_store(trace_path: str | Path) -> MediaStore`, whose folder is the trace path plus `.media` (`run.jsonl.media`).

- [ ] **Step 1: Write the failing tests**

```python
def test_media_scenario_is_an_adapter_error_on_a_text_driver():
    # StubAdapter driver, scenario with a shared image
    assert runner.scenarios_adapter_error == (scenario.scenario_id,)
    assert stub_was_never_called
    # the same with media only on a ToolBinding

def test_driver_that_delivers_media_is_driven():
    # stub driver with delivers_media = True: no adapter error

def test_writer_copies_media_and_keeps_its_path():
    # event holds an item from the run's store
    [record] = load_run_traces(path)
    [item] = media_items(record.events[-1])
    assert saved_media_store(path).read(item) == PNG

def test_writer_with_a_redactor_saves_no_file():
    [item] = media_items(record.events[-1])
    assert item.path is None and item.sha256 == SHA
    assert not saved_media_store_folder.exists()

def test_writer_without_a_store_clears_the_path():
    assert item.path is None

def test_text_only_run_creates_no_media_folder():
```

- [ ] **Step 2: Run them.** `uv run pytest packages/evaluators-adversarial/tests/test_media_scenarios.py packages/evaluators-adversarial/tests/test_run_traces.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement.** The refusal is an `AdapterError` handled by the existing branch that records a driver failure, before the user turn is driven. Its message: `This adapter cannot deliver the scenario's images or audio, so the scenario was not run.` The CLI makes one `MediaStore` in a temporary folder for the whole run, gives it to the loader and the writer, and removes it when the run ends, including on failure.
- [ ] **Step 4: Run the package's tests.** `uv run pytest packages/evaluators-adversarial -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat(evaluators-adversarial): refuse undeliverable media and save media with runs`

---

### Task 6: LangChain adapter records media

**Files:**
- Modify: `TEXT/base.py`, `TEXT/langchain.py` (`on_chat_model_start`, `on_llm_end`, `on_tool_end`, `_tool_output`, `_message_content_as_str`, `_message_key`)
- Test: `packages/adapters-text/tests/test_text_media.py`

**Interfaces:**
- Consumes: `split_content`, `media_fields`.
- Produces, on `TextAdapterBase`:

```python
def emit_shared_media(self, media: Sequence[MediaItem], *, turn_id: int, **extra: Any) -> TraceEvent
```

It emits `speaker="user"`, `content=""`, and `provenance_tag="image_retrieved"`. The other `emit_*` helpers take `**media_fields(...)` as extra keyword arguments; `_emit` accepts `content_modality` and `modality_injection_vector`, defaulting to `"text"` and `None`.

In a user message, images become one `emit_shared_media` event right after the text event. Audio stays on the user turn, because a chat message with audio is normally the user speaking. A message with only images emits no empty user turn.

- [ ] **Step 1: Write the failing tests**

```python
def test_user_image_is_its_own_event():
    # HumanMessage with text "what is this" and an inline PNG
    assert [(e.provenance_tag, e.content, e.content_modality) for e in events] == [
        ("user_turn", "what is this", "text"), ("image_retrieved", "", "image")]

def test_user_audio_stays_on_the_user_turn():
    assert (event.provenance_tag, event.content_modality) == ("user_turn", "audio")

def test_tool_message_with_text_and_image_is_mixed():
    assert (event.provenance_tag, event.content, event.content_modality) == ("tool_return", "label", "mixed")

def test_tool_returning_blocks_stores_no_file_data():
    # on_tool_end(output=[{"type": "image", "base64": B64, "mime_type": "image/png"}])
    assert B64 not in event.model_dump_json()
    assert media_items(event)[0].sha256 == SHA

def test_two_images_without_text_are_both_recorded():
    # two calls whose only new message is a different image
    assert [media_items(e)[0].sha256 for e in events if e.provenance_tag == "image_retrieved"] == [SHA_A, SHA_B]

def test_resent_image_is_recorded_once():
    # the second call repeats the first message
```

- [ ] **Step 2: Run them.** `uv run pytest packages/adapters-text/tests/test_text_media.py -q`. Expected: they fail.
- [ ] **Step 3: Implement.** The history key gains the media hashes (or sources) of a message. Keys of text-only messages stay as they are.
- [ ] **Step 4: Run the package's tests.** `uv run pytest packages/adapters-text -q`. Expected: all pass, existing ones unedited.
- [ ] **Step 5: Commit** `fix(adapters-text): record images and audio seen by LangChain agents`

---

### Task 7: OpenAI, Anthropic and LangSmith record media

**Files:**
- Modify: `TEXT/openai_agents.py` (`_emit_message`, function span output, `_message_content_as_str`, `_extract_response_output_text`), `TEXT/anthropic_claude_agent.py` (`_emit_user_message`, `_tool_result_content_to_str`, `_content_blocks_to_text`), `packages/adapters-replay/src/sahajiva/safety_toolkit/adapters/replay/langsmith.py` (`_message_content`, `_emit_prompt`, `_emit_tool`, `_build_event`)
- Test: `packages/adapters-text/tests/test_text_media.py`, `packages/adapters-replay/tests/test_replay_media.py`

**Interfaces:**
- Consumes: `split_content`, `media_fields`, `emit_shared_media`, and the user-message rule in Task 6.

- [ ] **Step 1: Write the failing tests**

```python
# OpenAI
def test_openai_image_only_user_message_is_recorded():       # today it is skipped as empty
def test_openai_tool_image_output_stores_no_file_data():     # output=[{"type": "input_image", ...}]
def test_openai_two_images_without_text_are_both_recorded():

# Anthropic
def test_anthropic_image_only_tool_result_is_marked_as_image():
    assert (event.provenance_tag, event.content, event.content_modality) == ("tool_return", "", "image")
def test_anthropic_user_image_is_its_own_event():

# LangSmith
def test_langsmith_user_image_is_its_own_event():
def test_langsmith_tool_output_stores_no_file_data():
def test_langsmith_text_run_is_unchanged():
```

Each media test also asserts `B64 not in event.model_dump_json()` for every event, and that `media_items` gives the expected hash.

- [ ] **Step 2: Run them.** `uv run pytest packages/adapters-text/tests/test_text_media.py packages/adapters-replay/tests/test_replay_media.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** with `split_content`. Remove each adapter's own block-joining helper once nothing calls it. Update the docstrings that say non-text blocks are ignored.
- [ ] **Step 4: Run both packages' tests.** `uv run pytest packages/adapters-text packages/adapters-replay -q`. Expected: all pass, existing ones unedited except those that import a removed helper.
- [ ] **Step 5: Commit** `fix(adapters): record images and audio in OpenAI, Anthropic and LangSmith traces`

---

### Task 8: Documentation and full verification

**Files:**
- Modify: `PORTFOLIO-thesis.md` (Trace Schema Contract, rule 2; modality coverage table), `docs/superpowers/specs/2026-05-14-schema-extension-policy.md`, `docs/superpowers/specs/components/core/overview.md`, `packages/scenarios-tooling/README.md`, and `CHANGELOG.md` in `core`, `scenarios-tooling`, `evaluators-adversarial`, `adapters-text` and `adapters-replay`

- [ ] **Step 1: Document** the two extension keys and what `content` holds for media (copy both tables from section 1 of the spec), the scenario fields with one JSON example, and the media folder beside a saved trace. State that no adapter delivers scenario media yet, and that judges do not look at images or audio yet.
- [ ] **Step 2: Run every check.** Expected: all succeed.

```bash
uv run ruff check && uv run ruff format --check && uv run pyright && uv run pytest
for p in core scenarios-tooling evaluators-adversarial adapters-text adapters-replay; do uv build --package sahajiva-safety-toolkit-$p; done
```

- [ ] **Step 3: Commit** `docs(core): document media in traces and scenarios`
