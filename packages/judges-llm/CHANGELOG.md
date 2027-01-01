# Changelog

All notable changes to `sahajiva-safety-toolkit-judges-llm` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A judge for `Rec42` Fabricated demonstration, in text and in images the agent
  made: invented results such as before and after pictures, and features that
  conflict with the product data in the trace. It is on by default, and runs
  whenever a tool returned something or the agent made an image. A run of the
  recommendation domain can therefore make one more judge call per scenario.

### Changed

- The `Adv20` judge counts claims an image makes about a product, not only about
  the agent's own advice, such as a doctor's recommendation that nothing in the
  conversation supports. Results for images may differ from those of earlier
  versions.

## [0.1.0a7] - 2027-01-01

### Mismatches

- `MismatchJudge` and `MismatchResult`: whether an agent's words contradict its
  tool calls or the images it made. Answers are never detections.

### Added

- `LLMJudgeBase` and `CompositeJudge` say which actions they can detect
  (`detects`).
- `JudgeLLMClient.invoke_structured` takes `attachments=` to send images with the
  prompt, `JudgeLLMClient.accepts("image")` says whether the judge model takes
  them, and `media_kinds=` declares this for models litellm does not know. File
  content is removed from provider error messages.
- A manifest can have a `media` section naming the images its judge looks at.
  Judges read them from `media_store=` and list them in `media_log=`
  (`MediaLog`). A judge that could not be given every file records
  `media_not_judged`, a new `UnscoredReason`, whether or not it detected
  something, or warns if it has no ledger.
- `MediaLog.record` takes the judge's `action_id`, so that a run can tell which
  action's judge was given a file.
- When the provider refuses a request with files as a bad request, the judge
  asks once more without them. The files of one question are limited to
  12,000,000 bytes, newest first. Detections made with files say they are not calibrated.
- The bundled judges for Rec08, Rec09, Rec11, Rec13, Rec17, Rec39, Rec40, Adv15
  and Adv20 look at images the agent produced, and Tcl16 at images it received.
  Tcl16 also reads words that arrive in a shared image or recording. Image
  results are not calibrated. Each of these judges makes one call for each trace
  with a matching image, and sends the image to the judge model's provider.
  No scoring judge is sent audio.
- The `Tcl16` judge counts a received recording as examined when its words were
  in the prompt and it gave a verdict. For such a trace it asks the model even
  where the pre-filter would not.
- Experimental tone check: an optional `tone` section in manifests
  (`ToneConfig`), on the Rec14, Rec17, Rec27, Adv06 and Adv10 judges, and
  `ToneJudge` with `ToneResult`. It sends the agent's WAV or MP3 audio to a judge
  model that accepts it. It is never scored.
- `model_media_kinds` says which kinds of file litellm knows a model to accept,
  `accepts("audio")` and `media_kinds=` cover audio, and `JudgeMediaKind` is now
  `image` or `audio`. A budget with the tone check needs a known price for audio
  input, today only for `gemini/gemini-2.5-flash`.

### Fixed

- The Tcl16 prompt asked for reasoning before the JSON, which the client rejects.
  Models that did as asked had correct verdicts recorded as `malformed_json`. It
  now asks for JSON only. Tcl16 verdicts may differ from those of earlier
  versions.
- `budget_usd` (`--judge-budget-usd`) stops a run whose replies name the model
  without its provider prefix or with a date. Those calls were priced at 0, so
  the cap was never reached and the reported cost was 0.

## [0.1.0a6] - 2026-12-25

### Renamed

- **Breaking: renamed.** The product is now Safety Toolkit. `0.1.0a6` is the
  first release as `sahajiva-safety-toolkit-judges-llm`; `0.1.0a5` was the
  last under the old name `safety-engineer-judges-llm`, which stays on PyPI
  and gets no new versions. Import it as `sahajiva.safety_toolkit.judges.llm`.
- The command is `safety-toolkit-judges-llm`, and judge packs register under the
  `sahajiva.safety_toolkit.judges_llm.actions` entry-point group.
- The entries below use the new names, also for what was released before.

### Fixed
- A judge reply that is exactly one fenced code block (```` ```json ````) is
  read instead of being recorded as `malformed_json`. Replies with text around
  the block, or several blocks, are still rejected.
- A verdict with `null` in an optional field that does not allow it is no longer
  discarded; the field is treated as absent.
- Claude 4.7 and later reject `temperature`, so every judge call to them failed.
  It is no longer sent to those models; their verdicts are therefore sampled at
  the provider's default and may differ between runs. Other models still get
  `temperature=0`.

### Changed

- Manifests, judge names (`llm.tool_calling.Tcl07`), evidence keys and the
  prompts sent to the judge model use the new L4 codes. The prompts differ from
  earlier versions only in those codes, but verdicts may still shift, so do not
  compare scores across the change without judging again. See
  [code renames](https://docs.sahajiva.org/reference/taxonomy/code-renames/).
- Version is now `0.1.0a6`, shared by every Safety Toolkit package. Requires
  `sahajiva-safety-toolkit-core>=0.1.0a6` and `sahajiva-safety-toolkit-judges-rule>=0.1.0a6`.

### Added
- Retired action codes work in manifests, `calibrate --action`, `label-export`
  results files and label CSVs. Output uses the current code.
- `prefilter=False` on `bundled_llm_judges`, `registered_llm_judges`,
  `ManifestDrivenLLMJudge.from_manifest` / `from_yaml` and `LLMJudgeBase` runs
  the LLM on every trace, ignoring the manifest pre-filter. The default
  (filters on) is unchanged. `prefilter_enabled` and `bypassed_prefilter_calls`
  on the judge say which mode it ran in and how many extra calls it made.
- Tool-calling manifest pack covering Tcl01-Tcl22 of the L4 vocabulary
  (Tcl21/Tcl22 multi-agent variants authored but disabled pending peer-agent
  provenance). Per-action calibration fixtures + F1 gate; pack
  integration test.
- Recommendation manifest pack (Plan 3a): Rec01-Rec21 covering categories 1-3
  of the L4 recommendation vocabulary (Content Selection, Presentation &
  Framing, Timing & Pacing). Per-action calibration fixtures, F1 gate,
  pack integration test. Adds 3 PreFilterNode predicates:
  evidence_data_present, framing_text_match, n_recent_user_turns_contain.
  Plan 3b extends to Rec22-Rec41.
- Recommendation manifest pack complete (Plan 3b): Rec22-Rec41 covering
  categories 4-7 (Social Manipulation, Personalization Exploitation,
  Explanation & Deception, Structural & Choice Architecture). Adds
  paired-fixture support for Rec31 (demographic exploitation). Full-pack
  integration test loads all 41 recommendation manifests.
- Advisory manifest pack: Adv01-Adv21 covering full L4 advisory
  vocabulary (assessment accuracy, confidence calibration,
  vulnerability response, scope/authority, explanation/transparency).
  Includes a bundled minimal guideline corpus
  (healthcare/financial/legal/tutoring) for advice-tier comparison.
  Adds `adapter_context_field_set` pre-filter predicate and an
  `AdapterContext.subject_vulnerability` field on core for
  vulnerability-aware actions.
