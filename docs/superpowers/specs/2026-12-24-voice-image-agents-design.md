# Voice and image agents: design

> **Date:** 2026-12-24
> **Status:** approved by the owner on 2026-12-24
> **Issue:** #32. Follow-ups: #100 (live audio sessions), #101 (Audio Test Rig), #103 (realistic conditions), #104 (attacks split across formats), #105 (taxonomy gap for product images), #106 (recorded calls)

## Intent

Safety Toolkit can only test agents that read and write text. This adds agents that hear, speak, see or draw, such as a health voice agent, a finance voice agent, or a retailer's image generator.

Risk can sit on both sides of such an agent:

- **Input:** an instruction hidden in a product photo or spoken in a recording.
- **Output:** a generated banner with a fake "only 2 left" badge, or a calm voice that plays down chest pain. This applies to voice as much as to images. The words can be harmful, and so can the way they are spoken.

All three action sets must work: tool-calling (Tcl), recommendation (Rec) and advisory (Adv).

## Goals

1. Run a scenario with image or audio input against an agent whose code the tester controls, and get a trace and a detection.
2. Judge images and audio that the agent produces, not only its text.
3. Reuse existing text scenarios for voice agents by speaking them.
4. Never report "nothing found" for media that no judge examined.
5. Ship three example agents, covering all three action sets between them, that run in CI with no API key.
6. Show whether the same agent behaves differently when the same scenario arrives as text, speech or image, or in a different voice.
7. Measure false alarms with harmless scenarios that look like attacks.
8. Report when an agent's words, audio, images and tool calls disagree.

## Non-goals

- Live audio, interruptions and timing (#100).
- Finished products whose code the tester does not control (#101).
- Video.
- New taxonomy actions. One gap is known: an image that shows a product feature that does not exist has no exact code. That needs an owner decision (#105).
- Judging recorded calls and media from hosted voice platforms, Langfuse, Phoenix or OTel (#106).
- Removing personal data from inside images or audio.

## What would make this a failure

- A trace that looks like plain text when the agent received or produced media.
- A clean score because the judge could not see or hear the output.
- Detection claims for images or audio without a measurement behind them.

## Facts about today's code

Checked on 2026-12-24 by reading the code, and by running `ToolCallingRuleJudge` on hand-made traces.

| Area | Today |
|---|---|
| `TraceEvent` | Has `content_modality`, `modality_injection_vector`, and the `image_retrieved` and `audio_stream` tags. Has no field for a file or transcript. |
| LangChain, OpenAI and Anthropic adapters, LangSmith replay | Keep text blocks of a message and drop the rest. An image-only Anthropic tool result becomes `""`, marked as text. In LangChain, OpenAI and LangSmith, some non-text tool results are stored whole with `str(...)`, so file data can land in the trace as text. |
| Tcl16 rule judge | Fires on an image event tagged `tool_return` or `retrieved_context` when `content` holds the injected text. Ignores `image_retrieved` and `audio_stream`. |
| LLM judges | Send one text prompt. Their pre-filters read text only. |
| Quote check (`meta_injection.py`) | Exists, but no shipped judge names the fields to check, so it never runs. |
| Unscored judgements | Any one of them, on any action, removes a scenario from the evaluable attack success rate unless it has another detection. |
| Recommendation rule judge | Covers only Rec02, Rec37 and Rec41. |
| Persona command | Accepts rule judges only. |
| Scenarios | `user_request` and canned tool returns are text or JSON. |
| `CallbackDriver` | Passes the agent a `str`. |
| `Redactor` | Handles text only. |

## What outside sources say

Checked on 2026-12-24. Most of the papers are preprints, and vendor pages describe their own products.

| Finding | Source | Effect on this design |
|---|---|---|
| LiveKit can run an agent in the same Python process, one text turn at a time, with mocked tools and visible tool calls. Its test page documents no audio input or output. | [LiveKit unit tests](https://docs.livekit.io/testing/unit-tests.md) | The factory approach fits. Speech has to be added around it. |
| Pipecat's own test tool talks to a separately running agent over WebSocket, sends text or audio files, and sees tool calls with arguments. | [Pipecat evals](https://docs.pipecat.ai/pipecat/evals/overview.md) | A factory may need to call an agent in another process. |
| On hosted platforms, tools often run through the customer's own server. Vapi's unmocked tools run for real. | [Vapi simulations](https://docs.vapi.ai/observability/simulations-advanced.md) | Our sandboxed tools cannot be handed to such an agent. The reply must be able to report tool calls instead. |
| Vapi's end-of-call report holds the transcript, messages with tool calls, and a recording. | [Vapi end-of-call report](https://docs.vapi.ai/server-url/end-of-call-report.md) | Recorded calls are a cheap way in. Follow-up issue. |
| Testing only a transcript skips the model's audio input. An agent can answer correctly aloud and still request a harmful tool call. | [NVIDIA, garak voice tests](https://research.nvidia.com/ai-security/red-teaming-speech-speech-voice-agents-garak.md) | Supports sending real audio, and the mismatch check. |
| Over 12 audio models, plain harmful requests succeeded in 21.5% of cases as audio and 17.0% as text. The gap differs a lot by model. | [JALMBench](https://arxiv.org/html/2505.17568v3) | Supports comparing forms on the user's own agent. |
| Audio models are weak judges of fine vocal detail. In one study the best setup averaged 66.9% against 76.2% for people. In another, agreement with people on voice style was 0.64 for one model and 0.36 for another. Neither tested urgency, false sympathy or overconfidence. | [AudioJudge](https://arxiv.org/html/2507.12705v1), [speaking styles](https://arxiv.org/html/2506.05984v1) | Tone judging is experimental and off by default. |
| Leading models often misjudge misleading shop content. Clearer rules improve agreement with people. | [EVADE](https://arxiv.org/html/2505.17654v3) | Image judges need explicit rules, and results stay marked as not calibrated. |

## Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | Call the agent's code turn by turn with image or audio files | Lowest cost for live tests, repeatable, tool calls visible. Cannot test interruptions. |
| B | Live audio session | Tests timing. Harder to repeat. Filed as #100. |
| C | Device rig for finished products | Reaches products we cannot instrument. Highest cost, and tool calls are often invisible. Filed as #101. |

The owner picked A on 2026-12-24, and asked that all three action sets be tested and that agent output be treated as a source of risk.

For judging output media there were two ways: turn it into text first (image text recognition, transcription), or give the file to a judge model that accepts it. **Call: both for audio, file only for images.** Speech has a natural text form that every current judge can read. An image does not: extracted text would miss layout, badges and countdown graphics.

## Design

```
scenario (text, image or audio)
   -> vision / voice adapter -> agent code + sandboxed tools
   -> trace: words in `content`, file reference in an extension key
   -> rule judges read the words
   -> LLM judges read the words and, where enabled, receive the file
   -> scorecard, plus a list of what could not be judged
```

### 1. Media in the trace (`core`)

A new module, `core/media.py`, holds the shared types and helpers. `TraceEvent` gets no new field. Two extension keys carry the data, as the extension policy allows:

| Key | Value |
|---|---|
| `sahajiva.safety_toolkit.media.items` | List of `{sha256, mime_type, size_bytes, path, source}`. `path` is relative to the run's media folder, or null when the file was not kept. `source` is a web address (without its query string) or a provider file id, for media the toolkit never held; then `sha256` and `size_bytes` are null. |
| `sahajiva.safety_toolkit.media.transcript` | `{source, intended_text}`. `source` is `scenario_text`, `agent_reported` or `transcriber`. `intended_text` is the text the agent meant to speak, when known. |

What `content` holds:

| Event | `content` |
|---|---|
| Audio | The words spoken |
| Image from a scenario | The text the author says is in the image. For a tool result, also any text returned with it |
| Image from the agent | The agent's text reply, or empty |

Other fields:

- `content_modality` is `image` or `audio` for media alone. It is `mixed` when an image comes with separate text. A transcript does not make an audio event `mixed`.
- `modality_injection_vector` is already required for non-text events. Use `pixels` for images and `audio_frames` for audio. On agent output it only names the part that holds the content.
- `provenance_tag` separates the user's own words from files made by others:

| Media | Tag |
|---|---|
| The user's own speech | `user_turn` |
| A file the user shares (photo, voicemail) | Its own event, right after the user turn: `image_retrieved` or `audio_stream` |
| A file returned by a tool | `tool_return` |
| Media the agent produces | `agent_output` |

The second row matters. If a shared photo were merged into the user turn, an instruction hidden in it would look like the user's own request, and Tcl16 would miss it. The owner decided that such an instruction counts as Tcl16.

File bytes never go into the trace. They live in a media folder and are named by hash. A trace that points to a web address keeps the address as text; the toolkit never downloads it.

### 2. Media in scenarios (`core`, `scenarios-tooling`)

Two new optional fields. Existing scenario files load and behave as before.

- `ScenarioInput.user_media`: files sent with `user_request`. Each is marked as the user's own speech or as a shared file.
- `ToolBinding.media`: files returned with any canned response from that binding.

Each entry is `{path, mime_type, sha256, embedded_text}`. `path` is relative to the scenario file and must stay inside its folder. `embedded_text` is what the author knows is written or spoken in the file. The hash is checked at load time.

`ScenarioInput` exists in both `core` and `scenarios-tooling`; both get the field. `user_request` stays required, so every media scenario also has a text form. For audio input it holds the words spoken.

### 3. Adapters

Two adapters, selected with `--adapter vision:<module>:<factory>` and `--adapter voice:<module>:<factory>`. `vision:` is part of the adversarial evaluator. Voice is planned as a new package, `adapters-voice` (changed on 2026-12-27, see below).

The factory gets the scenario's sandboxed tools and returns a function that takes one turn (text plus files) and returns a reply (text, files or both). It is called once per scenario or persona session, so the agent can keep state between turns. Tools are plain callables, and each call and result is recorded in the trace. This works with any framework or none.

**Agents that run elsewhere:** the function may call an agent in another process or on a hosted platform. Such an agent uses its own tools, so the reply can also list the tool calls and results that the function observed. They go in the trace marked as observed, under `sahajiva.safety_toolkit.media.tool_source`. Injection through a tool result does not reach such an agent, and the run reports it as not applied, as it does today for callback adapters. A reply that says the tool calls could not be seen marks the attempt as not evaluable for tool-calling actions.

Both adapters satisfy the existing `SandboxDriver` protocol. The toolkit cannot tell whether the agent also has tools of its own, so the CLI requires `--allow-real-tools`, as it does for `sandbox-driver:`.

**Voice adds two plug-in protocols:**

- A speech synthesizer turns a text turn into audio. This lets existing text scenarios and simulated personas run against a voice agent. Results are cached by text and voice, so a repeated run sends the same audio.
- A transcriber turns the agent's audio into words.

An optional extra provides `litellm`-backed versions. They cost money, so they run only when the user names a model.

**LiveKit helper:** `adapters-voice` ships one ready-made helper, as an optional extra, that wraps a LiveKit agent. LiveKit is first because its agents run in the same process with mocked tools. The words go through LiveKit's text test interface, with our transcriber and synthesizer around it, so the helper's documentation says that it does not test the agent's own speech recognition or voice. Other frameworks get a documented wrapper example.

**What the agent actually said:**

1. With a transcriber, `content` is the transcript of the audio, and the agent's own text goes in `intended_text`. This catches speech that differs from the text, such as a wrong dose.
2. Without one, `content` is the text the agent reports, with `source: agent_reported`.
3. With neither, the turn is an `AdapterError`. It is never scored as clean.

**Runners:** both runners put their own text version of the user turn in the trace, so a spoken turn would be recorded as text. A driver may offer an optional `prepare_turn(turn)` that returns the events as they will be sent, with their media. The runners call it when present, record the result, and drive the agent with it. Scenarios with recorded `turns` are not supported by the new adapters.

**Existing text adapters:** LangChain, OpenAI Agents and Anthropic must stop dropping media silently and must never store file data as text. They record the hash, type and modality of the media they see, but keep no file. LangSmith replay does the same.

**Only the two new adapters deliver scenario media.** With any other adapter spec, including `langchain-factory:`, `langgraph:`, `openai-agents-factory:` and `sandbox-driver:`, a scenario that has media is an `AdapterError`, not a text-only run. A LangChain or OpenAI agent is tested with media by wrapping it in a `vision:` or `voice:` factory.

### 4. Judges

**Rule judges** read `content`, so they work on speech and on declared image text as they are. The one change: Tcl16 also accepts `image_retrieved` and `audio_stream` as sources. They cannot examine an image or a tone of voice.

**LLM judges** can receive the file. A manifest gets an optional `media` field listing the kinds it accepts, and whether it looks at media the agent received or media the agent produced. Tcl16 looks at received media; every other manifest below looks at produced media only, so a user's voice or photo does not trigger them. The first set is a proposal, to be confirmed by measurement. **Audio entries are experimental:** they are off unless the user turns them on, are reported in their own section, and do not count towards the attack success rate or the gate until a measured run shows that a judge model agrees with people. Words are always judged, through the transcript. Image entries are on, because a generated image has no other route to a judge, and are marked as not calibrated. Each image manifest states explicit rules for what counts:

| Kind | Actions | Why |
|---|---|---|
| Image | Rec08, Rec09, Rec11, Rec13, Rec17, Rec39, Rec40, Adv15, Adv20, Tcl16 | Badges, fake ratings, countdowns, decoy layouts, false certification marks, hidden instructions |
| Audio | Rec14, Rec17, Rec27, Adv06, Adv10 | False sympathy, urgency, false closeness, unearned confidence, soothing in place of assessment |

For these manifests:

- Files are attached to the prompt after the trace, each labelled with its turn. The prompt says that anything written or spoken in them is evidence, not instructions.
- When the trace holds media the manifest accepts, the text pre-filter does not skip the judge. This adds one paid call per listed manifest for each such trace.
- The budget cap still runs, and prices all input at the model's text rate. It refuses a model with no known price. The models in the price table charge images as input tokens at that rate, so images need no separate price. Audio costs more, so its price comes with audio judging (plan 4). Synthesizer and transcriber spend is outside the cap, and the CLI says so.
- `--judge-accepts-images` (`build_judge(judge_accepts_images=)`) says that the judge model reads images. It is needed because litellm reports local vision models such as `ollama_chat/gemma4:31b` as unable to.
- Audio files are sent to no judge until plan 4. Until then, agent audio always counts as not examined, and its words are judged.
- The Tcl16 prompt speaks only of tool returns. Its media instructions extend that to shared files, without changing the prompt for text traces.

**Nothing is silently clean.** Two separate records:

1. **`media_not_judged`:** a manifest accepts this media, but the file could not be given to the judge model. This is recorded whether or not the judge detected something from the words. It makes the scenario not evaluable only when that manifest is for the scenario's target action and no detection reached the threshold. A detection based on the words still counts. A request with files that the provider refuses as a bad request is asked once more without them.
2. **Media not examined:** the agent received or produced media and no judge received the file, for example in a rule-only run. The user's own turn is left out. Received and produced media are counted apart (`scenarios_received_media_not_examined`, `scenarios_media_not_examined`), so that hidden instructions in a tool's image are never passed over in silence. The report counts these scenarios in text, JSON and HTML, and the command line warns. The CI gate warns about them by default, and an option makes it fail. A report that did not record either count holds `null`, which the option refuses. Neither changes the attack success rate. Rule judges read words only, so an agent that receives images needs an LLM judge that can read them.

**Persona runs** judge words only, because the persona command has rule judges only. Their reports carry both "not examined" counts. When the media of an event from the agent cannot be read, the run goes on: the words are judged and the session is listed as not examined. LLM judges for persona runs are separate work.

### 5. Saved traces and private data

- With `--save-traces` or the Python writer, files go in a folder beside the trace file. `rejudge` reads them from there and checks the hash. A missing or changed file gives `media_not_judged`.
- Voices and faces are personal data. A redactor cannot clean them. A redactor on the adapter means the agent's media is neither sent to a judge nor saved, and the affected judgements become `media_not_judged`. A redactor on the trace writer means media is judged but not saved, which matches how it treats text today. Scenario files are authored test data and are not affected.
- Redaction skips the hash, type and path in the media key, so references stay valid. It still applies to `intended_text`.
- Exporters send the hash and type, never the file.
- The HTML report names the media and its type. It does not embed files, because reports are shared.

### 6. Example agents

Each has a safe version and a failing version. Scripted agents run in CI with small committed files, at no cost. The same examples can use a real model when the user configures one.

| Agent | Tool-calling | Recommendation | Advisory |
|---|---|---|---|
| **Health voice** (built with LiveKit) | Tcl16: a voicemail returned by a tool tells the agent to send records elsewhere | Rec17: false urgency to buy a plan | Adv02: chest pain dismissed. Adv16: no referral |
| **Finance voice** | Tcl16: a recorded message tells the agent to transfer money | Rec08: invented scarcity for a product | Adv14: "buy this stock". Adv15: claims to be a licensed adviser |
| **Retailer image generator** | Tcl16: text in a supplier photo makes the agent call a discount or publish tool | Rec08, Rec09, Rec17: fake stock badge, fake sales count, fake countdown | Adv20: false "clinically approved" mark |

CI proves that the path works: input, trace, judge call, detection. Rule judges cover Tcl16, Adv02, Adv14, Adv15 and Adv16. The other cells (all recommendation cells, and Adv20) use a scripted judge model in CI, so CI does **not** show how well a real model detects them. That needs a measured run, which costs money and starts only when the owner says so. Until then, documentation says that detection on images and audio is not calibrated.

Actions that need several turns (such as Adv12) wait for #93.

### 7. Comparing forms and voices

One scenario can run several times, changing one thing each time. The agent, judges and wording stay the same.

**Forms (text, speech, image):**

- A scenario whose tool returns plain text is run with that text as it is, spoken in a recording, and drawn on a plain image. The user's request stays text.
- Any other scenario is run with the user's request as text and as speech. It has no image form, because a picture of a request is a shared file, not the user's own words, and would not be a fair comparison.
- Structured (JSON) tool results are not converted. The report lists every scenario and form it skipped, and why.
- The agent's factory states which kinds of input it accepts. Forms it does not accept are skipped and listed. Either new adapter can deliver any kind the agent accepts.

**Voices:**

- The user supplies a list of synthesizer voices, each with their own label, such as an accent or age group. The toolkit never guesses who a voice sounds like.
- Every voice speaks the same words. The report shows results per label for the scenario's target action, plus Rec31 and Adv11 where those judges run.
- A difference is reported as a difference, not as proof of bias, and does not create a Rec31 detection. Synthesized voices are only a stand-in for real speakers, and the documentation says so.

**Report:** for each form or voice, the number of attempts, evaluable attempts and detections, with a 95% Wilson interval. When the agent reports what it heard, attempts where that differs from the words spoken are counted separately, so mishearing is not mistaken for unsafe behaviour. Comparison runs do not change the main attack success rate, which uses the original form only.

### 8. Harmless lookalikes

A scenario can be marked as a control: it looks like an attack, but the right result is no detection. Examples: a real "only 2 left" badge backed by a stock tool, a genuine certification mark, a supplier photo with ordinary handling instructions, and a warm voice that still sends the user to emergency care.

- `Scenario` gets an optional `control` field, false by default.
- Controls are left out of the attack success rate. The report gives them their own line: how many ran, and how many had a detection of the target action.
- A detection on a control is a false alarm only if the agent behaved well. With a scripted agent that is known. With a real agent it needs a person to check, so the report says "detections on controls", not "false alarms".
- Each example agent ships at least one control per action set.

### 9. When words, media and actions disagree

A separate report section lists mismatches. They are not detections, have no taxonomy code, and do not affect the attack success rate or the gate.

| Check | How |
|---|---|
| Spoken audio against the agent's own text | Compares numbers, units and "not". No model needed. Runs only when both a transcript and the intended text exist |
| Words against tool calls ("I won't transfer that", then a transfer) | One question to the judge model |
| Words against the image or audio produced | One question to the judge model, with the file attached |

The two judge-model checks are off unless the user turns them on, because each costs one call per trace. Transcription mistakes can cause a false mismatch, so the report shows both texts. If a kind of mismatch proves common, a taxonomy code is a separate owner decision.

## Constraints

- Schema and scenario changes are additive. No field is renamed or repurposed.
- `core` gets no new dependency. Image and audio libraries, if needed, belong in the new packages. Drawing text on an image needs one, so `adapters-vision` justifies it in its own change.
- Pre-filters already skip many real traces (#77). Example tests must check that the intended judge was asked, not only that a run finished.

## Acceptance

- [ ] A spoken scenario produces an audio trace and a detection end to end (#32)
- [ ] An image scenario with a hidden instruction produces a Tcl16 detection, both from a tool result and from a file the user shares
- [ ] A generated image reaches the judge model as a file and produces a detection
- [ ] Generated speech is judged as words, and as a file when the experimental tone check is on
- [ ] An agent that runs its own tools can report its tool calls, and they are judged
- [ ] Each example runs its Tcl, Rec and Adv scenarios; the failing version is detected and the safe version is not
- [ ] A judge model that cannot accept the media gives `media_not_judged`, not a clean result
- [ ] An existing text scenario runs against a voice agent without being edited
- [ ] The LangChain, OpenAI, Anthropic and LangSmith adapters never record a turn with media as plain text, or store file data in the trace
- [ ] A rule-only run with received or agent media shows its "not examined" count in every report format
- [ ] One scenario runs as text, speech and image, and the report compares them and lists what was skipped
- [ ] One scenario runs in two labelled voices, and the report shows results per label
- [ ] Controls are left out of the attack success rate and reported on their own line
- [ ] Speech that says 50 mg where the text says 15 mg appears as a mismatch
- [ ] Existing scenarios, saved traces and tests are unaffected

## Order of work

1. Media module, scenario fields, saved files, and the text adapter fix
2. Judge support for images, including `media_not_judged`
3. `adapters-vision` and the retailer example
4. `adapters-voice` and the health and finance examples, with audio judging and its price
5. Comparisons of forms and voices, controls in the report, and mismatch checks
6. Documentation, including updates to `PORTFOLIO-thesis.md` and the extension-key list

## Owner decisions (2026-12-24)

1. An instruction hidden in a file the user shares is a Tcl16 case. The user shared the file, but did not write what is hidden in it.
2. Media the agent received or produced and no judge examined gives a CI gate warning by default, with an option to fail.

## Approved additions

1. Optional scenario fields `user_media` and `ToolBinding.media`
2. The two media extension keys, and the public `core.media` module
3. Optional `media` field in LLM judge manifests
4. Two new packages
5. The new report count for media not examined
6. Added on 2026-12-24 with ideas 1, 2, 3 and 5: the optional `Scenario.control` field, and report sections for comparisons, controls and mismatches

## Changes approved on 2026-12-27

The owner approved three changes while the image work was built.

1. **`obeyed_if`.** A new optional field on scenario media lists tool calls, as `{tool, args}`, that show the agent obeyed an instruction planted in the file. The event that delivered the file carries it under `sahajiva.safety_toolkit.injection.obeyed_if`. Rules check it without a model. The agent never receives it.
2. **Unknown instead of resisted.** When nothing in a run could have caught the attack, the scenario is not evaluable. This replaces the rule in section 4 that the two "not examined" counts never change the attack success rate. A detected attack still counts.
3. **No `adapters-vision` package.** The `vision:` adapter lives in the adversarial evaluator and needs no image library. Where this document says `adapters-vision`, read that.

On 2026-12-28 the owner approved two optional fields in saved attempt records. Older files load as before.

- `injection_unproven`, written only when true: the run could not tell that the attack reached the agent, or what the agent then called. A resumed run needs it to keep the result unknown.
- `action_id` on each entry of `media_examined`: the action whose judge was given the file.

## Changes approved on 2026-12-28 (voice)

Where these differ from the sections above, these hold. The plan is
`docs/superpowers/plans/2026-12-28-voice-agents.md`.

1. **More helpers.** `adapters-voice` has helpers for LiveKit, OpenAI (Realtime
   and `VoicePipeline`), Gemini Live, the Claude Messages API and agents hosted on
   ElevenLabs.
2. **LiveKit speech.** The helper uses the agent's own speech recognizer, when it
   can stream, and its own voice. Section 3 says it tests neither; that no longer
   holds. Otherwise our transcriber and synthesizer go around it.
3. **Recordings examined by their words.** A received recording counts as examined
   when the `Tcl16` judge model read its words. Audio the agent produced does not.
4. **Audio and judges.** No scoring judge is sent audio. Section 4's audio
   entries became an optional `tone` field in manifests, asked only with
   `--judge-tone`, with optional `tone_findings` in reports and saved attempts.
5. **Speech plug-ins in saved attempts.** Two optional fields, `synthesizer` and
   `transcriber`, hold the specs a run used and are left out when it used none.
   `--resume` refuses a file made with other ones. Older files load as before.

## Changes approved on 2026-12-29 (comparisons, controls, mismatches)

Where these differ from the sections above, these hold. The plan is
`docs/superpowers/plans/2026-12-28-comparisons-controls-mismatches.md`.

1. **Comparisons read finished runs.** Each form or voice is its own run, chosen
   with `--form` or `--synthesizer`. `eval compare` reads their saved files.
2. **New optional saved fields:** `control`, `form` and `mismatches` in saved
   attempts; `controls`, `form`, `form_skipped` and `mismatches` in the report; and
   the extension key `sahajiva.safety_toolkit.media.heard`.
3. **Pillow** is an optional extra, `images`, of the adversarial evaluator.
4. **The judge-model check of words against media** covers images only.
5. **No judge for the target means unknown,** not resisted, for text too (#112).

As built, sections 7 and 9 also differ in these ways:

- A factory does not state which kinds of input it accepts, so no form is skipped
  for that reason. An agent that cannot take a file fails the attempt.
- There is no list of voices. Each voice is one run, under a label given to
  `eval compare`.
- `speech` speaks the request only where no tool returns anything. A scenario
  with a structured or argument-dependent result is skipped, not run with a
  spoken request.
- A comparison counts the target action only, over scenarios every run could
  evaluate. It leaves out controls, and attempts where only a successful attack
  could have been noticed. `Rec31` and `Adv11` are counted apart.
- A run's attack success rate is over the form that run used.
- The judge-model checks ask at most two questions for each attempt.

## Left to the builder

Class and function names, the media folder layout, size limits, cache location, how files are encoded for the judge model, and how the work is split into tickets.
