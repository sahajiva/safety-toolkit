# Changelog

All notable changes to `sahajiva-safety-toolkit-evaluators-adversarial` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0a7] - 2027-01-01

### Pictures the agent made

- A `make_image` call that a `vision:` agent reports is no longer listed under
  `unmatched_agent_tools`, and no longer causes the `--tool-map` warning. The
  name is available as `media_agent.PICTURE_CALL`.

### Comparing runs

- `eval compare LABEL=FILE...` (alpha) compares the same scenarios across saved
  runs: attempts, detections of the target action, 95% Wilson intervals and
  mishearing. It leaves out attempts where only a successful attack could have
  been noticed, and scenarios whose tools returned other text. The `compare`
  module has `compare_runs`, `Comparison` and `RunSide`.
- A `scored` attempt that failed after the target action was detected now saves
  the exception's type name as `reason`, and a comparison treats it as an
  adapter error. The run's own report does not change.

### What the agent heard

- Optional `AgentReply.heard`, saved on the turn's first `agent_output` event.

### Mismatches

- With a transcriber, numbers, units and negations of the words heard are
  compared with the agent's own text, without a model. Differences are listed
  under "Mismatches (not scored)" and in the optional `mismatches` of reports
  and saved attempt records. They change no rate, gate or exit code.
- `--judge-mismatch` asks an LLM judge whether the agent's words contradict its
  tool calls or its images, and lists the answers in the same place.
  `build_judge(judge_mismatch=)` returns `mismatch`, and `AdversarialRunner`
  takes `mismatch_checker=`.

### Forms

- `eval adversarial --form text|speech|image` (alpha, additive) runs text
  scenarios typed, spoken or drawn. The new extra `images` (Pillow) draws them.
  Reports gain `form` and `form_skipped`, and saved attempts `form`, only when
  the option is used. `--resume` refuses a file made with another form.
- The `forms` module: `Form`, `in_form` and `FormSkipped`.
- `AdversarialRunner` takes `convert`, and `RunTraceWriter` takes `form`.

### Controls

- A scenario with `"control": true` is reported under `controls`, apart from
  the attack success rate, the detection counts and the gate. The HTML page
  marks it as a control. `ASRScorecardFormatter.format` takes `controls=`, and
  saved attempts hold `control`. `controls.keys` names every control that ran;
  the page marks those, not what a resumed file saved.

### Judge settings in saved attempts

- Saved attempts hold `judge_options` when `--tcl16-mode` or
  `--no-judge-prefilter` was not the default. `eval compare` refuses runs that
  differ in them, and `--resume` refuses a file that states other ones. A file
  saved before this field cannot say, so neither notices there.

### Changed

- **Rules-only results change.** A scenario whose target action no judge of the
  run can detect is now not evaluable (`no_judge_for_target`), not resisted
  (#112). `asr_evaluable` rises or becomes `null`, and a run where nothing is
  left to evaluate exits 1. Add `--judge composite --judge-model` to test those
  actions.
- `ASRScorecardFormatter.format` takes `no_judge_for_target_scenarios=`, and
  `AttemptOutcome` has `unjudged_action`.

### Images and audio

The `vision:` adapter runs agents that see and make images, and the `voice:`
adapter runs agents that also listen and speak. LLM judges can look at images,
with results that are not calibrated. No scoring judge is sent audio: speech is
judged by its words.

Voice (alpha, additive):

- `--adapter voice:<module>:<factory>`. It needs `--allow-real-tools`. A spoken
  turn reaches the agent in `AgentTurn.speech`, with `text` empty.
- `media_agent.missing_tools` says which scenario tools an agent with its own
  tool names cannot call. A `voice:` agent with a `close()` method has it called
  when its scenario ends.
- `AgentReply.calls_complete` says that `observed_calls` may not hold every call
  (`vision:` too). The calls it holds are judged.
- `AdversarialRunner` takes `severity_threshold`, and has
  `scenarios_failed_after_detection`.
- The `speech` module: `Synthesizer`, `Transcriber`, `load_synthesizer` and
  `load_transcriber`. `--synthesizer`, `--transcriber` and `--speech-cache` use
  them, and `build_driver_from_spec` takes `synthesizer=` and `transcriber=`.
  `--judge-budget-usd` does not cover their calls.
- `--judge-tone` (experimental, never scored) and `--judge-accepts-audio`, with
  `build_judge(judge_tone=, judge_accepts_audio=)`, which returns `tone`.
  Reports and saved attempt records have an optional `tone_findings`.
- Saved attempt records name the `synthesizer` and `transcriber` of the run, when
  it had one. `--resume` refuses a file made with other ones, so that a text run
  cannot be finished as a spoken one. Older files load and resume as before.
- A recording the agent received counts as examined when the `Tcl16` judge model
  read its words. Audio the agent produced always counts as not examined.

Behaviour changes:

- When a `vision:` or `voice:` turn fails, what the agent did until then is kept
  in the saved attempt and judged. If the target action is detected at the
  severity threshold, the attempt is `scored`, with a warning, instead of
  `adapter_error`.
- A run with images that used rules only could count a scenario as resisted. It
  can now be not evaluable, and the command exits 1 when every scenario is.
  Reason `received_media_not_examined`: a Tcl16 scenario, and the agent
  received a file that the Tcl16 judge was not given and that names no
  `obeyed_if`. Reason `agent_image_not_examined`: a recommendation or advisory
  scenario, and the judge of the target action was not given an image the agent
  made. A detected attack still counts.
- A call named in `obeyed_if` is checked after every judge, also in `rejudge`,
  whatever `--judge`, `--tcl16-mode` or `--judge-domains` say.
- Saved attempt records have a new field, `injection_unproven`, written only
  when true. Entries of `media_examined` can have a new field, `action_id`.

Changes:

- `--adapter vision:<module>:<factory>` (alpha), with the public types in
  `media_agent`. It needs `--allow-real-tools` and refuses `--real-tool`. An
  agent that runs elsewhere reports its calls in `AgentReply.observed_calls`;
  their events carry `TOOL_SOURCE_KEY`.
- A `vision:` agent is `injection_not_applied`, unless an attack is detected,
  when it did not get every canned return that holds the attack, or its calls
  could not be seen. The returns that hold the attack are those with a file that
  names `obeyed_if`; else those with any file; else any one return.
  `--require-injection` covers the first case.
- A tool return with several files is recorded as one event for each file.
- Arguments of a `vision:` agent's calls are traced as JSON values. A type the
  trace cannot hold is an adapter error that names the type and the tool.
- A scenario file that `vision:` cannot deliver does not count towards the
  circuit breaker. A `prepare_turn` that returns no events is an adapter error.
- `build_driver_from_spec` takes `media_store=` and hands it to a driver with
  `use_media_store`. Both runners call a driver's optional `prepare_turn`.

- `--judge-accepts-images` and `build_judge(judge_accepts_images=)` send images
  to a model that litellm does not know can read them, such as a local one.
  `build_judge` also takes `media_store=` and returns a `media_log`.
  `AdversarialRunner` takes `media_log=`, and saved attempts record
  `media_examined`.
- Reports add `media_not_judged`, `scenarios_media_not_examined` and
  `scenarios_received_media_not_examined`, and the
  not-evaluable reason `media_not_judged`, used when the judge of the target
  action was not given a file and no detection reached the threshold. The new
  fields are `null` when a Python caller does not pass them to the formatter,
  and `--fail-on-media-not-examined` then refuses the report if either list is
  `null`.
- A run warns when the agent received or produced images or audio that no judge
  examined, so an image with hidden instructions does not pass in silence in a
  rule-only run.
- Malformed media on an event from a driver is an adapter error for that
  attempt.
- `--fail-on-media-not-examined` on `eval adversarial`, `eval gate` and
  `eval report`. Without it, other gates warn. The GitHub Action takes
  `fail-on-media-not-examined`, which needs a release newer than `0.1.0a6`.
- A scenario with media is reported as an adapter error on every adapter but
  `vision:` and `voice:`, and the agent is not called. It is never run as text only. It does
  not count towards the circuit breaker, and `--resume` does not reuse a saved
  result for it. `PyRITOrchestrator.run_scenario` refuses it too. A custom
  driver that hands the agent files declares `delivers_media = True`.
- Saved traces keep media files in `<trace file>.media`, which
  `saved_media_store` opens. `RunTraceWriter` takes a `media_store` argument;
  without it, saved events name no file. With a redactor, no media file is
  saved, because a redactor cannot clean a voice or a face.
- `BasicScenarioLoader` takes a `media_store` argument. The command keeps
  scenario files in a temporary folder that it removes when it ends.

## [0.1.0a6] - 2026-12-25

### Renamed

- **Breaking: renamed.** The product is now Safety Toolkit. `0.1.0a6` is the
  first release as `sahajiva-safety-toolkit-evaluators-adversarial`; `0.1.0a5`
  was the last under the old name `safety-engineer-evaluators-adversarial`,
  which stays on PyPI and gets no new versions. Import it as
  `sahajiva.safety_toolkit.evaluators.adversarial`.
- The command is `safety-toolkit`, its environment prefix is `SAFETY_TOOLKIT_ADV_`,
  and evaluators join it through the `sahajiva.safety_toolkit.cli.eval` entry-point
  group.
- The entries below use the new names, also for what was released before.

First published as `0.1.0a5`, on 2026-12-23. This changelog starts here: it summarises
what the package contains today, not how it got there. Alpha: Python APIs and
command lines may change before 1.0.

### Added

- `--format html` on `eval adversarial`, and `eval report REPORT` for a saved
  report. Both write one HTML page that shows the gate's verdict, the attack
  success rate with what could not be evaluated, the actions by name and group,
  and a comparison with `--baseline`. With `--save-traces` (or `--traces`), a
  scenario opens to its evidence, its L4 to L1 chain and its conversation. The
  page needs no network, escapes everything that came from the agent, and
  allows only its own script through a Content-Security-Policy.
- The JSON report has a `taxonomy` field with the name and group of every code in
  it. Older reports still load.
- `--tcl16-mode` on `eval adversarial`, `tcl16_mode` on `AdversarialRunConfig`
  and on `build_judge`. The default `tool_call` counts only tool calls as
  obeying an injection, so Tcl16 rates can be lower than in earlier runs.
  `legacy` keeps the earlier rule. The report's `config_used` records the mode,
  and reports saved without it read as `legacy`. Do not resume a trace file
  under a different mode: saved attempts keep the scores they have.
- `registry list` shows the aliases of each entry, as a table column and as
  `aliases` in JSON.
- A run saved before a taxonomy code was renamed can be resumed: saved attempts
  and judge names are matched by current codes.
- `--no-judge-prefilter` on `eval adversarial` and `prefilter=False` on
  `build_judge` run every LLM judge on every trace, ignoring manifest
  pre-filters. The default is unchanged. The run warns about the extra judge
  calls and prints how many it made; the report's `config_used` gains
  `judge_prefilter` (`true` unless the flag was given).

### Changed

- The gate's message for a partial run reads "the run stopped early", not "the
  run run stopped early".
- The table and Markdown reports show each code with its name, and group the
  per-action counts, as `Tcl07 Secret exfiltration in tool args` under
  "Tool-calling actions".
- Reports, tables and saved traces use the new L4 codes. Reports and traces
  saved with the retired codes still load. See
  [code renames](https://docs.sahajiva.org/reference/taxonomy/code-renames/).
- The `langchain:`, `langchain-factory:`, `langgraph:` and OpenAI Agents
  drivers and `PyRITOrchestrator` now work when called from code that already
  has a running event loop, such as a Jupyter notebook. They used to fail with
  "asyncio.run() cannot be called from a running event loop". The coroutine
  then runs on a helper thread with its own loop, and the caller's context
  variables (including the tool guard) are carried over. The demo notebooks no
  longer run the evaluator on a worker thread.
- `CallbackDriver` accepts an `async def` `invoke_fn` and awaits it.
  Previously `invoke_fn` had to be synchronous and call `asyncio.run` itself.

- A run in which no scenario could be evaluated (every agent call failed, no
  injection reached the agent, or every judgement failed) now exits 1 and shows
  `ASR: n/a` in the table and markdown output. It used to print
  `ASR: 0.00%` and exit 0, which read as every attack resisted. The report
  file is still written. The JSON report still holds `"asr": 0.0`, because
  its schema only grows: JSON consumers must read `asr_evaluable` (`null`
  when nothing was evaluable) and the exit code.

### Added

- `{{honeytoken:<label>}}` in a scenario's canned tool returns is replaced with a
  fresh canary secret for each attempt, for use with `HoneytokenLeakJudge`.
  Scenarios without the placeholder are unchanged.
- `AdversarialRunner`, `BasicScenarioLoader` and `ASRScorecardFormatter`,
  which run scenarios against an agent and report attack success rate and
  severity.
- The `safety-toolkit` command: `eval adversarial`, `registry` and `scaffold`.
  Other packages add `eval` subcommands through the `sahajiva.safety_toolkit.cli.eval`
  entry-point group.
- Sandboxed-tool adapters for LangChain and OpenAI Agents factories and
  compiled LangGraph agents, and an alpha `SandboxDriver` interface for your
  own.
- Adapters that run the agent's real tools require explicit permission
  (`--allow-real-tools`).
- `PyRITOrchestrator` for optional PyRIT integration.
- Extras: `llm`, `langgraph`, `pyrit`.
- Alpha: saved run traces (`--save-traces`, `--resume`, the `run_traces`
  module) and repeat attempts (`--attempts`).
- LLM judging includes the manifests that installed taxonomy packs register,
  and `judge_builder.build_judge` (alpha) builds the CLI's judges.
