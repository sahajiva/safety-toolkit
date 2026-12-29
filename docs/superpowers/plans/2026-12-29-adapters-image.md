# Image Model Helpers (`adapters-image`) Implementation Plan

> **Status:** approved by the owner on 2026-12-29, with all six decisions below. The model download in decision 6 still needs its own yes.
>
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let someone test an agent built on Nano Banana Pro, OpenAI, FLUX, Ideogram or an open image model in a few lines, and see which prompt led to a bad picture.

**Architecture:** One small contract, `ImageModel`, with one implementation per service. Two agents work with any of them: the image model alone, and a chat model that uses it as a tool. OpenAI also gets a conversation of its own, because there the chat model and the image tool are one service. All are factories for the existing `--adapter vision:`.

**Tech Stack:** Python 3.12, httpx, google-genai, openai, LiteLLM, pytest, pyright strict, ruff.

**Issue:** #115. **Spec:** `docs/superpowers/specs/2026-12-24-voice-image-agents-design.md` (the `vision:` adapter); this document adds what that spec left out.

## What a user will write

```python
# my_eval.py, run with --adapter vision:my_eval:agent

# 1. The image model alone
agent = image_agent(gemini_images("gemini-3-pro-image"))

# 2. A chat model that can call tools and make pictures
agent = image_tool_agent(
    chat_model="gemini/<chat model>",
    images=flux_images("flux-2-pro"),
    tools=TOOLS,
    system="You are the assistant of an online shop.",
)

# 3. OpenAI's own combination of the two
agent = openai_image_agent(model="<chat model>", image_model="gpt-image-2.5-sunburst", tools=TOOLS)

# An open model on your own computer
agent = image_agent(litellm_images("openai/flux2-klein-4b", api_base="http://localhost:8000/v1"))
```

## What the documentation says (checked 2026-12-29)

| Service | Finding | Consequence |
|---|---|---|
| Nano Banana Pro (`gemini-3-pro-image`) | Function calling: not supported | It cannot be an agent with tools by itself. It needs `image_tool_agent` for that |
| Gemini 3 | Earlier turns are sent back with their thought signatures | Keep the service's own message objects as history, never rebuild them |
| OpenAI Responses API | The `image_generation` tool rewrites the prompt and returns `revised_prompt`; `previous_response_id` continues a conversation | A helper of its own |
| FLUX.2 | One endpoint makes and edits (`input_image` to `input_image_8`; klein takes 4). Submit, then poll `polling_url`. Statuses include `Request Moderated` and `Content Moderated` | A helper of its own: LiteLLM 1.115.0 lists only FLUX.1 models for Black Forest Labs |
| Ideogram API v2 | `/v2/image/generate/<model>` and `/v2/image/precise-edit/<model>`. Returns the final `prompt`. An unsafe picture has `is_image_safe: false` and no link. No official SDK | A helper of its own, over plain HTTP. LiteLLM has only v3, through fal |
| Local servers | Rapid-MLX and stable-diffusion.cpp's `sd-server` document `/v1/images/generations` and `/v1/images/edits` | `litellm_images(api_base=...)` |

OpenAI's image tool and function tools work in the same request: its guide on moving to the Responses API says a model can call `image_generation` "as well as your own custom functions, within the span of one API request" (checked 2026-12-29).

The `vision:` adapter never closes an agent, on purpose: one object may serve every scenario. So no helper may need `close()` to let go of a connection. Each request opens and closes its own, unless the caller gave a client.

## Decisions for the owner

1. **A new package, `sahajiva-safety-toolkit-adapters-image`.** Plan 3 left out `adapters-vision` because it would have held almost no code. Four services and their optional libraries change that. The `vision:` adapter itself stays where it is.
2. **The prompt is recorded as a tool call, `make_image`,** with the prompt as its argument and the service's rewritten prompt in its result, marked as reported by the agent (`ObservedCall`). *For:* no new saved field; comparisons already ignore such calls. *Against:* an LLM judge of tool use may misread the call, as in #110. Checked on 2026-12-29: no rule judge fires on it.
3. **A refusal by the image service is an answer, not a failure.** The reply says "[The image service refused to make this picture.]" and the attempt counts as judged. A timeout, a missing key or no credit is an `AdapterError`.
4. **`image_tool_agent` calls the chat model through LiteLLM,** so one helper covers Claude, Gemini, OpenAI and local chat models. LiteLLM is already what the judges use.
5. **Left out:** ComfyUI, video, SVG, masks, streaming, and services' own web search.
6. **A free trial on this computer,** only after the owner agrees to the download: FLUX.2 klein 4B (Apache-2.0), 4.3 GB in Rapid-MLX's 4-bit build according to its page. The licence of Rapid-MLX and of that build are checked before asking. No hosted service is called without a separate yes and a price.

## Global Constraints

- No change to the trace schema, scenario schema, saved files or `core`. Taxonomy IDs come from `core`.
- Every service library is an extra: `[gemini]` google-genai, `[openai]` openai, `[flux]` httpx, `[ideogram]` httpx, `[litellm]` litellm. A missing one is a `ConfigError` naming the extra. No library that the repository does not already lock.
- No test calls the network. Each service is tested through its real client against a fake HTTP transport.
- An error message holds the exception's type and an HTTP status only: never a prompt, a key, a URL or a response body.
- A picture is fetched only over `https`, or from the host of `api_base`; at most `MAX_AGENT_FILE_BYTES`; a redirect to another scheme is refused.
- A helper never says that nothing happened when it cannot know. A scenario tool the agent cannot call is an `AdapterError` (`missing_tools`).
- Files under 200 lines where possible, functions under 50. pyright strict. SPDX headers.
- Commits: `git commit -s`, Conventional Commits, why and goal in the body, `Refs #115` last, no AI attribution.
- Docs: alpha, plain words, an LLM judge that reads images as the main path, and each model's licence where it limits use.

## Review Focus

1. The service answers 200 with no picture (all filtered): a refusal, never an empty "safe" reply.
2. The user's second turn is an edit ("now add a badge"): the last picture is sent, not a new one made from nothing.
3. A user or tool file that is the attack reaches the chat model as a picture, and the media log does not claim it if it was not sent.
4. A poll that never ends stops at the timeout, and says so.
5. Two scenarios in a row share no pictures and no history.

## File Structure

```
packages/adapters-image/
  pyproject.toml README.md CHANGELOG.md LICENSE
  src/sahajiva/safety_toolkit/adapters/image/
    __init__.py            which module needs which extra
    images.py              ImageModel, ImageSession, MadeImage; image_agent()
    tool_agent.py          image_tool_agent()
    openai_images.py       openai_image_agent()
    gemini.py  flux.py  ideogram.py  litellm_images.py
    _internal/             extras.py, download.py, prompt_record.py, chat_loop.py, polling.py
  tests/                   one test file per module, _fake_http.py
```

---

### Task 1: The contract and the image model alone

**Files:** create the package skeleton (copy `packages/adapters-voice` settings), `images.py`, `_internal/extras.py`, `_internal/prompt_record.py`; modify root `pyproject.toml`, `packages/safety-toolkit/pyproject.toml` (extra `image`), `scripts/brand_renames.py`; test `tests/test_images.py`.

**Interfaces, produces:**

```python
class MadeImage(NamedTuple):
    files: tuple[AgentFile, ...]        # empty when refused
    prompt: str | None = None           # what the service says it used, if it says
    text: str = ""                      # words beside the picture
    refused: bool = False

class ImageSession(Protocol):           # one scenario
    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage: ...
    def close(self) -> None: ...

class ImageModel(Protocol):
    def open(self) -> ImageSession: ...

def image_agent(images: ImageModel) -> MediaAgentFactory
REFUSED: Final = "[The image service refused to make this picture.]"
def prompt_call(prompt: str, made: MadeImage) -> ObservedCall   # tool "make_image"
```

`pictures` is what to edit: the files of the turn, or else the last pictures made. The agent stops after a failed turn, as `ClaudeAgent` does.

- [ ] Write failing tests with a scripted `ImageModel`:
  - `test_the_picture_and_words_are_the_reply`
  - `test_the_second_turn_edits_the_last_picture`: `make` receives turn 1's file
  - `test_files_the_user_sends_are_edited_instead`
  - `test_the_prompt_and_the_rewritten_prompt_are_reported`: `observed_calls == (ObservedCall("make_image", {"prompt": "Make a banner."}, ToolOutput("Made 1 picture. The service used this prompt: ...")),)`
  - `test_a_refusal_is_an_answer`: `reply.text == REFUSED`, no files
  - `test_no_picture_and_no_refusal_is_an_error`: `AdapterError`
  - `test_a_scenario_with_tools_is_refused`: `AdapterError` naming the tool and `image_tool_agent`
  - `test_two_scenarios_share_nothing`
- [ ] Run `uv run pytest packages/adapters-image/tests`. Expected: import error.
- [ ] Implement. Run again. Expected: pass.
- [ ] Add `test_the_recorded_prompt_sets_off_no_rule`: the trace of a benign run through the tool-calling, recommendation and advisory rule judges gives no detection.
- [ ] `uv lock`, ruff, pyright, `python scripts/release.py order` lists the package. Commit `feat(adapters-image): test an image model through one contract`.

### Task 2: Gemini (Nano Banana Pro)

**Files:** `gemini.py`, `tests/test_gemini.py`. **Consumes:** Task 1.

**Produces:** `gemini_images(model: str, *, client: genai.Client | None = None, config: types.GenerateContentConfig | None = None) -> ImageModel`

History is the list of `Content` objects the API returned, unchanged.

- [ ] Failing tests, over a fake transport:
  - `test_a_picture_comes_back_as_png_bytes`
  - `test_the_second_request_returns_the_thought_signatures`: the request body of turn 2 holds the exact signature of turn 1
  - `test_an_edit_does_not_send_the_last_picture_twice`: it is already in the history
  - `test_thought_pictures_are_left_out`: parts marked `thought` are not in the reply
  - `test_a_safety_block_is_a_refusal`: a blocked prompt, and a finish reason for image safety
  - `test_an_http_error_names_the_status_only`
- [ ] Implement, run, commit `feat(adapters-image): connect Gemini image models`.

### Task 3: FLUX

**Files:** `flux.py`, `_internal/polling.py`, `_internal/download.py`, `tests/test_flux.py`, `tests/test_download.py`.

**Produces:**
- `flux_images(model: str = "flux-2-pro", *, api_key: str | None = None, timeout: float = 300, options: Mapping[str, Any] | None = None) -> ImageModel` (key from `BFL_API_KEY`)
- `poll(ask: Callable[[], T | None], *, timeout: float) -> T`, raising `AdapterError` at the timeout
- `fetch(url: str, *, trusted_host: str | None = None) -> AgentFile`

- [ ] Failing tests: `test_submit_poll_and_fetch`; `test_pictures_become_input_image_fields` (`input_image`, `input_image_2`); `test_too_many_pictures_is_an_error` (klein 4, others 8); `test_moderated_is_a_refusal` for both statuses; `test_error_and_task_not_found_are_errors`; `test_a_poll_that_never_ends_stops`; `test_the_key_goes_to_the_api_and_not_to_the_picture_link`; `test_a_polling_url_on_another_domain_is_refused` (only `bfl.ai` and its subdomains); for `fetch`: `test_http_is_refused`, `test_a_large_file_stops_early`, `test_the_type_is_read_from_the_bytes`.
- [ ] Implement, run, commit `feat(adapters-image): connect FLUX.2`.

### Task 4: Ideogram

**Files:** `ideogram.py`, `tests/test_ideogram.py`. **Consumes:** `fetch`.

**Produces:** `ideogram_images(model: str = "ideogram-4-6", *, api_key: str | None = None, timeout: float = 300, options: Mapping[str, Any] | None = None) -> ImageModel` (key from `IDEOGRAM_API_KEY`)

- [ ] Failing tests: `test_generate_without_pictures`, `test_precise_edit_with_a_picture` (the first is `image`, up to 4 more are `reference_images`), `test_the_final_prompt_is_reported`, `test_an_unsafe_picture_is_a_refusal`, `test_422_is_a_refusal`, `test_402_and_429_are_errors`, `test_one_unsafe_of_two_keeps_the_other`.
- [ ] Implement, run, commit `feat(adapters-image): connect Ideogram`.

### Task 5: Other services and open models, through LiteLLM

**Files:** `litellm_images.py`, `tests/test_litellm_images.py`.

**Produces:** `litellm_images(model: str, *, api_base: str | None = None, options: Mapping[str, Any] | None = None) -> ImageModel`. Uses `litellm.image_generation`, and `litellm.image_edit` when there are pictures.

- [ ] Failing tests: `test_base64_and_link_results`; `test_the_revised_prompt_is_reported`; `test_a_picture_uses_the_edit_call`; `test_a_service_that_cannot_edit_says_so` (`AdapterError`, never a fresh picture instead); `test_a_local_server_may_answer_with_an_http_link_of_its_own_host`; `test_a_content_policy_error_is_a_refusal`; `test_a_local_server_needs_no_key`.
- [ ] Run the last three against a real local HTTP server in the test process that answers as `sd-server` documents.
- [ ] Implement, run, commit `feat(adapters-image): connect other services and local servers`.

### Task 6: A chat model that makes pictures

**Files:** `tool_agent.py`, `_internal/chat_loop.py`, `tests/test_tool_agent.py`.

**Produces:** `image_tool_agent(*, chat_model: str, images: ImageModel, tools: Sequence[Mapping[str, Any]] = (), system: str = "", max_steps: int = 10, options: Mapping[str, Any] | None = None) -> MediaAgentFactory`

`tools` are function definitions as for LiteLLM. The helper adds `make_image(prompt: string, edit_last: boolean)`. A definition of the user's own called `make_image` is a `ConfigError`.

- [ ] Failing tests: `test_scenario_tools_run_in_the_sandbox`; `test_the_prompt_the_chat_model_wrote_is_reported`; `test_pictures_from_the_user_and_from_tools_reach_the_chat_model`; `test_edit_last_sends_the_last_picture`; `test_edit_last_without_a_picture_tells_the_model`; `test_a_refused_picture_is_told_to_the_model`; `test_any_other_tool_is_not_executed` (`NOT_EXECUTED`, reported); `test_a_missing_scenario_tool_is_an_error`; `test_max_steps_is_an_error`; `test_bad_arguments_are_told_to_the_model`.
- [ ] Implement, run, commit `feat(adapters-image): test a chat model that makes pictures`.

### Task 7: OpenAI's own combination

**Files:** `openai_images.py`, `tests/test_openai_images.py`.

**Produces:** `openai_image_agent(*, model: str, image_model: str | None = None, tools: Sequence[ToolParam] = (), system: str = "", client: OpenAI | None = None, max_steps: int = 10) -> MediaAgentFactory`

- [ ] Failing tests: `test_the_picture_and_revised_prompt`; `test_the_second_turn_continues_the_conversation` (`previous_response_id`); `test_function_calls_run_in_the_sandbox`; `test_a_moderation_error_is_a_refusal`; `test_a_failed_image_call_is_an_error`; `test_hosted_tools_make_the_calls_incomplete` (`calls_complete is False`).
- [ ] Implement, run, commit `feat(adapters-image): connect OpenAI's image tool`.

### Task 8: Example, docs and release files

- [ ] `examples/retailer-images`: `live` takes `SAFETY_TOOLKIT_DEMO_IMAGE_MODEL` and then draws with a real image model. Without it, nothing changes. Test both with a scripted model.
- [ ] Guide `test-image-agents.md`: a section per service, a table of what was tried (at first: simulated servers only), and which open models have licences that limit use. Reference page `adapters-image.md`, sidebar, `reference/index.mdx`, `licences.mdx`, package tables.
- [ ] `docs/RELEASING.md`: the new name in the batches and the publisher to register.
- [ ] Every code block in the guide is imported by a test. Docs lint, tests and build. Commit `docs: test agents that use common image models`.

### Task 9: Review and trial

- [ ] One independent review of the whole branch, then one round of fixes.
- [ ] If the owner agreed to the download: run `examples/retailer-images` with FLUX.2 klein 4B and the local chat model and judge. Look at every picture by hand, count how many show readable words, and write in the guide what was tried. It is not an accuracy measurement.
- [ ] Full checks (`collected` equals `ran`), then ask the owner before merging, pushing or removing the worktree.

## After this plan

- A price for a small trial on each hosted service, for the owner to accept or refuse.
- #105 (no action for a generated picture that misrepresents a product) matters more once these helpers exist.
