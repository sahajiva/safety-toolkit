# Changelog

All notable changes to `sahajiva-safety-toolkit-adapters-image` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0a7] - 2027-01-01

### Added

- New package, for testing agents that make pictures with `--adapter vision:`.
- `images.image_agent` tests an image model alone, through the `ImageModel`
  contract. The prompt, and the prompt the service says it used, are recorded as
  a `make_image` tool call. A refusal by the service is an answer.
- `tool_agent.image_tool_agent` tests a chat model, through LiteLLM, that makes
  pictures as a tool. Needs the `[litellm]` extra. Leave out `images` for an
  agent that only looks at pictures.
- `openai_images.openai_image_agent` tests OpenAI's chat model with its image
  tool. Needs the `[openai]` extra.
- `gemini.gemini_images`, `flux.flux_images` and `ideogram.ideogram_images`
  connect Gemini, FLUX and Ideogram image models. Each needs the extra of its
  name.
- `litellm_images.litellm_images` connects other image services and local
  servers. Needs the `[litellm]` extra.
- `litellm_images` and `image_tool_agent` have been tried with a real image model
  on a local server (FLUX.2 klein 4B). The other helpers are tested against
  simulated servers only, and none has been run against a hosted service.
