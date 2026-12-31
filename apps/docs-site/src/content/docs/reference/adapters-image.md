---
title: adapters-image
description: Helpers that test Gemini, OpenAI, FLUX, Ideogram and other image models behind the vision adapter.
sidebar:
  order: 6
---

Helpers that run an image model behind `--adapter vision:` (alpha).
[Vision agents](/guides/test-image-agents/#use-a-ready-helper) says which one to
use. `litellm_images` and `image_tool_agent` have been tried with a
real image model on a local server. The other helpers have been tried against
simulated servers only, and none against a hosted service.

## Install

The base package installs no service library. Each one is an extra: `gemini`,
`openai`, `flux`, `ideogram` or `litellm`.

```bash
pip install 'sahajiva-safety-toolkit-adapters-image[gemini]'
```

This package is not on PyPI yet. Until a release newer than `0.1.0a6`, install
it from a clone, as the guide shows.

## Public API

Import each name from `sahajiva.safety_toolkit.adapters.image.<module>`. An
agent helper returns a factory for `--adapter vision:<module>:<name>`.

- **`images.image_agent(images)`** The image model alone.
- **`tool_agent.image_tool_agent(*, chat_model, images=None, tools=(), system="", max_steps=10, options=None)`** A chat model, through LiteLLM. With `images`, it can call `make_image`.
- **`openai_images.openai_image_agent(*, model, image_model=None, tools=(), system="", client=None, max_steps=10)`** OpenAI's chat model with its image tool.
- **`gemini.gemini_images(model, *, client=None, config=None)`** A Gemini image model.
- **`flux.flux_images(model="flux-2-pro", *, api_key=None, timeout=300, options=None)`** A FLUX image model of Black Forest Labs.
- **`ideogram.ideogram_images(model="ideogram-4-6", *, api_key=None, timeout=300, options=None)`** An Ideogram model.
- **`litellm_images.litellm_images(model, *, api_base=None, options=None)`** Other services, and servers with OpenAI's image endpoints.

## Keys and editing

| Helper | Service | Extra | Key |
|---|---|---|---|
| `gemini_images` | Gemini | `gemini` | `GEMINI_API_KEY` |
| `openai_image_agent` | OpenAI | `openai` | `OPENAI_API_KEY` |
| `flux_images` | Black Forest Labs | `flux` | `BFL_API_KEY` |
| `ideogram_images` | Ideogram | `ideogram` | `IDEOGRAM_API_KEY` |
| `litellm_images` | Others, local servers | `litellm` | The provider's |

| Helper | Edits pictures | Reports the prompt the service used |
|---|---|---|
| `gemini_images` | Yes | No |
| `openai_image_agent` | Yes | If the service returns one |
| `flux_images` | Yes | If the service returns one |
| `ideogram_images` | Yes | If the service returns one |
| `litellm_images` | If the service can | If the service returns one |

`image_tool_agent` takes `gemini_images`, `flux_images`, `ideogram_images` or
`litellm_images`. It needs the `litellm` extra and the image helper's, and the
keys of both providers. It edits and reports as the image helper does.

## Behaviour

The helpers take no speech and work with `vision:` only. No helper repeats a
failed request on its own, unless `options` or your own client says so.

The last four return an `ImageModel`, for `image_agent` or `image_tool_agent`.
You can write your own: its `open()` returns a session for one scenario, whose
`make(prompt, pictures)` returns a `MadeImage`.

A missing extra raises a `ConfigError` that names it. So does a missing key of
`gemini_images`, `flux_images`, `ideogram_images` or `openai_image_agent`. A key
that LiteLLM misses is an `AdapterError`. A refusal by a service is an answer,
except where the helper cannot recognise it, as with Vertex Imagen and Bedrock
through `litellm_images`. Any other failure is an `AdapterError`, and the agent
takes no further turn.

With `api_base`, `litellm_images` takes no key from the environment. The model
has to start with `openai/`, `hosted_vllm/` or `litellm_proxy/`. The same holds
for the key of an OpenAI-style chat model of `image_tool_agent` with `api_base`
or `base_url` in `options`. The `litellm` extra needs LiteLLM 1.112 or newer.

`gemini_images` reads `GEMINI_API_KEY` only. For Vertex AI, pass `client=`.
`flux_images` takes FLUX.2, FLUX 3 image and FLUX 3.1 image models only. Reach
others through `litellm_images`.

Requests to a hosted service cost money, and the judge budget does not limit
them. `openai_image_agent` leaves the responses stored at OpenAI.

The [package README](https://github.com/sahajiva/safety-toolkit/tree/main/packages/adapters-image#readme)
has the same in short.
