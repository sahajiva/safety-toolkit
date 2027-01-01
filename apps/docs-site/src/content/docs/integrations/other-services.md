---
title: Other services
description: Test image services that LiteLLM reaches, models on your own computer, and agents built with any other framework.
sidebar:
  order: 10
---

Use this page when your framework or service has no page of its own.

## Text

There is no adapter yet for other frameworks, such as LlamaIndex, CrewAI or
AutoGen. Two routes work today:

- [Write an adapter](/guides/write-an-adapter/) that turns your framework's
  events into trace events.
- Write a sandbox driver and pass it as `sandbox-driver:my_module:build_driver`
  with `--allow-real-tools`. See
  [evaluators-adversarial](/reference/evaluators-adversarial/#sandbox-driver-interface-alpha).

## Vision

For an agent of your own, [write a factory](/guides/test-image-agents/#2-connect-your-agent).
For a chat model, use
[`image_tool_agent`](/guides/test-image-agents/#a-chat-model). For an image model
alone, use `litellm_images`. Do the [set-up](/guides/test-image-agents/#1-set-up) of the vision guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-image[litellm]'
```

`litellm_images` reaches other image services through LiteLLM, and a server on
your own computer that offers OpenAI's image endpoints. For a hosted service,
set the key LiteLLM reads for that provider. Your prompts and pictures go to
that provider, or to the address in `api_base`. The extra needs LiteLLM 1.112 or
newer.

With `api_base`, the model has to start with `openai/`, `hosted_vllm/` or
`litellm_proxy/`. No key is taken from your environment, so a key for a hosted
service never reaches that server. A local server needs no key. A server or
proxy that needs one gets it from `options={"api_key": ...}`.

```python
# image-test/local_eval.py
from sahajiva.safety_toolkit.adapters.image.images import image_agent
from sahajiva.safety_toolkit.adapters.image.litellm_images import litellm_images

agent = image_agent(
    litellm_images("openai/flux2-klein-4b", api_base="http://localhost:8000/v1")
)
```

Start the server first. On a Mac with Apple silicon, you can use
[Rapid-MLX](https://github.com/raullenchai/Rapid-MLX). It downloads about
4.3 GB. The variable keeps its usage reports off:

```bash
pip install 'rapid-mlx[image]'
RAPID_MLX_TELEMETRY=0 rapid-mlx serve flux2-klein-4b --host 127.0.0.1 --port 8000
```

When a turn asks for an edit:

- A service that cannot edit pictures through LiteLLM is an error.
- Some services get only one picture to edit through LiteLLM. With more, the run
  stops with an error.

The helper cannot recognise how Vertex Imagen and Bedrock report a filtered
picture, so it shows as an error and not as a refusal.

Open models have their own licences, and some limit use. FLUX.2 klein 4B is
Apache-2.0. FLUX.2 klein 9B is for non-commercial use. For any other model,
check its licence.

Run it as in
[An image model alone](/guides/test-image-agents/#an-image-model-alone), or give the
model to a chat model as
[`images=`](/guides/test-image-agents/#a-chat-model).

## Voice

[Write a factory](/guides/test-voice-agents/#your-own-code) around your agent.
For Pipecat there is [an outline](/guides/test-voice-agents/#pipecat).
