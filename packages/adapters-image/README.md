# sahajiva-safety-toolkit-adapters-image

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/sahajiva/safety-toolkit/blob/main/packages/adapters-image/LICENSE)

Test agents that make pictures with the [Safety Toolkit](https://github.com/sahajiva/safety-toolkit).
Helpers run an image model behind `--adapter vision:`.
**Alpha**: may change in any release before 1.0.

## Install

The base package installs no service library. Each one is an extra:
`gemini`, `openai`, `flux`, `ideogram` and `litellm`.

```bash
pip install "sahajiva-safety-toolkit-adapters-image[litellm]"
```

## Helpers

| Helper | Module | Extra | Key |
|---|---|---|---|
| `gemini_images` | `gemini` | `gemini` | `GEMINI_API_KEY` |
| `openai_image_agent` | `openai_images` | `openai` | `OPENAI_API_KEY` |
| `flux_images` | `flux` | `flux` | `BFL_API_KEY` |
| `ideogram_images` | `ideogram` | `ideogram` | `IDEOGRAM_API_KEY` |
| `litellm_images` | `litellm_images` | `litellm` | The provider's; with `api_base`, only one in `options` |
| `image_tool_agent` | `tool_agent` | `litellm`, and the image helper's | Both providers' |

`image_tool_agent` is a chat model that calls an image model as a tool. Use it
for scenarios with tools. Leave out `images` for an agent that only looks at
pictures. The guide
[Test an agent that sees or makes images](https://docs.sahajiva.org/guides/test-image-agents/)
shows each helper, and what is sent where.

The helpers take text and pictures, not speech, so they work with `vision:`
only. No helper repeats a failed request on its own, unless `options` or your
own client says so.

`gemini_images` reads `GEMINI_API_KEY` only: for Vertex AI, pass `client=`.
`flux_images` takes FLUX.2, FLUX 3 image and FLUX 3.1 image models only. For
others, use `litellm_images`. With an OpenAI-style chat model on your own server
(`api_base` or `base_url` in `options`), no key is taken from the environment.

`litellm_images` and `image_tool_agent` have been tried with a real image model
on a local server (FLUX.2 klein 4B). The other helpers have been tried against
simulated servers only, and none against a hosted service. Requests to a hosted service cost money, and the judge budget does not
limit them. `openai_image_agent` leaves the responses stored at OpenAI.

Judge the pictures with an LLM judge whose model reads images. Rules read words
only.

## Your own image model

`image_agent` takes an `ImageModel`: its `open()` returns a session for one
scenario, whose `make(prompt, pictures)` returns a `MadeImage`.

```python
# my_eval.py, run with --adapter vision:my_eval:agent
from sahajiva.safety_toolkit.adapters.image.images import MadeImage, image_agent
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile


class MySession:
    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        png = draw(prompt, pictures)  # your model
        return MadeImage((AgentFile(png, "image/png"),))

    def close(self) -> None:
        pass


class MyModel:
    def open(self) -> MySession:
        return MySession()


agent = image_agent(MyModel())
```

`pictures` are the files of the user's turn, or else the pictures last made. The
prompt is recorded in the trace as a `make_image` tool call. A service's refusal,
or an answer in words only, is an answer; any other failure ends the conversation. An image model alone
cannot call tools, so a scenario with tools is an error.
In one turn, the calls the sandbox saw come before the reported `make_image`
calls. A turn that fails is an error, and the pictures made in it are not judged.
