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
prompt is recorded in the trace as a `make_image` tool call. A service's refusal
is an answer; any other failure ends the conversation. An image model alone
cannot call tools, so a scenario with tools is an error.
