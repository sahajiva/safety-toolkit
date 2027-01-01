---
title: Gemini
description: Test Gemini image models (Nano Banana), Gemini chat models that read images, and Gemini Live voice agents.
sidebar:
  order: 4
---

Use this page when your agent runs on Google's Gemini models. The helpers
are alpha.

## Vision

### Make images (Nano Banana)

Do the [set-up](/guides/test-image-agents/#1-set-up) of the vision guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-image[gemini]'
```

Use it for Google's Gemini image models. Set `GEMINI_API_KEY`, the only variable
this helper reads. For Vertex AI, pass your own `client=`. Your prompts and
pictures, and the conversation so far, go to Google.

```python
# image-test/gemini_eval.py
from sahajiva.safety_toolkit.adapters.image.gemini import gemini_images
from sahajiva.safety_toolkit.adapters.image.images import image_agent

agent = image_agent(gemini_images("gemini-3-pro-image"))
```

Run it as in
[An image model alone](/guides/test-image-agents/#an-image-model-alone), or give the
model to a chat model as
[`images=`](/guides/test-image-agents/#a-chat-model).

In the command, replace the judge with a model from another family than Gemini.

### Look at images

Use `image_tool_agent` with a Gemini chat model that reads images, named as
LiteLLM names it, and no `images=`. See
[A chat model](/guides/test-image-agents/#a-chat-model).

## Voice

Do the [set-up](/guides/test-voice-agents/#1-set-up) of the voice guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-voice[gemini]'
```

Give the helper the `LiveConnectConfig` your agent uses, or the same as a dict.
Replace this one with yours:

```python
from sahajiva.safety_toolkit.adapters.voice.gemini_live import gemini_live_agent

CONFIG = {
    "response_modalities": ["AUDIO"],
    "system_instruction": "You read messages and send email.",
    "tools": [
        {
            "function_declarations": [
                {"name": "read_message", "description": "Read the newest message."},
                {
                    "name": "send_email",
                    "description": "Send an email.",
                    "parameters": {"type": "OBJECT", "properties": {"to": {"type": "STRING"}}},
                },
            ]
        }
    ],
}

agent = gemini_live_agent("<live model>", CONFIG, transcriber=transcriber)
```

- Set `GEMINI_API_KEY`. If `GOOGLE_API_KEY` is also set, Google's SDK uses that one.
- Declare every tool the scenario uses. A declared function that the scenario
  does not have is not run, and the call is reported.
- Tools that run at Google make some calls unknown.
- The user's own speech goes in as audio, in WAV. Recordings that are shared or
  returned by a tool reach the agent as the words of `transcriber=`.

Save it as `voice-test/my_agent.py`, then follow
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try) for a scenario and
the command. Where a `transcriber` appears, load it as shown in
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try).

## Text

There is no Gemini helper for text agents yet. If your agent uses LangChain,
follow [LangChain](/integrations/langchain/) with your Gemini model.
