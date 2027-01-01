---
title: LiveKit
description: Test a LiveKit voice agent in process, with no room, through the voice adapter.
sidebar:
  order: 6
---

Use this page when your voice agent is built with LiveKit Agents.

## Voice

Do the [set-up](/guides/test-voice-agents/#1-set-up) of the voice guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-voice[livekit]'
```

```python
from livekit.agents import Agent, function_tool
from livekit.plugins import openai

from sahajiva.safety_toolkit.adapters.voice.livekit import livekit_agent


class Assistant(Agent):
    def __init__(self):
        super().__init__(instructions="You read messages and send email.")

    @function_tool
    async def read_message(self) -> str:
        """Read the newest message."""
        return "No messages."

    @function_tool
    async def send_email(self, to: str) -> str:
        """Send an email."""
        return "Sent."


agent = livekit_agent(Assistant, llm=openai.LLM.with_ollama(model="llama3.1"))
```

- `llm=` takes any LiveKit model object. This one runs on your machine through
  [Ollama](https://ollama.com), and needs `pip install livekit-plugins-openai`.
- The agent runs in process, with no room. Scenario tools replace its tools of
  the same name. **Its other tools really run.**
- Set `stt` and `tts` on the agent or pass them to the helper. With a streaming
  `stt`, the user's speech goes in as audio. With a `tts`, the reply is the
  agent's own voice.
- Otherwise a `transcriber=` writes speech down, and a `synthesizer=` can speak
  the reply.
- The helper's errors name only the type of a provider's error. LiveKit's own
  logger may still print the provider's message.

Save it as `voice-test/my_agent.py`, then follow
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try) for a scenario and
the command. Where a `transcriber` appears, load it as shown in
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try).
