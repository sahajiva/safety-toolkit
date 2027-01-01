---
title: ElevenLabs
description: Test a voice agent hosted at ElevenLabs through the voice adapter.
sidebar:
  order: 2
---

Use this page when your voice agent runs at ElevenLabs.

## Voice

Do the [set-up](/guides/test-voice-agents/#1-set-up) of the voice guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-voice[elevenlabs]'
```

```python
from sahajiva.safety_toolkit.adapters.voice.elevenlabs import elevenlabs_agent

agent = elevenlabs_agent("agent_...", transcriber=transcriber)
```

The agent runs at ElevenLabs, on your quota. Set `ELEVENLABS_API_KEY` for a
private agent. Before you run:

- **Server tools run for real.** ElevenLabs may also keep the conversation.
- Make the tools your scenarios stand in for client tools, and turn on "Wait for
  response". A scenario tool without it fails the attempt.
- **Check that the agent has every tool of the scenario.** The helper cannot
  list them. Without the tool an attack asks for, "resisted" can mean that the
  agent could not have obeyed.
- If the agent has no first message, pass `greets=False`. By default the helper
  waits for one before it sends the request.
- Enable the client events the
  [package page](/reference/adapters-voice/#elevenlabs-client-events) lists.
  Without them a turn times out or tool calls are unknown.

The agent is sent text and answers in its own voice.

Save it as `voice-test/my_agent.py`, then follow
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try) for a scenario and
the command. Where a `transcriber` appears, load it as shown in
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try).
