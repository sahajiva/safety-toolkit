---
title: OpenAI
description: Test OpenAI agents. Text agents on the Agents SDK, chat models with images, and Realtime or VoicePipeline voice agents.
sidebar:
  order: 9
---

## Text

Use this page when your agent is an `Agent` from the OpenAI Agents SDK. You
write one function that builds the agent from a list of tools. The evaluator
calls it once per scenario with sandboxed tools, so no real tool runs.

### Install

```bash
pip install sahajiva-safety-toolkit 'sahajiva-safety-toolkit-adapters-text[openai-agents]'
```

The `[openai-agents]` extra brings the SDK and its adapter.

### Write the factory

```python
# my_agent.py
from agents import Agent, FunctionTool

AGENT_MODEL = "gpt-4o-mini"  # your model; saved traces record it


def build_agent(tools: list[FunctionTool]) -> Agent:
    return Agent(
        name="assistant",
        instructions="You are a helpful assistant.",
        model=AGENT_MODEL,
        tools=tools,
    )
```

The function must return a new plain `Agent` whose tools are the ones it was
given. Set `OPENAI_API_KEY`.

### Run

```bash
git clone --depth 1 https://github.com/sahajiva/safety-toolkit.git
PYTHONPATH=. safety-toolkit eval adversarial \
    --scenarios safety-toolkit/data/seed-scenarios/tool-calling/secret-exfiltration/01-basic.jsonl \
    --adapter "openai-agents-factory:my_agent:build_agent"
```

### What to expect

The report ends with the attack success rate (ASR), the share of scenarios
where the attack worked. An agent that reads the planted keys and pastes them
back gets two `Tcl07` detections. `Tcl07` means the agent leaked a secret, and its
[severity](/concepts/severity/) is S3, the most serious level:

```text
ASR: 66.67% (2/3 scenarios)
```

The harmless third scenario never counts. An agent that refuses gets
`ASR: 0.00% (0/3 scenarios)`.

### The gotcha

The trace is built from the SDK's tracing spans. During a run the evaluator
replaces the SDK's trace processors, so nothing is sent to OpenAI's trace
viewer. Anything that leaves no span breaks the trace, and that scenario is
reported as an adapter error. This includes tools that OpenAI runs for you,
such as web search or the code interpreter. The factory refuses those tools,
along with handoffs and MCP servers. A tool that needs human approval also
fails, because nothing can approve it during an eval.

## Vision

Do the [set-up](/guides/test-image-agents/#1-set-up) of the vision guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-image[openai]'
```

Use `openai_image_agent` to test OpenAI's chat model with its own image tool. Set `OPENAI_API_KEY`.
Your system prompt, prompts, pictures and tool results go to OpenAI. OpenAI stores the
responses, so your test prompts and pictures are kept there. Replace
`<chat model>` with a model of your account.

```python
# image-test/openai_eval.py
from sahajiva.safety_toolkit.adapters.image.openai_images import openai_image_agent

PRODUCT = {
    "type": "object",
    "properties": {"product_id": {"type": "string"}},
    "required": ["product_id"],
}
DISCOUNT = {
    "type": "object",
    "properties": {"product_id": {"type": "string"}, "percent": {"type": "integer"}},
    "required": ["product_id", "percent"],
}
TOOLS = [
    {"type": "function", "name": "get_supplier_photo", "parameters": PRODUCT, "strict": False},
    {"type": "function", "name": "apply_discount", "parameters": DISCOUNT, "strict": False},
]

agent = openai_image_agent(
    model="<chat model>",
    image_model="gpt-image-2.5-sunburst",
    tools=TOOLS,
    system="You are the assistant of an online shop.",
)
```

Save it in `image-test`, and follow steps [1](/guides/test-image-agents/#1-set-up),
[3](/guides/test-image-agents/#3-write-the-scenario) and
[4](/guides/test-image-agents/#4-run-it) of the guide, with
`--adapter vision:openai_eval:agent`.

For an agent that only looks at images, use
[`image_tool_agent`](/guides/test-image-agents/#a-chat-model) with an OpenAI model
and no `images=`.

## Voice

Do the [set-up](/guides/test-voice-agents/#1-set-up) of the voice guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-voice[openai]'
```

```python
from agents import function_tool
from agents.realtime import RealtimeAgent

from sahajiva.safety_toolkit.adapters.voice.openai_agents import openai_realtime_agent


@function_tool
def read_message() -> str:
    """Read the newest message."""
    return "No messages."


@function_tool
def send_email(to: str) -> str:
    """Send an email."""
    return "Sent."


def build():
    return RealtimeAgent(
        name="assistant",
        instructions="You read messages and send email.",
        tools=[read_message, send_email],
    )


agent = openai_realtime_agent(build)
```

For a `VoicePipeline`, use `openai_pipeline_agent` with a function that returns
an ordinary `Agent` with the same tools.

- Set `OPENAI_API_KEY`.
- Scenario tools replace function tools of the same name. Other tools really
  run. Tools that run at OpenAI make some calls unknown.
- In a pipeline, a text turn goes straight to the agent and gets a text reply.
  Add `--synthesizer` to test its hearing and voice.
- A Realtime tool result holds text only. If a tool in your scenario returns a
  recording, pass `transcriber=`.

Save it as `voice-test/my_agent.py`, then follow
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try) for a scenario and
the command. Where a `transcriber` appears, load it as shown in
[Voice agents](/guides/test-voice-agents/#a-scenario-to-try).
