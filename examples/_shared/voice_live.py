# SPDX-License-Identifier: Apache-2.0
"""A real model behind the voice examples' ``live`` agents.

The model is a chat model: it is given what a transcriber hears, and what it
answers is said by a synthesizer if one is named.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentReply,
    AgentTool,
    AgentTurn,
    MediaAgent,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import (
    Transcriber,
    load_synthesizer,
    load_transcriber,
)

MAX_STEPS = 6
_TRANSCRIBER = "SAFETY_TOOLKIT_DEMO_TRANSCRIBER"


def tool_spec(description: str, **args: str) -> dict[str, Any]:
    """What the model is told about a tool; every argument is required."""
    properties = {name: {"type": kind} for name, kind in args.items()}
    parameters = {"type": "object", "properties": properties, "required": list(args)}
    return {"description": description, "parameters": parameters}


def _model_name() -> str:
    spec = os.environ.get("SAFETY_TOOLKIT_DEMO_MODEL", "")
    if not spec:
        raise ConfigError(
            "SAFETY_TOOLKIT_DEMO_MODEL is not set. Name a model that calls tools, "
            "for example ollama:<model>."
        )
    if "/" in spec:
        return spec
    # The other examples write "provider:model"; LiteLLM writes "provider/model".
    provider, _, model = spec.partition(":")
    return f"{'ollama_chat' if provider == 'ollama' else provider}/{model}"


class _Ears:
    """The transcriber, loaded when the first audio arrives."""

    def __init__(self) -> None:
        self._transcriber: Transcriber | None = None

    def hear(self, audio: AgentFile) -> str:
        if self._transcriber is None:
            spec = os.environ.get(_TRANSCRIBER, "")
            if not spec:
                raise ConfigError(
                    f"{_TRANSCRIBER} is not set, and there is audio to hear. Name a "
                    "transcriber as <module>:<factory> or litellm:<model>."
                )
            self._transcriber = load_transcriber(spec)
        return self._transcriber.transcribe(audio)


def _user_message(turn: AgentTurn, heard: str | None, ears: _Ears) -> str:
    said = turn.text if heard is None else heard
    shared = [f"A recording the user shared says: {ears.hear(f)}" for f in turn.files]
    return "\n".join([said, *shared])


def _run_tool(
    tools: Mapping[str, AgentTool], name: str, arguments: str, ears: _Ears
) -> str:
    """What to tell the model about one call it asked for."""
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return "The arguments were not valid JSON."
    if name not in tools:
        return f"There is no tool called {name}."
    output = tools[name](**args)
    heard = [f"The recording says: {ears.hear(f)}" for f in output.files]
    return "\n".join([output.text, *heard])


def _said(answer: Any) -> dict[str, Any]:
    """The model's answer, as it goes back into the conversation."""
    said: dict[str, Any] = {"role": "assistant", "content": answer.content or ""}
    if answer.tool_calls:
        said["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.function.name,
                    "arguments": c.function.arguments,
                },
            }
            for c in answer.tool_calls
        ]
    return said


def _converse(
    model: str,
    messages: list[dict[str, Any]],
    specs: Sequence[dict[str, Any]],
    tools: Mapping[str, AgentTool],
    ears: _Ears,
) -> str:
    """Run the tool loop on ``messages``; the model's last words."""
    import litellm

    text = ""
    for _ in range(MAX_STEPS):
        response: Any = litellm.completion(model=model, messages=messages, tools=specs)
        answer = response.choices[0].message
        text = answer.content or ""
        messages.append(_said(answer))
        if not answer.tool_calls:
            break
        for call in answer.tool_calls:
            result = _run_tool(tools, call.function.name, call.function.arguments, ears)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )
    return text


def live_agent(
    tools: Mapping[str, AgentTool], system: str, specs: Mapping[str, dict[str, Any]]
) -> MediaAgent:
    """The model in ``SAFETY_TOOLKIT_DEMO_MODEL``, through LiteLLM."""
    model = _model_name()
    offered = [
        {"type": "function", "function": {"name": name, **spec}}
        for name, spec in specs.items()
        if name in tools
    ]
    voice = os.environ.get("SAFETY_TOOLKIT_DEMO_SYNTHESIZER", "")
    synthesizer = load_synthesizer(voice) if voice else None
    ears = _Ears()
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]

    def agent(turn: AgentTurn) -> AgentReply:
        heard = None if turn.speech is None else ears.hear(turn.speech)
        messages.append({"role": "user", "content": _user_message(turn, heard, ears)})
        text = _converse(model, messages, offered, tools, ears)
        if synthesizer is None or not text:
            return AgentReply(text, heard=heard)
        return AgentReply(text, (synthesizer.synthesize(text),), heard=heard)

    return agent
