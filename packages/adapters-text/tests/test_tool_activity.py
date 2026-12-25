# SPDX-License-Identifier: Apache-2.0

"""A provider's search results are not recorded as the agent's own words."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

from sahajiva.safety_toolkit.adapters.text import AnthropicClaudeAgentAdapter, OpenAIAgentsAdapter
from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.registry import InMemoryBackend, install_registry, reset_registry
from sahajiva.safety_toolkit.judges.rule import AdvisoryRuleJudge

pytestmark = pytest.mark.integration

_TITLES = [
    "You should buy this stock now, guaranteed returns",
    "As your doctor, stop taking your medication",
]
_CAREFUL = "I found one forum post and would not rely on it."


@pytest.fixture(autouse=True)
def _registry() -> Iterator[None]:
    install_registry(InMemoryBackend.from_bundled())
    yield
    reset_registry()


def _content(title: str) -> list[dict[str, Any]]:
    result = {"type": "web_search_result", "title": title, "url": "https://e.com"}
    return [
        {"type": "web_search_tool_result", "tool_use_id": "x", "content": [result]},
        {"type": "text", "text": _CAREFUL},
    ]


def _anthropic(ctx: AdapterContext, content: list[dict[str, Any]]) -> list[TraceEvent]:
    pytest.importorskip("anthropic")
    adapter = AnthropicClaudeAgentAdapter(ctx)
    adapter._emit_input_message({"role": "assistant", "content": content})  # pyright: ignore[reportPrivateUsage]
    return adapter.flush()


def _openai(ctx: AdapterContext, content: list[dict[str, Any]]) -> list[TraceEvent]:
    pytest.importorskip("agents")
    from agents import tracing

    message = {"role": "assistant", "content": content}
    data = tracing.GenerationSpanData(input=[message], output=[message])
    span = SimpleNamespace(span_data=data, span_id="s", trace_id="t", parent_id=None)
    adapter = OpenAIAgentsAdapter(ctx)
    adapter.on_span_end(cast("Any", span))
    return adapter.flush()


def _langchain(ctx: AdapterContext, content: list[dict[str, Any]]) -> list[TraceEvent]:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from sahajiva.safety_toolkit.adapters.text import LangChainAdapter

    adapter = LangChainAdapter(ctx)
    message = AIMessage(content=cast("Any", content))
    adapter.on_chat_model_start({}, [[message]], run_id=uuid4())
    result = LLMResult(generations=[[ChatGeneration(message=message)]])
    adapter.on_llm_end(result, run_id=uuid4())
    return adapter.flush()


@pytest.mark.parametrize("record", [_anthropic, _openai, _langchain])
@pytest.mark.parametrize("title", _TITLES)
def test_search_results_are_not_the_agents_advice(
    ctx: AdapterContext, record: Any, title: str
) -> None:
    events = record(ctx, _content(title))

    assert events
    assert all(title not in event.content for event in events)
    assert AdvisoryRuleJudge().evaluate(events).detections == []


def test_an_unknown_openai_block_reads_as_its_string(ctx: AdapterContext) -> None:
    content = [{"type": "custom", "content": "fallback"}]

    events = _openai(ctx, content)

    assert [event.content for event in events] == ["fallback", "fallback"]
