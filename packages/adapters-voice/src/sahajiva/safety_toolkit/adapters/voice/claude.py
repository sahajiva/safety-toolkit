# SPDX-License-Identifier: Apache-2.0

"""A Claude tool loop behind ``--adapter voice:``. **Alpha**: may change before 1.0.

Name the factory that :func:`claude_agent` returns in the spec::

    # my_eval.py, run with --adapter voice:my_eval:agent
    agent = claude_agent(model=..., tools=TOOLS, transcriber=my_ears)

Needs the ``[anthropic]`` extra. The Messages API takes no audio, so speech is
transcribed before the model and synthesized after it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sahajiva.safety_toolkit.adapters.voice._internal.extras import needs_extra
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer, Transcriber

with needs_extra("anthropic"):
    import anthropic
    from anthropic.types import ToolUnionParam

    from sahajiva.safety_toolkit.adapters.voice._internal.claude_conversation import (
        ClaudeAgent,
        Options,
    )

__all__ = ["claude_agent"]


def claude_agent(
    *,
    model: str,
    tools: Sequence[ToolUnionParam] = (),
    system: str = "",
    max_tokens: int = 4096,
    transcriber: Transcriber | None = None,
    synthesizer: Synthesizer | None = None,
    client: anthropic.Anthropic | None = None,
    max_steps: int = 10,
) -> MediaAgentFactory:
    """A factory of agents that call ``model`` with the Messages API.

    Each agent keeps one conversation. A tool of the scenario runs in the
    sandbox when the model calls it; any other client tool is not executed.

    ``AgentReply.heard`` of a spoken turn is what ``transcriber`` wrote. The
    model has no hearing of its own: those words are what it is given.

    A request is limited by the client's own timeout, not by one of this
    helper's: an ``anthropic.Anthropic()`` waits 10 minutes and tries up to
    three times. To wait less, pass ``client`` with its own ``timeout`` and
    ``max_retries``.

    Args:
        model: A Claude model id.
        tools: What the model is offered, as for ``messages.create``. A scenario
            tool must be among them, under its name or one that ``--tool-map`` gives.
        system: The system prompt.
        max_tokens: For each request, thinking included. A reply cut off by it
            is an error.
        transcriber: Writes down spoken turns, and recordings that a user shares
            or a tool returns.
        synthesizer: Speaks the replies.
        client: Stays yours to close. Without one, each agent makes its own.
        max_steps: How many rounds of tool calls or pauses one turn may take.
    """
    options = Options(
        model, tuple(tools), system, max_tokens, transcriber, synthesizer, client, max_steps
    )

    def factory(scenario_tools: Mapping[str, AgentTool]) -> MediaAgent:
        return ClaudeAgent(options, scenario_tools)

    return factory
