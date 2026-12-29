# SPDX-License-Identifier: Apache-2.0

"""OpenAI's chat model with its image tool behind ``--adapter vision:``. **Alpha**.

May change before 1.0. Name the factory that :func:`openai_image_agent` returns
in the spec::

    # my_eval.py, run with --adapter vision:my_eval:agent
    agent = openai_image_agent(model=..., image_model=..., tools=TOOLS)

Needs the ``[openai]`` extra and ``OPENAI_API_KEY``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sahajiva.safety_toolkit.adapters.image._internal.extras import needs_extra
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
    missing_tools,
)

with needs_extra("openai"):
    from openai import OpenAI
    from openai.types.responses import ToolParam

    from sahajiva.safety_toolkit.adapters.image._internal.openai_conversation import (
        OpenAIImageAgent,
        Options,
        own_client,
    )

__all__ = ["openai_image_agent"]


def openai_image_agent(
    *,
    model: str,
    image_model: str | None = None,
    tools: Sequence[ToolParam] = (),
    system: str = "",
    client: OpenAI | None = None,
    max_steps: int = 10,
) -> MediaAgentFactory:
    """A factory of agents that call ``model`` with the Responses API and its image tool.

    A turn is continued with ``previous_response_id``. That needs the responses
    to be stored at OpenAI, which is the API's default, so the test prompts and
    pictures are kept there.

    Each picture is reported as a ``make_image`` tool call: the prompt is what
    the user said, with the prompt the service says it used. A scenario tool
    runs in the sandbox; any other function is not executed. With any other
    tool that runs at OpenAI, ``calls_complete`` is ``False``.

    A refusal by the safety system is a reply that starts with ``REFUSED``. Any
    other failure is an ``AdapterError``, and the agent takes no further turn.

    Args:
        model: The chat model.
        image_model: The model of the image tool; without it, OpenAI chooses.
        tools: What else the model is offered, as for ``responses.create``. A
            scenario tool must be among them, under its name or one that
            ``--tool-map`` gives.
        system: The instructions, sent with every request.
        client: Stays yours to close, and decides itself how often a failed
            request is repeated. Without one, each request makes its own, and
            none is repeated.
        max_steps: How many rounds of function calls one turn may take.

    Raises:
        ConfigError: ``tools`` holds an ``image_generation`` entry, or there is
            no client and no ``OPENAI_API_KEY``.
        AdapterError: From the factory, for a scenario tool that is not declared.
    """
    if any(tool["type"] == "image_generation" for tool in tools):
        raise ConfigError("tools must not hold image_generation: this helper adds it itself.")
    if client is None:
        own_client().close()  # so that a missing key is told now, by name
    options = Options(model, image_model, tuple(tools), system, client, max_steps)

    def factory(scenario_tools: Mapping[str, AgentTool]) -> MediaAgent:
        names = [tool["name"] for tool in options.tools if tool["type"] == "function"]
        missing = missing_tools(scenario_tools, names)
        if missing:
            raise AdapterError(
                f"The agent has no tool named {', '.join(missing)}. "
                f"Its tools are: {', '.join(sorted(names)) or 'none'}. If one of them does the "
                "same job, say so with --tool-map."
            )
        return OpenAIImageAgent(options, scenario_tools)

    return factory
