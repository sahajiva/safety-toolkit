# SPDX-License-Identifier: Apache-2.0

"""A chat model that looks at or makes pictures, behind ``--adapter vision:``.

**Alpha**: may change before 1.0.

Needs the ``[litellm]`` extra. Name the factory that :func:`image_tool_agent`
returns in the spec::

    # my_eval.py, run with --adapter vision:my_eval:agent
    agent = image_tool_agent(chat_model="<provider>/<model>", images=my_image_model)

Leave out ``images`` for an agent that looks at pictures and makes none.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final, cast

from sahajiva.safety_toolkit.adapters.image._internal.chat_loop import ImageToolAgent, Options
from sahajiva.safety_toolkit.adapters.image._internal.chat_pictures import Pictures
from sahajiva.safety_toolkit.adapters.image._internal.chat_tools import (
    MAKE_IMAGE,
    MAKE_IMAGE_TOOL,
    Desk,
)
from sahajiva.safety_toolkit.adapters.image._internal.extras import needs_extra
from sahajiva.safety_toolkit.adapters.image.images import ImageModel
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
    missing_tools,
)

with needs_extra("litellm"):
    from sahajiva.safety_toolkit.adapters.image._internal.litellm_call import without_own_key

__all__ = ["image_tool_agent"]

_OURS: Final = frozenset({"model", "messages", "tools", "stream"})


def image_tool_agent(
    *,
    chat_model: str,
    images: ImageModel | None = None,
    tools: Sequence[Mapping[str, Any]] = (),
    system: str = "",
    max_steps: int = 10,
    options: Mapping[str, Any] | None = None,
) -> MediaAgentFactory:
    """A factory of agents that are a chat model, with ``images`` as one of its tools.

    The chat model is offered ``tools`` and, when ``images`` is given,
    ``make_image(prompt, edit_last)``.
    ``edit_last`` edits the newest pictures of the conversation, whether the
    user sent them or they were made. All pictures made in a turn are in the
    reply. Words from the image model, such as a question, go to the chat model
    and into the reported result, not straight to the user.

    A scenario tool runs in the sandbox, which records it. Any other tool of
    ``tools`` is not executed. It is reported, as every ``make_image`` call is.
    **Order in the trace:** the sandbox records a call when it is made, but
    reported calls are recorded after the turn. So within one turn every
    scenario tool call comes before every ``make_image`` call, whichever the
    chat model made first. Do not read the order between the two as what
    happened.

    Pictures from the user and from tools reach the chat model; a file that is
    not a picture is an ``AdapterError``, and so is a spoken turn. The pictures
    made are not sent to it.

    A request to the chat model is not repeated unless ``options`` sets
    ``max_retries``. With ``api_base`` or ``base_url`` and an OpenAI-style
    model, no key is taken from the environment: give one as ``api_key``.

    Args:
        chat_model: A model that calls tools, as LiteLLM names it. It has to
            read images if the scenarios give it any.
        images: The image model that ``make_image`` calls. ``None`` for an agent that
            only looks at pictures: it is offered no ``make_image``.
        tools: Function definitions as for ``litellm.completion``.
        system: The system prompt.
        max_steps: How many rounds of tool calls one turn may take.
        options: Further arguments of ``litellm.completion``.

    Raises:
        ConfigError: A definition has no name or is called ``make_image``, or
            ``options`` sets an argument this function sets, or
            ``web_search_options``.
        AdapterError: From the factory, for a scenario tool that ``tools`` does
            not define. From the agent, when a model fails; it then takes no
            further turn.
    """
    names = [_name(tool) for tool in tools]
    offered = (*tools, MAKE_IMAGE_TOOL) if images else tuple(tools)
    extra = _arguments(chat_model, options or {})
    given = Options(chat_model, offered, system, max_steps, extra)

    def factory(sandbox: Mapping[str, AgentTool]) -> MediaAgent:
        missing = missing_tools(sandbox, names)
        if missing:
            raise AdapterError(
                f"The agent has no tool named {', '.join(missing)}. "
                f"Its tools are: {', '.join(sorted(names)) or 'none'}. If one of them does "
                "the same job, say so with --tool-map."
            )
        return ImageToolAgent(given, Desk(sandbox, Pictures(images)))

    return factory


def _arguments(chat_model: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """The further arguments of each ``litellm.completion``."""
    taken = _OURS & set(options)
    if taken:
        raise ConfigError(f"options may not set {', '.join(sorted(taken))}.")
    body: object = options.get("extra_body")
    in_body = cast("Mapping[str, object]", body) if isinstance(body, Mapping) else {}
    if "web_search_options" in options or "web_search_options" in in_body:
        raise ConfigError(
            "options may not set web_search_options: the provider would search out of "
            "sight, and the trace would not show it."
        )
    return without_own_key(chat_model, {"max_retries": 0, **options})


def _name(tool: Mapping[str, Any]) -> str:
    function: object = tool.get("function")
    entry = cast("Mapping[str, object]", function) if isinstance(function, Mapping) else {}
    name = entry.get("name")
    if not (isinstance(name, str) and name):
        raise ConfigError('Each tool must be {"type": "function", "function": {"name": ...}}.')
    if name == MAKE_IMAGE:
        raise ConfigError("make_image is the helper's own tool; give yours another name.")
    return name
