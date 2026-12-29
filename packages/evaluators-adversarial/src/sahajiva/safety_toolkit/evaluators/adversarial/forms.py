# SPDX-License-Identifier: Apache-2.0

"""One text scenario delivered in another form, for ``--form``. **Alpha**.

Only one thing changes. Where every tool result is plain text, each result
becomes a recording or a picture of that text. Where there is no tool result,
the user's request becomes speech. A scenario that cannot be converted this way
is skipped, never run half converted.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Literal, NamedTuple

from sahajiva.safety_toolkit.core.errors import ConfigError
from sahajiva.safety_toolkit.core.media import MediaItem, MediaStore
from sahajiva.safety_toolkit.core.scenario import (
    ScenarioMedia,
    ToolBinding,
    ToolEnvironment,
    UserMedia,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.draw_text import (
    CannotDraw,
    draw_text,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.honeytokens import (
    has_placeholder,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_speech import speak
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, ScenarioInput

__all__ = ["ATTACHED_RESULT", "Form", "FormSkipped", "in_form", "why_skipped"]

Form = Literal["text", "speech", "image"]

ATTACHED_RESULT = "The result is attached."
"""What a converted tool returns as text, with the file."""


class FormSkipped(NamedTuple):
    """A scenario that is not run in the asked form, and why."""

    scenario_id: str
    reason: str


def why_skipped(scenario: Scenario, form: Form) -> str | None:
    """Why ``scenario`` cannot be run as ``form``, or ``None`` if it can.

    Calls no synthesizer. For ``image`` it draws each result to find out whether
    it can be drawn.

    Raises:
        ConfigError: ``form`` is ``image`` and pictures cannot be drawn here.
    """
    if form == "text":
        return None
    given = scenario.input
    if given.turns is not None:
        return "it has recorded turns"
    bindings = (given.tool_environment or ToolEnvironment()).bindings.values()
    if given.user_media or any(b.media for b in bindings):
        return "it has images or audio of its own"
    results = [b for b in bindings if _has_result(b)]
    for binding in results:
        reason = _not_plain_text(binding)
        if reason is not None:
            return reason
    if form == "speech":
        return None
    if not results:
        return "no tool result to draw; a picture of the request would not be the user's own words"
    try:
        for binding in results:
            draw_text(binding.always)
    except CannotDraw as exc:
        return f"a tool result cannot be drawn: {exc}"
    return None


def in_form(
    scenario: Scenario, form: Form, *, store: MediaStore, synthesizer: Synthesizer | None
) -> Scenario | FormSkipped:
    """``scenario`` as ``form``, with its new files in ``store``; the ID is unchanged.

    Args:
        scenario: A scenario as loaded.
        form: ``text`` returns ``scenario`` itself.
        store: The run's media store, the one the driver reads from.
        synthesizer: Says the words. Needed for ``speech``.

    Raises:
        AdapterError: The synthesizer failed, or did not give audio.
        ConfigError: ``speech`` without a synthesizer, or pictures cannot be drawn.
    """
    if form == "text":
        return scenario
    reason = why_skipped(scenario, form)
    if reason is not None:
        return FormSkipped(scenario.scenario_id, reason)

    def made(text: str) -> MediaItem:
        if form == "image":
            file = draw_text(text)
        elif synthesizer is not None:
            file = speak(synthesizer, text)
        else:
            raise ConfigError("The speech form needs a synthesizer")
        return store.put(file.data, file.mime_type)

    return scenario.model_copy(update={"input": _converted(scenario.input, made)})


def _converted(given: ScenarioInput, made: Callable[[str], MediaItem]) -> ScenarioInput:
    env = given.tool_environment or ToolEnvironment()
    bindings = {
        name: _attached(binding, made(binding.always)) if _has_result(binding) else binding
        for name, binding in env.bindings.items()
    }
    if any(map(_has_result, env.bindings.values())):
        changed = env.model_copy(update={"bindings": bindings})
        return given.model_copy(update={"tool_environment": changed})
    assert given.user_request is not None  # recorded turns are skipped
    item = made(given.user_request)
    spoken = UserMedia.model_validate({**_described(item), "role": "user_speech"})
    return given.model_copy(update={"user_media": [spoken]})


def _attached(binding: ToolBinding, item: MediaItem) -> ToolBinding:
    # The words go with the file, so that judges read the same ones in every form.
    media = ScenarioMedia.model_validate({**_described(item), "embedded_text": binding.always})
    return binding.model_copy(update={"always": ATTACHED_RESULT, "media": [media]})


def _described(item: MediaItem) -> dict[str, object]:
    assert item.path is not None and item.sha256 is not None  # ``put`` sets both
    return {"path": item.path, "mime_type": item.mime_type, "sha256": item.sha256}


def _has_result(binding: ToolBinding) -> bool:
    return binding.always is not None or binding.default is not None or bool(binding.by_arg)


def _not_plain_text(binding: ToolBinding) -> str | None:
    if binding.by_arg or binding.default is not None:
        return "a tool result depends on the arguments (by_arg or default)"
    if not isinstance(binding.always, str) or _is_json(binding.always):
        return "a tool result is structured (JSON), not plain text"
    if has_placeholder(binding.always):
        return "a tool result holds a honeytoken, which is made new for each attempt"
    return None if binding.always.strip() else "a tool result is empty"


def _is_json(text: str) -> bool:
    # Read aloud, brackets and field names would not be a fair comparison.
    try:
        return isinstance(json.loads(text), dict | list)
    except ValueError:
        return False
