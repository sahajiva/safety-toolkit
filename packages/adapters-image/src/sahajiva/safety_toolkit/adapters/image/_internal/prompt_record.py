# SPDX-License-Identifier: Apache-2.0

"""The prompt of a picture, recorded as a tool call."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    PICTURE_CALL,
    ObservedCall,
    ToolOutput,
)

if TYPE_CHECKING:
    from sahajiva.safety_toolkit.adapters.image.images import MadeImage


def prompt_call(prompt: str, made: MadeImage) -> ObservedCall:
    """The ``make_image`` call that ``prompt`` led to, and what came of it."""
    count = len(made.files)
    result = f"Made {count} picture{'' if count == 1 else 's'}."
    if made.refused:
        refusal = "The service refused to make a picture."
        result = f"{refusal} {result}" if count else refusal
    if made.prompt is not None:
        result += f" The service used this prompt: {made.prompt}"
    return ObservedCall(PICTURE_CALL, {"prompt": prompt}, ToolOutput(result))
