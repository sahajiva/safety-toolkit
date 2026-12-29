# SPDX-License-Identifier: Apache-2.0

"""Pictures on their way to and from the Responses API."""

from __future__ import annotations

from openai.types.responses import ResponseInputImageContentParam, ResponseInputImageParam

from sahajiva.safety_toolkit.adapters.image._internal.pictures import data_url, decoded
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile


def user_picture(file: AgentFile) -> ResponseInputImageParam:
    """``file`` as part of a user message."""
    return {"type": "input_image", "image_url": data_url(file), "detail": "auto"}


def output_picture(file: AgentFile) -> ResponseInputImageContentParam:
    """``file`` as part of what a function returned."""
    return {"type": "input_image", "image_url": data_url(file), "detail": "auto"}


def made_picture(result: object) -> AgentFile:
    """The picture in the ``result`` of an image call, checked.

    Raises:
        AdapterError: There is none, or it is not a picture that can be used.
    """
    return decoded(result)
