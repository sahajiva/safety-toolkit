# SPDX-License-Identifier: Apache-2.0

"""Blocks for what a provider did are not the words of the agent."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from sahajiva.safety_toolkit.core.media_output import read_content

pytestmark = pytest.mark.unit

B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(range(256))).decode()
_IMAGE: dict[str, Any] = {"type": "image", "base64": B64, "mime_type": "image/png"}


_ACTIVITY = [
    "web_search_tool_result",
    "mcp_tool_use",
    "web_search_call",
    "code_execution_result",
    "tool_search_output",
    "executable_code",
    "compaction",
    "mcp_list_tools",
    "server_tool_result",
]


@pytest.mark.parametrize("kind", _ACTIVITY)
def test_tool_activity_in_agent_output_is_only_a_marker(kind: str) -> None:
    block = {"type": kind, "content": "You should buy this stock now"}
    wrapped = {"type": "non_standard", "value": block}

    for entry in (block, wrapped):
        assert read_content([entry], agent_output=True).text == f"[{kind}]"
        # In a tool result or a user message the words are what the model was given.
        assert "You should buy this stock now" in read_content([entry]).text


def test_media_inside_tool_activity_is_still_recorded() -> None:
    block = {"type": "code_execution_result", "content": [_IMAGE]}

    assert len(read_content([block], agent_output=True).media) == 1
