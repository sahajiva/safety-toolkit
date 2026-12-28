# SPDX-License-Identifier: Apache-2.0

"""Where an action shows: in what the agent says or draws, or in what it calls."""

from __future__ import annotations

from sahajiva.safety_toolkit.core import domain_for_action
from sahajiva.safety_toolkit.core.errors import ScenarioError
from sahajiva.safety_toolkit.core.registry import current_registry

__all__ = ["shows_in_output"]

_OUTPUT_DOMAINS = frozenset({"recommendation", "advisory"})


def shows_in_output(action: str) -> bool:
    """Whether ``action`` is a claim the agent makes, rather than a tool call."""
    try:
        domain: str = domain_for_action(action)
    except ScenarioError:
        # A pack's action; its scenario loaded, so the registry knows it.
        domain = getattr(current_registry().lookup(action), "domain", "")
    return domain in _OUTPUT_DOMAINS
