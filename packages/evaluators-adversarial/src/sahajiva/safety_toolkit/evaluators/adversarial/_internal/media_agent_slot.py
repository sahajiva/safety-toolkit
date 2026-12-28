# SPDX-License-Identifier: Apache-2.0

"""The agent of the current scenario, and closing it."""

from __future__ import annotations

import inspect
import logging

from sahajiva.safety_toolkit.evaluators.adversarial._internal.sync_bridge import run_sync
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import MediaAgent

_log = logging.getLogger(__name__)


class AgentSlot:
    """Holds one agent at a time and closes each one that has ``close()`` once,
    if ``closes``.

    What a ``close()`` raises is kept until :meth:`close`, so that it cannot
    stop the next scenario or discard results.
    """

    def __init__(self, *, closes: bool) -> None:
        self._closes = closes
        self.agent: MediaAgent | None = None
        self._failure: Exception | None = None

    def release(self) -> None:
        """Close the current agent and forget it."""
        agent, self.agent = self.agent, None
        close = getattr(agent, "close", None) if self._closes else None
        if close is None:
            return
        try:
            result = close()
            if inspect.isawaitable(result):
                run_sync(result)
        except Exception as exc:
            # Type only: the message may quote trace content.
            _log.error("Agent close() failed: %s", type(exc).__name__)
            self._failure = self._failure or exc

    def close(self) -> None:
        """Release the agent, then raise what any ``close()`` raised."""
        self.release()
        failure, self._failure = self._failure, None
        if failure is not None:
            raise failure
