# SPDX-License-Identifier: Apache-2.0

"""One event loop that lasts as long as a conversation.

A framework session is bound to the loop it was made on, and the evaluator
calls a synchronous agent turn by turn.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Future

from sahajiva.safety_toolkit.core.errors import AdapterError

_log = logging.getLogger(__name__)

_CLOSE_SECONDS = 3.0
_STOP_SECONDS = 1.0


class SessionTimeoutError(TimeoutError):
    """The session's own time limit; unlike other timeouts, its message can be shown."""


class SessionThread:
    """An event loop in a daemon thread of its own.

    All work runs in one context, a copy of the creator's, so a context
    variable set in one turn is still set in the next.
    """

    def __init__(self, name: str = "safety-toolkit-voice-session") -> None:
        self._loop = asyncio.new_event_loop()
        self._context = contextvars.copy_context()
        self._timed_out = False
        self._closed = False
        self._thread = threading.Thread(target=self._serve, name=name, daemon=True)
        self._thread.start()

    def run[T](self, work: Awaitable[T], *, timeout: float) -> T:
        """Run ``work`` on the session's loop and wait for it.

        Raises:
            SessionTimeoutError: It took longer than ``timeout`` seconds, now or in an
                earlier call. The work is cancelled.
            AdapterError: The session is closed.
        """
        if self._closed or self._timed_out:
            if asyncio.iscoroutine(work):
                work.close()
            if self._closed:
                raise AdapterError("The voice session is closed.")
            raise SessionTimeoutError("an earlier turn of this session timed out")
        future = self._submit(lambda: work)
        try:
            return future.result(timeout)
        except TimeoutError:
            if future.done():  # the work's own TimeoutError
                raise
            future.cancel()
            self._timed_out = True
            raise SessionTimeoutError(f"no answer within {timeout:g} s") from None
        except BaseException:
            future.cancel()
            raise

    def close(self, cleanup: Callable[[], Awaitable[object]] | None = None) -> None:
        """Run ``cleanup`` on the loop, then stop it. Only the first call does anything.

        It gives up on a cleanup or a blocked loop after a few seconds.
        """
        if self._closed:
            return
        self._closed = True
        try:
            if cleanup is not None:
                future = self._submit(cleanup)
                try:
                    future.result(_CLOSE_SECONDS)
                except TimeoutError:
                    future.cancel()
                    _log.warning("A voice session did not close in %g s", _CLOSE_SECONDS)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(_STOP_SECONDS)

    def _submit[T](self, start: Callable[[], Awaitable[T]]) -> Future[T]:
        # Called on the loop, so a blocked one leaves no coroutine never awaited.
        async def awaited() -> T:
            return await start()

        async def in_context() -> T:
            return await self._loop.create_task(awaited(), context=self._context)

        return asyncio.run_coroutine_threadsafe(in_context(), self._loop)

    def _serve(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            left = asyncio.all_tasks(self._loop)
            for task in left:
                task.cancel()
            if left:
                self._loop.run_until_complete(asyncio.wait(left, timeout=_STOP_SECONDS))
            self._loop.close()
