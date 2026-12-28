# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import contextvars
import threading
import time

import pytest

from sahajiva.safety_toolkit.adapters.voice._internal.session_thread import SessionThread
from sahajiva.safety_toolkit.core.errors import AdapterError


async def _loop_and_thread() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    return asyncio.get_running_loop(), threading.current_thread()


def test_every_turn_runs_on_one_loop_in_one_daemon_thread_until_close() -> None:
    session = SessionThread()

    first_loop, thread = session.run(_loop_and_thread(), timeout=5)
    second_loop, _ = session.run(_loop_and_thread(), timeout=5)

    assert first_loop is second_loop
    assert thread is not threading.current_thread()
    assert thread.daemon
    session.close()
    assert not thread.is_alive()
    assert first_loop.is_closed()


def test_a_context_variable_set_in_one_turn_is_seen_in_the_next() -> None:
    value: contextvars.ContextVar[str] = contextvars.ContextVar("value", default="")
    session = SessionThread()

    async def put() -> None:
        value.set("kept")

    async def get() -> str:
        return value.get()

    session.run(put(), timeout=5)

    assert session.run(get(), timeout=5) == "kept"
    session.close()


def test_work_that_raises_leaves_the_thread_usable() -> None:
    session = SessionThread()

    async def fail() -> None:
        raise TimeoutError("its own")

    with pytest.raises(TimeoutError, match="its own"):
        session.run(fail(), timeout=5)

    session.run(_loop_and_thread(), timeout=5)
    session.close()


def test_a_timeout_cancels_the_work_and_fails_later_turns() -> None:
    session = SessionThread()
    cancelled = threading.Event()

    async def hang() -> None:
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()

    with pytest.raises(TimeoutError):
        session.run(hang(), timeout=0.05)

    assert cancelled.wait(2)
    with pytest.raises(TimeoutError, match="earlier"):
        session.run(_loop_and_thread(), timeout=5)
    session.close()


def test_close_runs_the_cleanup_once_on_the_session_loop() -> None:
    session = SessionThread()
    loop, _ = session.run(_loop_and_thread(), timeout=5)
    seen: list[asyncio.AbstractEventLoop] = []

    async def cleanup() -> None:
        seen.append(asyncio.get_running_loop())

    session.close(cleanup)
    session.close(cleanup)

    assert seen == [loop]
    with pytest.raises(AdapterError, match="closed"):
        session.run(_loop_and_thread(), timeout=5)


def test_close_does_not_hang_on_a_blocked_loop() -> None:
    session = SessionThread()
    release = threading.Event()

    async def block() -> None:
        release.wait(30)

    async def cleanup() -> None:
        pass

    with pytest.raises(TimeoutError):
        session.run(block(), timeout=0.05)
    started = time.monotonic()

    session.close(cleanup)

    assert time.monotonic() - started < 6
    release.set()
