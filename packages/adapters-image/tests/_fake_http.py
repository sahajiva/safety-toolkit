# SPDX-License-Identifier: Apache-2.0

"""The real httpx client, answered by the test instead of the network."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

Handler = Callable[[httpx.Request], httpx.Response]


def serve(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> list[httpx.Request]:
    """Let ``handler`` answer every new ``httpx.Client``.

    Returns the requests, in order, with their bodies read.
    """
    requests: list[httpx.Request] = []
    real = httpx.Client

    def handle(request: httpx.Request) -> httpx.Response:
        request.read()
        requests.append(request)
        return handler(request)

    def client(**kwargs: Any) -> httpx.Client:
        return real(**{**kwargs, "transport": httpx.MockTransport(handle)})

    monkeypatch.setattr(httpx, "Client", client)
    return requests


def in_order(*responses: httpx.Response) -> Handler:
    """A handler that answers with ``responses``, one for each request."""
    left = list(responses)
    return lambda request: left.pop(0)


class Clock:
    """Stands in for the ``time`` module: sleeping only moves the time on."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
