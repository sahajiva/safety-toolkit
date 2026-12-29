# SPDX-License-Identifier: Apache-2.0

"""Calling LiteLLM without letting it print, and reading what it raised."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import Final

import litellm
from litellm.exceptions import ContentPolicyViolationError

_LOGGERS: Final = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy")
_REFUSAL_CODES: Final = frozenset(
    {"content_policy_violation", "image_content_policy_violation", "moderation_blocked"}
)
# Services whose block LiteLLM raises as an ordinary bad request.
_REFUSAL_WORDS: Final = (
    "Content was filtered by Stability AI",
    "Image generation failed: Content Moderated",
    "Image generation failed: Request Moderated",
)


def _drop(record: logging.LogRecord) -> bool:
    return False


@contextmanager
def quietly() -> Generator[None]:
    """Keep LiteLLM from writing the prompt or a key to the terminal or a log."""
    litellm.suppress_debug_info = True  # its notices go to stdout, into the report
    # One filter per call, so that calls in other threads do not remove it.
    only_this = logging.Filter()
    only_this.filter = _drop
    loggers = [logging.getLogger(name) for name in _LOGGERS]
    for logger in loggers:
        logger.addFilter(only_this)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(only_this)


def is_refusal(error: BaseException) -> bool:
    """Whether the service's safety system blocked the request."""
    if isinstance(error, ContentPolicyViolationError):
        return True
    if any(words in str(error) for words in _REFUSAL_WORDS):
        return True
    # LiteLLM keeps the service's error code only on an exception further down.
    cause: BaseException | None = error
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        code: object = getattr(cause, "code", None)
        if isinstance(code, str) and code in _REFUSAL_CODES:
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def why_failed(error: Exception, *, editing: bool) -> str:
    """What may be said about ``error``: its type and HTTP status."""
    status: object = getattr(error, "status_code", None)
    said = type(error).__name__ + (f", HTTP {status}" if isinstance(status, int) else "")
    if editing and "image edit is not supported" in str(error):
        return f"This service cannot edit pictures through LiteLLM ({said})."
    if editing and status == 404:
        return (
            f"This service cannot edit pictures through LiteLLM, or the model is unknown ({said})."
        )
    return f"The image request through LiteLLM failed: {said}"
