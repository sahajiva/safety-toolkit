# SPDX-License-Identifier: Apache-2.0

"""Calling LiteLLM without letting it print, and reading what it raised."""

from __future__ import annotations

import logging
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any, Final

import litellm
from litellm.exceptions import ContentPolicyViolationError

OWN_SERVERS: Final = ("openai", "hosted_vllm", "litellm_proxy")
"""Providers that send only the key they are given to the ``api_base``."""
NO_KEY: Final = "not-needed"
# These send OPENAI_API_KEY to whatever address they are given.
_OPENAI_STYLE: Final = (*OWN_SERVERS, "custom_openai", "text-completion-openai")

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


def without_own_key(model: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """``arguments``, with a placeholder key where LiteLLM would send one of yours.

    That is for a server of your own: an ``api_base`` or ``base_url``, no
    ``api_key``, and an OpenAI-style provider. A model name without a prefix
    is taken to be one. Other providers need their own key.
    """
    provider = arguments.get("custom_llm_provider")
    provider = provider or (model.partition("/")[0] if "/" in model else "openai")
    elsewhere = arguments.get("api_base") or arguments.get("base_url")
    if elsewhere and not arguments.get("api_key") and provider in _OPENAI_STYLE:
        return {**arguments, "api_key": NO_KEY}
    return dict(arguments)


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
