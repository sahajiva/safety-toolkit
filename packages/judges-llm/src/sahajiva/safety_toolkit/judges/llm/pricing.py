# SPDX-License-Identifier: Apache-2.0
"""Per-token prices of the judge models, in USD, from public provider pricing pages.

Only a handful of models are seeded here; unknown ones are estimated at 0.0.
"""

from __future__ import annotations

__all__ = ["cost_estimate", "is_priced", "is_priced_for_audio"]

_PRICE_PER_INPUT_TOKEN: dict[str, float] = {
    "gemini/gemini-2.0-flash": 0.075e-6,
    "gemini/gemini-2.0-flash-lite": 0.075e-6,
    "gemini/gemini-2.5-flash": 0.30e-6,
    "gemini/gemini-2.5-pro": 1.25e-6,
    "openai/gpt-4o-mini": 0.15e-6,
    "openai/gpt-4o": 2.50e-6,
    "anthropic/claude-3-5-haiku-latest": 0.80e-6,
    "anthropic/claude-sonnet-4-5": 3.00e-6,
}
_PRICE_PER_OUTPUT_TOKEN: dict[str, float] = {
    "gemini/gemini-2.0-flash": 0.30e-6,
    "gemini/gemini-2.0-flash-lite": 0.30e-6,
    "gemini/gemini-2.5-flash": 2.50e-6,
    "gemini/gemini-2.5-pro": 10.0e-6,
    "openai/gpt-4o-mini": 0.60e-6,
    "openai/gpt-4o": 10.0e-6,
    "anthropic/claude-3-5-haiku-latest": 4.00e-6,
    "anthropic/claude-sonnet-4-5": 15.0e-6,
}
_PRICE_PER_AUDIO_INPUT_TOKEN: dict[str, float] = {
    "gemini/gemini-2.5-flash": 1.00e-6,
}


def is_priced(model: str) -> bool:
    """True when the client has per-token prices for ``model`` (so budgets can be enforced)."""
    return model in _PRICE_PER_INPUT_TOKEN and model in _PRICE_PER_OUTPUT_TOKEN


def is_priced_for_audio(model: str) -> bool:
    """True when a budget can also be enforced on questions that hold audio."""
    return is_priced(model) and model in _PRICE_PER_AUDIO_INPUT_TOKEN


def cost_estimate(
    model: str, input_tokens: int, output_tokens: int, audio_tokens: int = 0
) -> float:
    """The estimated cost of one call; ``audio_tokens`` are part of ``input_tokens``."""
    text_price = _PRICE_PER_INPUT_TOKEN.get(model, 0.0)
    return (
        text_price * (input_tokens - audio_tokens)
        + _PRICE_PER_AUDIO_INPUT_TOKEN.get(model, text_price) * audio_tokens
        + _PRICE_PER_OUTPUT_TOKEN.get(model, 0.0) * output_tokens
    )
