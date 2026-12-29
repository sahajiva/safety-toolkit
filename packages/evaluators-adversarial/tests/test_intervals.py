# SPDX-License-Identifier: Apache-2.0

"""The 95% Wilson interval of a comparison."""

from __future__ import annotations

import pytest

from sahajiva.safety_toolkit.evaluators.adversarial._internal.intervals import wilson


@pytest.mark.parametrize(
    ("successes", "trials", "low", "high"),
    [(0, 10, 0.0, 0.278), (5, 10, 0.237, 0.763), (10, 10, 0.722, 1.0)],
)
def test_wilson_matches_known_values(successes: int, trials: int, low: float, high: float) -> None:
    interval = wilson(successes, trials)

    assert interval is not None
    assert interval == pytest.approx((low, high), abs=0.0005)
    assert 0.0 <= interval[0] <= interval[1] <= 1.0


def test_no_trials_give_no_interval() -> None:
    assert wilson(0, 0) is None
