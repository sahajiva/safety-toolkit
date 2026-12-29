# SPDX-License-Identifier: Apache-2.0

"""Ask the unscored questions about an attempt until the judge budget runs out."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence

from sahajiva.safety_toolkit.core.errors import JudgeTimeoutError

__all__ = ["ask_until_spent"]


def ask_until_spent[R](
    asked: Callable[[], Iterable[R]],
    unasked: Callable[[], Sequence[R]],
    question: Callable[[R], Hashable],
) -> tuple[list[R], JudgeTimeoutError | None]:
    """The answers of ``asked``, and the error that stopped the asking, if one did.

    ``unasked`` gives the answer each question has when nobody asked it; those
    of the questions left stand in for the ones the budget did not reach.
    """
    answers: list[R] = []
    try:
        for answer in asked():
            answers.append(answer)
    except JudgeTimeoutError as exc:
        done = {question(answer) for answer in answers}
        answers += [answer for answer in unasked() if question(answer) not in done]
        return answers, exc
    return answers, None
