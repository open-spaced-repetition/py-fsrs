"""
fsrs.memory_model
---------

This module defines the FSRS-7 memory model.

It is a port of model_v7.rs in https://github.com/open-spaced-repetition/fsrs-rs.
Cards have a slow and a fast stability, and time is measured in fractional days.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

from fsrs.rating import Rating

DEFAULT_PARAMETERS = (
    0.1104,
    2.2395,
    3.9221,
    11.7841,
    6.1686,
    0.6457,
    3.6807,
    1.9795,
    0.0,
    1.3826,
    0.7024,
    0.5999,
    0.8146,
    0.6398,
    1.0,
    1.3207,
    0.6707,
    3.8668,
    0.4416,
    0.0934,
    1.8631,
    0.6162,
    1.0869,
    0.1567,
    0.0801,
    0.2421,
    0.9464,
    0.1433,
    0.7145,
    0.0,
    0.5667,
    0.3734,
    0.5333,
    0.3048,
)

STABILITY_MIN = 0.0001
STABILITY_MAX = 36500.0
DIFFICULTY_MIN = 1.0
DIFFICULTY_MAX = 10.0

# fast stability of a new card and its maximum after a lapse, relative to the slow one
FAST_STABILITY_RATIO = 0.8

# fmt: off
LOWER_BOUNDS_PARAMETERS = (
    STABILITY_MIN, STABILITY_MIN, STABILITY_MIN, STABILITY_MIN,  # initial stability
    1.0, 0.001, 0.1,  # difficulty
    0.0, 0.0, 0.3, 0.01, 0.1, 0.0, 0.0, 1.0,  # slow stability
    0.0, 0.0, 0.5, 0.001, 0.001, 0.0, 0.0, 1.0,  # fast stability
    0.01, 0.01, 0.2, 0.5, 0.01, 0.1, 0.0, 0.1, 0.0, 0.0, 0.0,  # forgetting curve
)
UPPER_BOUNDS_PARAMETERS = (
    50.0, 100.0, 100.0, 100.0,
    10.0, 4.0, 4.0,
    4.0, 1.2, 3.0, 1.5, 1.0, 3.5, 1.0, 7.0,
    4.0, 2.0, 6.0, 1.5, 1.0, 5.0, 1.0, 7.0,
    0.25, 0.95, 0.85, 0.99, 1.0, 1.0, 0.9, 1.1, 1.0, 0.6, 0.6,
)
# fmt: on

# where the parameters of the two stability updates start
_SLOW = 7
_FAST = 15

_SECOND = 1 / 86400  # in days
_BISECTION_STEPS = 50


class MemoryState(NamedTuple):
    stability: float
    stability_fast: float
    difficulty: float


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _clamp_state(state: MemoryState) -> MemoryState:
    return MemoryState(
        stability=_clamp(state.stability, STABILITY_MIN, STABILITY_MAX),
        stability_fast=_clamp(state.stability_fast, STABILITY_MIN, STABILITY_MAX),
        difficulty=_clamp(state.difficulty, DIFFICULTY_MIN, DIFFICULTY_MAX),
    )


def _fast_curve(w: Sequence[float], stability_fast: float) -> Callable[[float], float]:
    decay = -_clamp(w[23] * stability_fast ** (w[33] - 0.3), 0.01, 0.95)
    factor = math.exp(min(math.log(w[25]) / decay, 60.0)) - 1

    return lambda elapsed_days: (1 + factor * elapsed_days / stability_fast) ** decay


def _forgetting_curve(
    w: Sequence[float], state: MemoryState
) -> Callable[[float], float]:
    """
    Returns the card's retrievability as a function of the days since its last review.

    It is a weighted average of two power curves and strictly decreases over time.
    """

    stability, stability_fast, difficulty = state
    fast_curve = _fast_curve(w, stability_fast)

    decay = -_clamp(w[24], 0.01, 0.95)
    factor = (w[26] ** (1 / decay) - 1) * math.exp((difficulty - 5) * (w[32] - 0.3))

    fast_weight = w[27] * stability_fast ** -w[29]
    slow_weight = (
        w[28] * stability ** w[30] * math.exp((difficulty - 5) * (w[31] - 0.5))
    )

    def curve(elapsed_days: float) -> float:
        fast = fast_curve(elapsed_days)
        slow = (1 + factor * elapsed_days / stability) ** decay
        average = (fast_weight * fast + slow_weight * slow) / (
            fast_weight + slow_weight
        )
        return average * (1 - 2e-5) + 1e-5  # keeps it away from 0 and 1

    return curve


def retrievability(
    w: Sequence[float], state: MemoryState, elapsed_days: float
) -> float:
    return _forgetting_curve(w, _clamp_state(state))(max(elapsed_days, 0.0))


def interval(w: Sequence[float], state: MemoryState, desired_retention: float) -> float:
    """
    Returns the days until the retrievability falls to the desired retention.

    The curve can't be inverted, so this bisects on the logarithm of time.
    """

    curve = _forgetting_curve(w, _clamp_state(state))
    low, high = math.log(_SECOND), math.log(STABILITY_MAX)

    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2
        if curve(math.exp(middle)) > desired_retention:
            low = middle
        else:
            high = middle

    return math.exp((low + high) / 2)


def from_fsrs6(w: Sequence[float], stability: float, difficulty: float) -> MemoryState:
    """
    Estimates the memory state of a card that was last reviewed with FSRS-6.

    FSRS-6's stability is the number of days until the retrievability falls to 90%.
    This finds the state for which FSRS-7 predicts the same.
    """

    def state_at(log_stability: float) -> MemoryState:
        slow = math.exp(log_stability)
        return _clamp_state(MemoryState(slow, FAST_STABILITY_RATIO * slow, difficulty))

    low, high = math.log(STABILITY_MIN), math.log(STABILITY_MAX)

    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2
        if retrievability(w, state_at(middle), stability) < 0.9:
            low = middle
        else:
            high = middle

    return state_at((low + high) / 2)


def _initial_difficulty(w: Sequence[float], rating: Rating) -> float:
    return w[4] - math.exp(w[5] * (rating - 1)) + 1


def initial_state(w: Sequence[float], rating: Rating) -> MemoryState:
    stability = w[rating - 1]

    return _clamp_state(
        MemoryState(
            stability=stability,
            stability_fast=FAST_STABILITY_RATIO * stability,
            difficulty=_initial_difficulty(w, rating),
        )
    )


def _next_stability(
    w: Sequence[float],
    *,
    start: int,
    stability: float,
    difficulty: float,
    retrievability: float,
    rating: Rating,
) -> float:
    forget_stability = min(
        stability,
        w[start + 3]
        * ((stability + 1) ** w[start + 4] - 1)
        * math.exp((1 - retrievability) * w[start + 5]),
    )

    if rating == Rating.Again:
        return forget_stability

    hard_penalty = w[start + 6] if rating == Rating.Hard else 1
    easy_bonus = w[start + 7] if rating == Rating.Easy else 1

    recall_stability = stability * (
        1
        + math.exp(w[start] - 1.5)
        * (11 - difficulty)
        * stability ** -w[start + 1]
        * (math.exp((1 - retrievability) * w[start + 2]) - 1)
        * hard_penalty
        * easy_bonus
    )

    return max(forget_stability, recall_stability)


def _next_difficulty(
    w: Sequence[float], *, difficulty: float, retrievability: float, rating: Rating
) -> float:
    delta_difficulty = -w[6] * (rating - 3)
    if rating == Rating.Again:
        # forgetting says less about difficulty if it was to be expected
        delta_difficulty *= retrievability + 0.1

    damped_difficulty = difficulty + (10 - difficulty) * delta_difficulty / 9

    return 0.01 * _initial_difficulty(w, Rating.Easy) + 0.99 * damped_difficulty


def next_state(
    w: Sequence[float], state: MemoryState, elapsed_days: float, rating: Rating
) -> MemoryState:
    """
    Returns the memory state after a review. Same-day reviews are not a special case.
    """

    state = _clamp_state(state)
    elapsed_days = max(elapsed_days, 0.0)
    card_retrievability = _forgetting_curve(w, state)(elapsed_days)

    stability = _clamp(
        _next_stability(
            w,
            start=_SLOW,
            stability=state.stability,
            difficulty=state.difficulty,
            retrievability=card_retrievability,
            rating=rating,
        ),
        STABILITY_MIN,
        STABILITY_MAX,
    )

    stability_fast = _next_stability(
        w,
        start=_FAST,
        stability=state.stability_fast,
        difficulty=state.difficulty,
        retrievability=_fast_curve(w, state.stability_fast)(elapsed_days),
        rating=rating,
    )
    if rating == Rating.Again:
        stability_fast = min(stability_fast, FAST_STABILITY_RATIO * stability)

    return _clamp_state(
        MemoryState(
            stability=stability,
            stability_fast=stability_fast,
            difficulty=_next_difficulty(
                w,
                difficulty=state.difficulty,
                retrievability=card_retrievability,
                rating=rating,
            ),
        )
    )
