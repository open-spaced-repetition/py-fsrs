"""Scalar FSRS-7 model, following fsrs-rs 7.0.0. All times are in days."""

from __future__ import annotations

from math import exp, expm1, log
from struct import pack, unpack
from typing import NamedTuple

from fsrs.rating import Rating

# fmt: off
FSRS7_DEFAULT_PARAMETERS = (
    0.1104, 2.2395, 3.9221, 11.7841, 6.1686, 0.6457, 3.6807,
    1.9795, 0.0, 1.3826, 0.7024, 0.5999, 0.8146, 0.6398, 1.0,
    1.3207, 0.6707, 3.8668, 0.4416, 0.0934, 1.8631, 0.6162, 1.0869,
    0.1567, 0.0801, 0.2421, 0.9464, 0.1433, 0.7145, 0.0, 0.5667,
    0.3734, 0.5333, 0.3048,
)

S_MIN, S_MAX = 0.0001, 36500.0
_BOUNDS = (
    (S_MIN, 50), (S_MIN, 100), (S_MIN, 100), (S_MIN, 100),
    (1, 10), (0.001, 4), (0.1, 4),
    (0, 4), (0, 1.2), (0.3, 3), (0.01, 1.5), (0.1, 1), (0, 3.5), (0, 1), (1, 7),
    (0, 4), (0, 2), (0.5, 6), (0.001, 1.5), (0.001, 1), (0, 5), (0, 1), (1, 7),
    (0.01, 0.25), (0.01, 0.95), (0.2, 0.85), (0.5, 0.99), (0.01, 1),
    (0.1, 1), (0, 0.9), (0.1, 1.1), (0, 1), (0, 0.6), (0, 0.6),
)
# fmt: on

_LOG_MIN_TIME = log(1 / 86400)
_LOG_MAX_TIME = log(S_MAX)


class MemoryState(NamedTuple):
    slow: float
    fast: float
    difficulty: float


def _stability(value: float) -> float:
    return min(max(value, S_MIN), S_MAX)


def _bounded_parameter(index: int, value: float, low: float, high: float) -> float:
    if low <= value <= high:
        return value
    # Rust optimizes in f32. Only accept the exact f32 image of the endpoint.
    bound = low if value < low else high
    if value == unpack("f", pack("f", bound))[0]:
        return bound
    raise ValueError(f"parameters[{index}] must be between {low} and {high}")


class Curve:
    """Precompute the state-dependent coefficients once per interval search."""

    __slots__ = ("d1", "d2", "k1", "k2", "mix", "start")

    def __init__(self, model: FSRS7, state: MemoryState) -> None:
        w = model.parameters
        slow, fast, difficulty = state
        self.d1 = -min(0.95, max(0.01, w[23] * fast ** (w[33] - 0.3)))
        self.d2 = -w[24]
        self.k1 = expm1(min(60.0, model.log_base / self.d1)) / fast
        self.k2 = model.factor * exp((difficulty - 5) * (w[32] - 0.3)) / slow
        a = w[27] * fast ** -w[29]
        b = w[28] * slow ** w[30] * exp((difficulty - 5) * (w[31] - 0.5))
        self.mix = a / (a + b)
        self.start = max(slow, fast)

    def recall(self, days: float) -> tuple[float, float]:
        """Return overall recall and the fast component used by the transition."""
        fast = (1 + self.k1 * days) ** self.d1
        slow = (1 + self.k2 * days) ** self.d2
        return (self.mix * fast + (1 - self.mix) * slow) * 0.99998 + 1e-5, fast

    def interval(self, retention: float) -> float:
        """Invert the mixture with bounded Newton steps in log time."""
        if retention >= 0.9999:
            return 0.0
        retention = max(0.0001, retention)
        u = log(self.start)
        for _ in range(7):
            u = min(_LOG_MAX_TIME, max(_LOG_MIN_TIME, u))
            t = exp(u)
            x, y = self.k1 * t, self.k2 * t
            a = self.mix * (1 + x) ** self.d1
            b = (1 - self.mix) * (1 + y) ** self.d2
            error = (a + b) * 0.99998 + 1e-5 - retention
            if abs(error) < 1e-12:
                return min(t, S_MAX)
            slope = (a * self.d1 * x / (1 + x) + b * self.d2 * y / (1 + y)) * 0.99998
            u -= min(4.0, max(-4.0, error / min(-1e-12, slope)))
        t = min(exp(u), S_MAX)
        if abs(self.recall(t)[0] - retention) <= 1e-3:
            return t

        # Flat tails and very short intervals can defeat Newton's method.
        low, high = 0.0, max(1.0, self.start)
        while high < S_MAX and self.recall(high)[0] > retention:
            high = min(S_MAX, 2 * high)
        for _ in range(50):
            mid = (low + high) / 2
            if self.recall(mid)[0] > retention:
                low = mid
            else:
                high = mid
        return (low + high) / 2


class FSRS7:
    def __init__(self, parameters: tuple[float, ...]) -> None:
        w = self.parameters = tuple(
            _bounded_parameter(i, float(p), low, high)
            for i, (p, (low, high)) in enumerate(zip(parameters, _BOUNDS, strict=True))
        )
        if not w[0] <= w[1] <= w[2] <= w[3] or w[25] > w[26]:
            raise ValueError("Expected ordered initial stabilities and recall bases")
        self.log_base = log(w[25])
        self.factor = w[26] ** (-1 / w[24]) - 1
        self.initial_difficulties = tuple(w[4] - exp(w[5] * i) + 1 for i in range(4))
        self.growth = (exp(w[7] - 1.5), exp(w[15] - 1.5))

    def _trace(
        self, s: float, d: float, r: float, rating: Rating, offset: int
    ) -> float:
        w = self.parameters
        if rating == Rating.Again:
            lapse = w[offset + 3] * ((s + 1) ** w[offset + 4] - 1)
            return _stability(min(s, lapse * exp((1 - r) * w[offset + 5])))
        gain = self.growth[0 if offset == 7 else 1] * (11 - d) * s ** -w[offset + 1]
        gain *= expm1((1 - r) * w[offset + 2])
        if rating == Rating.Hard:
            gain *= w[offset + 6]
        elif rating == Rating.Easy:
            gain *= w[offset + 7]
        return _stability(s * (1 + gain))

    def advance(
        self, state: MemoryState | None, rating: Rating, days: float
    ) -> MemoryState:
        if state is None:
            slow = self.parameters[rating - 1]
            d = self.initial_difficulties[rating - 1]
            return MemoryState(slow, _stability(0.8 * slow), min(10.0, max(1.0, d)))

        r, r_fast = Curve(self, state).recall(days)
        d = state.difficulty
        slow = self._trace(state.slow, d, r, rating, 7)
        fast = self._trace(state.fast, d, r_fast, rating, 15)
        delta = -self.parameters[6] * (rating - 3)
        if rating == Rating.Again:
            fast = _stability(min(fast, 0.8 * slow))
            delta *= r + 0.1
        d += (10 - d) * delta / 9
        d = 0.01 * self.initial_difficulties[3] + 0.99 * d
        return MemoryState(slow, fast, min(10.0, max(1.0, d)))

    def calibrate(self, s90: float, difficulty: float, ratio: float) -> MemoryState:
        """Fit both traces to a known S90, preserving their ratio where possible."""
        low, high = log(S_MIN), _LOG_MAX_TIME
        for _ in range(50):
            mid = (low + high) / 2
            slow = _stability(exp(mid))
            state = MemoryState(slow, _stability(slow * ratio), difficulty)
            r = Curve(self, state).recall(s90)[0]
            if abs(r - 0.9) < 1e-12:
                return state
            if r < 0.9:
                low = mid
            else:
                high = mid
        raise ValueError("Cannot preserve S90 within FSRS-7 stability bounds")
