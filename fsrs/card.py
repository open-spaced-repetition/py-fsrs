"""
fsrs.card
---------

This module defines the Card and State classes.

Classes:
    Card: Represents a flashcard in the FSRS system.
    State: Enum representing the learning state of a Card object.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TypedDict

from typing_extensions import NotRequired, Self

from fsrs._fsrs7 import S_MAX, S_MIN, MemoryState
from fsrs.state import State


class CardDict(TypedDict):
    """
    JSON-serializable dictionary representation of a Card object.
    """

    card_id: int
    state: int
    step: int | None
    stability: float | None
    difficulty: float | None
    due: str
    last_review: str | None
    model_version: NotRequired[int]
    stability_internal: NotRequired[float]
    stability_fast: NotRequired[float]


@dataclass(init=False)
class Card:
    """
    Represents a flashcard in the FSRS system.

    Attributes:
        card_id: The id of the card. Defaults to the epoch milliseconds of when the card was created.
        state: The card's current learning state.
        step: Index of the configured step, or None when no fixed steps remain.
        stability: Days to 90% recall (S90), before rounding, steps or fuzzing.
        stability_internal: Slow stability used by the model.
        stability_fast: Fast stability for FSRS-7.
        model_version: Version of the memory state, or None for a new card.
        difficulty: Core mathematical parameter used for future scheduling.
        due: The date and time when the card is due next.
        last_review: The date and time of the card's last review.
    """

    card_id: int
    state: State
    step: int | None
    stability: float | None
    difficulty: float | None
    due: datetime
    last_review: datetime | None
    _traces: tuple[float, float] | None = field(default=None, kw_only=True, repr=False)

    def __init__(
        self,
        card_id: int | None = None,
        state: State = State.Learning,
        step: int | None = None,
        stability: float | None = None,
        difficulty: float | None = None,
        due: datetime | None = None,
        last_review: datetime | None = None,
        *,
        model_version: int | None = None,
        stability_internal: float | None = None,
        stability_fast: float | None = None,
        _traces: tuple[float, float] | None = None,
    ) -> None:
        # dataclasses.replace passes the stored fields to this constructor.
        if _traces is not None:
            if (
                model_version is not None
                or stability_internal is not None
                or stability_fast is not None
            ):
                raise ValueError("Conflicting FSRS-7 traces")
            model_version = 7
            stability_internal, stability_fast = _traces
        if model_version == 7:
            if (
                stability is None
                or not math.isfinite(stability)
                or stability <= 0
                or stability_internal is None
                or not S_MIN <= stability_internal <= S_MAX
                or stability_fast is None
                or not S_MIN <= stability_fast <= S_MAX
                or difficulty is None
                or not 1 <= difficulty <= 10
            ):
                raise ValueError(
                    "FSRS-7 requires a valid S90, both traces and difficulty"
                )
            self._traces = (stability_internal, stability_fast)
        elif (
            model_version not in (6, None)
            or stability_internal is not None
            or stability_fast is not None
        ):
            raise ValueError("Unexpected model version or traces on an FSRS-6 card")

        if card_id is None:
            # epoch milliseconds of when the card was created
            card_id = int(datetime.now(timezone.utc).timestamp() * 1000)
            # wait 1ms to prevent potential card_id collision on next Card creation
            time.sleep(0.001)
        self.card_id = card_id

        self.state = state

        if self.state == State.Learning and step is None and model_version != 7:
            step = 0
        self.step = step

        self.stability = stability
        self.difficulty = difficulty

        if due is None:
            due = datetime.now(timezone.utc)
        self.due = due

        self.last_review = last_review

    @property
    def model_version(self) -> int | None:
        if self._traces is not None:
            return 7
        return 6 if self.stability is not None else None

    @property
    def stability_internal(self) -> float | None:
        return self._traces[0] if self._traces is not None else self.stability

    @property
    def stability_fast(self) -> float | None:
        return self._traces[1] if self._traces is not None else None

    @property
    def _memory(self) -> MemoryState | None:
        if self._traces is None:
            return None
        if self.difficulty is None or not 1 <= self.difficulty <= 10:
            raise ValueError("FSRS-7 difficulty must be between 1 and 10")
        return MemoryState(self._traces[0], self._traces[1], self.difficulty)

    def _set_memory(self, memory: MemoryState, s90: float | None) -> None:
        self._traces = (memory.slow, memory.fast)
        self.stability = s90
        self.difficulty = memory.difficulty

    def to_dict(self) -> CardDict:
        """
        Returns a dictionary representation of the Card object.

        Returns:
            CardDict: A dictionary representation of the Card object.
        """

        data: CardDict = {
            "card_id": self.card_id,
            "state": self.state.value,
            "step": self.step,
            "stability": self.stability,
            "difficulty": self.difficulty,
            "due": self.due.isoformat(),
            "last_review": self.last_review.isoformat() if self.last_review else None,
        }
        if self._traces is not None:
            data["model_version"] = 7
            data["stability_internal"], data["stability_fast"] = self._traces
        return data

    @classmethod
    def from_dict(cls, source_dict: CardDict) -> Self:
        """
        Creates a Card object from an existing dictionary.

        Args:
            source_dict: A dictionary representing an existing Card object.

        Returns:
            Self: A Card object created from the provided dictionary.
        """

        return cls(
            card_id=int(source_dict["card_id"]),
            state=State(int(source_dict["state"])),
            step=source_dict["step"],
            model_version=source_dict.get("model_version"),
            stability_internal=source_dict.get("stability_internal"),
            stability_fast=source_dict.get("stability_fast"),
            stability=(
                float(source_dict["stability"]) if source_dict["stability"] else None
            ),
            difficulty=(
                float(source_dict["difficulty"]) if source_dict["difficulty"] else None
            ),
            due=datetime.fromisoformat(source_dict["due"]),
            last_review=(
                datetime.fromisoformat(source_dict["last_review"])
                if source_dict["last_review"]
                else None
            ),
        )

    def to_json(self, indent: int | str | None = None) -> str:
        """
        Returns a JSON-serialized string of the Card object.

        Args:
            indent: Equivalent argument to the indent in json.dumps()

        Returns:
            str: A JSON-serialized string of the Card object.
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, source_json: str) -> Self:
        """
        Creates a Card object from a JSON-serialized string.

        Args:
            source_json: A JSON-serialized string of an existing Card object.

        Returns:
            Self: A Card object created from the JSON string.
        """

        source_dict: CardDict = json.loads(source_json)
        return cls.from_dict(source_dict=source_dict)


__all__ = ["Card"]
