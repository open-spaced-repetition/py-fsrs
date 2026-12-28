import json
import random
import re
import struct
import sys
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from fsrs import FSRS6_DEFAULT_PARAMETERS, FSRS7_DEFAULT_PARAMETERS
from fsrs._fsrs7 import Curve
from fsrs.card import Card, State
from fsrs.review_log import Rating, ReviewLog
from fsrs.scheduler import DEFAULT_PARAMETERS, STABILITY_MIN, Scheduler

TEST_RATINGS_1 = (
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Again,
    Rating.Again,
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Good,
)


class TestPyFSRS:
    def test_review_card(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()
        review_datetime = datetime(2022, 11, 29, 12, 30, 0, 0, timezone.utc)

        ivl_history = []
        for rating in TEST_RATINGS_1:
            card, _ = scheduler.review_card(
                card=card, rating=rating, review_datetime=review_datetime
            )

            ivl = (card.due - card.last_review).days
            ivl_history.append(ivl)

            review_datetime = card.due

        assert ivl_history == [0, 2, 11, 46, 163, 498, 0, 0, 2, 4, 7, 12, 21]

    def test_repeated_correct_reviews(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()
        review_datetimes = [
            datetime(2022, 11, 29, 12, 30, 0, i, timezone.utc) for i in range(10)
        ]

        for review_datetime in review_datetimes:
            card, _ = scheduler.review_card(
                card=card, rating=Rating.Easy, review_datetime=review_datetime
            )

        assert card.difficulty == 1.0

    def test_memo_state(self):
        scheduler = Scheduler()

        ratings = (
            Rating.Again,
            Rating.Good,
            Rating.Good,
            Rating.Good,
            Rating.Good,
            Rating.Good,
        )
        ivl_history = [0, 0, 1, 3, 8, 21]

        card = Card()
        review_datetime = datetime(2022, 11, 29, 12, 30, 0, 0, timezone.utc)

        for rating, ivl in zip(ratings, ivl_history):
            review_datetime += timedelta(days=ivl)
            card, _ = scheduler.review_card(
                card=card, rating=rating, review_datetime=review_datetime
            )

        assert card.stability == pytest.approx(53.62691, abs=1e-4)
        assert card.difficulty == pytest.approx(6.3574867, abs=1e-4)

    def test_repeat_default_arg(self):
        scheduler = Scheduler()

        card = Card()

        rating = Rating.Good

        card, _ = scheduler.review_card(
            card=card,
            rating=rating,
        )

        due = card.due

        time_delta = due - datetime.now(timezone.utc)

        assert time_delta.seconds > 500  # due in approx. 8-10 minutes

    def test_datetime(self):
        scheduler = Scheduler()
        card = Card()

        # new cards should be due immediately after creation
        assert datetime.now(timezone.utc) >= card.due

        # comparing timezone aware cards with deprecated datetime.utcnow() should raise a TypeError
        with pytest.raises(TypeError):
            assert datetime.now() >= card.due

        # repeating a card with a non-utc, non-timezone-aware datetime object should raise a Value Error
        with pytest.raises(ValueError):
            scheduler.review_card(
                card=card,
                rating=Rating.Good,
                review_datetime=datetime(2022, 11, 29, 12, 30, 0, 0),
            )

        # review a card with rating good before next tests
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )

        # card object's due and last_review attributes must be timezone aware and UTC
        assert card.due.tzinfo == timezone.utc
        assert card.last_review.tzinfo == timezone.utc
        # card object's due datetime should be later than its last review
        assert card.due >= card.last_review

    def test_review_card_accepts_any_utc_tzinfo(self):
        # A UTC tzinfo other than the timezone.utc singleton, such as
        # ZoneInfo("UTC") or pytz.utc. It compares unequal to timezone.utc,
        # so the old `tzinfo != timezone.utc` check rejected it.
        class OtherUTC(tzinfo):
            def utcoffset(self, dt):
                return timedelta(0)

            def dst(self, dt):
                return timedelta(0)

            def tzname(self, dt):
                return "UTC"

        other_utc = OtherUTC()
        assert other_utc != timezone.utc

        scheduler = Scheduler(enable_fuzzing=False)
        review_datetime = datetime(2022, 11, 29, 12, 30, 0, 0, timezone.utc)
        expected_card, _ = scheduler.review_card(
            card=Card(card_id=1), rating=Rating.Good, review_datetime=review_datetime
        )

        card, review_log = scheduler.review_card(
            card=Card(card_id=1),
            rating=Rating.Good,
            review_datetime=review_datetime.replace(tzinfo=other_utc),
        )

        assert card == expected_card
        # stored datetimes are normalized to timezone.utc
        assert card.due.tzinfo is timezone.utc
        assert card.last_review.tzinfo is timezone.utc
        assert review_log.review_datetime.tzinfo is timezone.utc

        # aware datetimes with a non-zero UTC offset are still rejected
        with pytest.raises(ValueError):
            scheduler.review_card(
                card=Card(),
                rating=Rating.Good,
                review_datetime=datetime(
                    2022, 11, 29, 12, 30, 0, 0, timezone(timedelta(hours=1))
                ),
            )

    def test_Card_dict_serialize(self):
        scheduler = Scheduler()

        # create card object the normal way
        card = Card()

        # card object is not naturally JSON serializable
        with pytest.raises(TypeError):
            json.dumps(card.__dict__)

        # card object's to_dict() method makes it JSON serializable
        assert type(json.dumps(card.to_dict())) is str

        # we can reconstruct a copy of the card object equivalent to the original
        card_dict = card.to_dict()
        copied_card = Card.from_dict(card_dict)

        assert vars(card) == vars(copied_card)
        assert card.to_dict() == copied_card.to_dict()

        # (x2) perform the above tests once more with a repeated card
        reviewed_card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )

        with pytest.raises(TypeError):
            json.dumps(reviewed_card.__dict__)

        assert type(json.dumps(reviewed_card.to_dict())) is str

        reviewed_card_dict = reviewed_card.to_dict()
        copied_reviewed_card = Card.from_dict(reviewed_card_dict)

        assert vars(reviewed_card) == vars(copied_reviewed_card)
        assert reviewed_card.to_dict() == copied_reviewed_card.to_dict()

        # original card and repeated card are different
        assert vars(card) != vars(reviewed_card)
        assert card.to_dict() != reviewed_card.to_dict()

    def test_Card_json_serialize(self):
        scheduler = Scheduler()

        # create card object the normal way
        card = Card()

        # we can reconstruct a copy of the card object equivalent to the original
        card_json = card.to_json()
        copied_card = Card.from_json(card_json)

        assert card == copied_card
        assert card.to_json() == copied_card.to_json()

        # (x2) perform the above tests once more with a repeated card
        reviewed_card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )

        reviewed_card_json = reviewed_card.to_json()
        copied_reviewed_card = Card.from_json(reviewed_card_json)

        assert reviewed_card == copied_reviewed_card
        assert reviewed_card.to_json() == copied_reviewed_card.to_json()

        # original card and repeated card are different
        assert card != reviewed_card
        assert card.to_json() != reviewed_card.to_json()

    def test_ReviewLog_dict_serialize(self):
        scheduler = Scheduler()

        card = Card()

        # review a card to get the review_log
        card, review_log = scheduler.review_card(card=card, rating=Rating.Again)

        # ReviewLog object is not naturally JSON serializable
        with pytest.raises(TypeError):
            json.dumps(review_log.__dict__)

        # review_log object's to_dict() method makes it JSON serializable
        assert type(json.dumps(review_log.to_dict())) is str

        # we can reconstruct a copy of the review_log object equivalent to the original
        review_log_dict = review_log.to_dict()
        copied_review_log = ReviewLog.from_dict(review_log_dict)
        assert review_log.to_dict() == copied_review_log.to_dict()

        # (x2) perform the above tests once more with a review_log from a reviewed card
        rating = Rating.Good
        card, next_review_log = scheduler.review_card(
            card=card, rating=rating, review_datetime=datetime.now(timezone.utc)
        )

        with pytest.raises(TypeError):
            json.dumps(next_review_log.__dict__)

        assert type(json.dumps(next_review_log.to_dict())) is str

        next_review_log_dict = next_review_log.to_dict()
        copied_next_review_log = ReviewLog.from_dict(next_review_log_dict)

        assert next_review_log.to_dict() == copied_next_review_log.to_dict()

        # original review log and next review log are different
        assert review_log.to_dict() != next_review_log.to_dict()

    def test_ReviewLog_json_serialize(self):
        scheduler = Scheduler()

        card = Card()

        card, review_log = scheduler.review_card(card=card, rating=Rating.Again)

        # ReviewLog object is not naturally JSON-serializable
        with pytest.raises(TypeError):
            json.dumps(review_log.__dict__)

        # we can reconstruct a copy of the ReviewLog object equivalent to the original
        review_log_json = review_log.to_json()
        copied_review_log = ReviewLog.from_json(review_log_json)

        assert review_log == copied_review_log
        assert review_log.to_json() == copied_review_log.to_json()

        # (x2) perform the above tests one more with a review_log from a reviewed card
        rating = Rating.Good
        _, next_review_log = scheduler.review_card(
            card=card, rating=rating, review_datetime=datetime.now(timezone.utc)
        )

        next_review_log_json = next_review_log.to_json()
        copied_next_review_log = ReviewLog.from_json(next_review_log_json)

        assert next_review_log == copied_next_review_log
        assert next_review_log.to_json() == copied_next_review_log.to_json()

        # original review log and next review lot are different
        assert review_log != next_review_log
        assert review_log.to_json() != next_review_log.to_json()

    def test_Scheduler_dict_serialize(self):
        scheduler = Scheduler()

        # Scheduler objects are json-serializable through its .to_dict() method
        assert type(json.dumps(scheduler.to_dict())) is str

        # scheduler can be serialized and de-serialized while remaining the same
        scheduler_dict = scheduler.to_dict()
        copied_scheduler = Scheduler.from_dict(scheduler_dict)
        assert vars(scheduler) == vars(copied_scheduler)
        assert scheduler.to_dict() == copied_scheduler.to_dict()

    def test_Scheduler_json_serialize(self):
        scheduler = Scheduler()

        # Scheduler objects are json-serializable through its .to_json() method
        assert type(json.dumps(scheduler.to_json())) is str

        # scheduler can be serialized and de-serialized while remaining the same
        scheduler_json = scheduler.to_json()
        copied_scheduler = Scheduler.from_json(source_json=scheduler_json)
        assert scheduler == copied_scheduler
        assert scheduler.to_json() == copied_scheduler.to_json()

    def test_scheduler_preserves_fractional_steps(self):
        scheduler = Scheduler(
            learning_steps=[timedelta(milliseconds=500), timedelta(minutes=1)],
            relearning_steps=[timedelta(seconds=2, microseconds=250000)],
        )

        serialized = scheduler.to_dict()
        assert type(serialized["learning_steps"][1]) is int
        assert Scheduler.from_dict(serialized) == scheduler
        assert Scheduler.from_json(scheduler.to_json()) == scheduler

    def test_custom_scheduler_args(self):
        scheduler = Scheduler(
            desired_retention=0.9,
            maximum_interval=36500,
            enable_fuzzing=False,
        )
        card = Card()
        now = datetime(2022, 11, 29, 12, 30, 0, 0, timezone.utc)

        ivl_history = []

        for rating in TEST_RATINGS_1:
            card, _ = scheduler.review_card(card, rating, now)
            ivl = (card.due - card.last_review).days
            ivl_history.append(ivl)
            now = card.due

        assert ivl_history == [0, 2, 11, 46, 163, 498, 0, 0, 2, 4, 7, 12, 21]

        # initialize another scheduler and verify parameters are properly set
        parameters2 = (
            0.1456,
            0.4186,
            1.1104,
            4.1315,
            5.2417,
            1.3098,
            0.8975,
            0.0010,
            1.5674,
            0.0567,
            0.9661,
            2.0275,
            0.1592,
            0.2446,
            1.5071,
            0.2272,
            2.8755,
            1.234,
            0.56789,
            0.1437,
            0.2,
        )
        desired_retention2 = 0.85
        maximum_interval2 = 3650
        scheduler2 = Scheduler(
            parameters=parameters2,
            desired_retention=desired_retention2,
            maximum_interval=maximum_interval2,
        )

        assert scheduler2.parameters == parameters2
        assert scheduler2.desired_retention == desired_retention2
        assert scheduler2.maximum_interval == maximum_interval2

    def test_retrievability(self):
        scheduler = Scheduler()

        card = Card()

        # retrievabiliy of New card
        assert card.state == State.Learning
        retrievability = scheduler.get_card_retrievability(card=card)
        assert retrievability == 0

        # retrievabiliy of Learning card
        card, _ = scheduler.review_card(card, Rating.Good)
        assert card.state == State.Learning
        retrievability = scheduler.get_card_retrievability(card=card)
        assert 0 <= retrievability <= 1

        # retrievabiliy of Review card
        card, _ = scheduler.review_card(card, Rating.Good)
        assert card.state == State.Review
        retrievability = scheduler.get_card_retrievability(card=card)
        assert 0 <= retrievability <= 1

        # retrievabiliy of Relearning card
        card, _ = scheduler.review_card(card, Rating.Again)
        assert card.state == State.Relearning
        retrievability = scheduler.get_card_retrievability(card=card)
        assert 0 <= retrievability <= 1

    def test_good_learning_steps(self):
        scheduler = Scheduler()

        created_at = datetime.now(timezone.utc)
        card = Card()

        assert card.state == State.Learning
        assert card.step == 0

        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Learning
        assert card.step == 1
        assert (
            round((card.due - created_at).total_seconds() / 100) == 6
        )  # card is due in approx. 10 minutes (600 seconds)

        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )
        assert card.state == State.Review
        assert card.step is None
        assert (
            round((card.due - created_at).total_seconds() / 3600) >= 24
        )  # card is due in over a day

    def test_again_learning_steps(self):
        scheduler = Scheduler()

        created_at = datetime.now(timezone.utc)
        card = Card()

        assert card.state == State.Learning
        assert card.step == 0

        rating = Rating.Again
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Learning
        assert card.step == 0
        assert (
            round((card.due - created_at).total_seconds() / 10) == 6
        )  # card is due in approx. 1 minute (60 seconds)

    def test_hard_learning_steps(self):
        scheduler = Scheduler()

        created_at = datetime.now(timezone.utc)
        card = Card()

        assert card.state == State.Learning
        assert card.step == 0

        rating = Rating.Hard
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Learning
        assert card.step == 0
        assert (
            round((card.due - created_at).total_seconds() / 10) == 33
        )  # card is due in approx. 5.5 minutes (330 seconds)

    def test_easy_learning_steps(self):
        scheduler = Scheduler()

        created_at = datetime.now(timezone.utc)
        card = Card()

        assert card.state == State.Learning
        assert card.step == 0

        rating = Rating.Easy
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Review
        assert card.step is None
        assert (
            round((card.due - created_at).total_seconds() / 86400) >= 1
        )  # card is due in at least 1 full day

    def test_review_state(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()

        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Review
        assert card.step is None

        prev_due = card.due
        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Review
        assert (
            round((card.due - prev_due).total_seconds() / 3600) >= 24
        )  # card is due in at least 1 full day

        # rate the card again
        prev_due = card.due
        rating = Rating.Again
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Relearning
        assert (
            round((card.due - prev_due).total_seconds() / 60) == 10
        )  # card is due in 10 minutes

    def test_relearning(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()

        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        prev_due = card.due
        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        # rate the card again
        prev_due = card.due
        rating = Rating.Again
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Relearning
        assert card.step == 0
        assert (
            round((card.due - prev_due).total_seconds() / 60) == 10
        )  # card is due in 10 minutes

        prev_due = card.due
        rating = Rating.Again
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Relearning
        assert card.step == 0
        assert (
            round((card.due - prev_due).total_seconds() / 60) == 10
        )  # card is due in 10 minutes

        prev_due = card.due
        rating = Rating.Good
        card, _ = scheduler.review_card(
            card=card, rating=rating, review_datetime=card.due
        )

        assert card.state == State.Review
        assert card.step is None
        assert (
            round((card.due - prev_due).total_seconds() / 3600) >= 24
        )  # card is due in at least 1 full day

    def test_fuzz(self):
        scheduler = Scheduler()

        # seed 1
        random.seed(42)

        card = Card()
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )
        prev_due = card.due
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )
        interval = card.due - prev_due

        assert interval.days == 12

        # seed 2
        random.seed(12345)

        card = Card()
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )
        prev_due = card.due
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )
        interval = card.due - prev_due

        assert interval.days == 11

    def test_fuzzed_interval_edges(self, monkeypatch):
        scheduler = Scheduler()

        # a 10-day interval has a fuzz range of 8 to 12 days, five days with equal chances
        for random_value, expected_days in (
            (0.0, 8),
            (0.1999, 8),
            (0.2, 9),
            (0.7999, 11),
            (0.8, 12),
            (0.9999999, 12),
        ):
            monkeypatch.setattr(
                "fsrs.scheduler.random", lambda value=random_value: value
            )
            fuzzed_interval = scheduler._get_fuzzed_interval(
                interval=timedelta(days=10)
            )
            assert fuzzed_interval.days == expected_days

    def test_fuzzed_interval_stays_in_fuzz_range(self):
        scheduler = Scheduler()
        random.seed(42)

        # (interval, min_ivl, max_ivl), as computed by the fuzz ranges
        for interval_days, min_ivl, max_ivl in (
            (3, 2, 4),
            (10, 8, 12),
            (30, 27, 33),
            (100, 93, 107),
        ):
            fuzzed_days = {
                scheduler._get_fuzzed_interval(
                    interval=timedelta(days=interval_days)
                ).days
                for _ in range(2000)
            }
            assert fuzzed_days == set(range(min_ivl, max_ivl + 1))

    def test_no_learning_steps(self):
        scheduler = Scheduler(learning_steps=())

        assert len(scheduler.learning_steps) == 0

        card = Card()
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Again, review_datetime=datetime.now(timezone.utc)
        )

        assert card.state == State.Review
        interval = (card.due - card.last_review).days
        assert interval >= 1

    def test_no_relearning_steps(self):
        scheduler = Scheduler(relearning_steps=())

        assert len(scheduler.relearning_steps) == 0

        card = Card()
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Learning
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )
        assert card.state == State.Review
        card, _ = scheduler.review_card(
            card=card, rating=Rating.Again, review_datetime=card.due
        )
        assert card.state == State.Review

        interval = (card.due - card.last_review).days
        assert interval >= 1

    def test_one_card_multiple_schedulers(self):
        scheduler_with_two_learning_steps = Scheduler(
            learning_steps=(timedelta(minutes=1), timedelta(minutes=10))
        )
        scheduler_with_one_learning_step = Scheduler(
            learning_steps=(timedelta(minutes=1),)
        )
        scheduler_with_no_learning_steps = Scheduler(learning_steps=())

        scheduler_with_two_relearning_steps = Scheduler(
            relearning_steps=(
                timedelta(minutes=1),
                timedelta(minutes=10),
            )
        )
        scheduler_with_one_relearning_step = Scheduler(
            relearning_steps=(timedelta(minutes=1),)
        )
        scheduler_with_no_relearning_steps = Scheduler(relearning_steps=())

        card = Card()

        # learning-state tests
        assert len(scheduler_with_two_learning_steps.learning_steps) == 2
        card, _ = scheduler_with_two_learning_steps.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Learning
        assert card.step == 1

        assert len(scheduler_with_one_learning_step.learning_steps) == 1
        card, _ = scheduler_with_one_learning_step.review_card(
            card=card, rating=Rating.Again, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Learning
        assert card.step == 0

        assert len(scheduler_with_no_learning_steps.learning_steps) == 0
        card, _ = scheduler_with_no_learning_steps.review_card(
            card=card, rating=Rating.Hard, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Review
        assert card.step is None

        # relearning-state tests
        assert len(scheduler_with_two_relearning_steps.relearning_steps) == 2
        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Again, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Relearning
        assert card.step == 0

        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Good, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Relearning
        assert card.step == 1

        assert len(scheduler_with_one_relearning_step.relearning_steps) == 1
        card, _ = scheduler_with_one_relearning_step.review_card(
            card=card, rating=Rating.Again, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Relearning
        assert card.step == 0

        assert len(scheduler_with_no_relearning_steps.relearning_steps) == 0
        card, _ = scheduler_with_no_relearning_steps.review_card(
            card=card, rating=Rating.Hard, review_datetime=datetime.now(timezone.utc)
        )
        assert card.state == State.Review
        assert card.step is None

    def test_maximum_interval(self):
        maximum_interval = 100
        scheduler = Scheduler(maximum_interval=maximum_interval)

        card = Card()

        card, _ = scheduler.review_card(
            card=card, rating=Rating.Easy, review_datetime=card.due
        )
        assert (card.due - card.last_review).days <= scheduler.maximum_interval

        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )
        assert (card.due - card.last_review).days <= scheduler.maximum_interval

        card, _ = scheduler.review_card(
            card=card, rating=Rating.Easy, review_datetime=card.due
        )
        assert (card.due - card.last_review).days <= scheduler.maximum_interval

        card, _ = scheduler.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )
        assert (card.due - card.last_review).days <= scheduler.maximum_interval

    def test_class_repr(self):
        card = Card()

        assert str(card) == repr(card)

        scheduler = Scheduler()

        assert str(scheduler) == repr(scheduler)

        card, review_log = scheduler.review_card(card=card, rating=Rating.Good)

        assert str(review_log) == repr(review_log)

    def test_unique_card_ids(self):
        card_ids = []
        for i in range(1000):
            card = Card()
            card_id = card.card_id
            card_ids.append(card_id)

        assert len(card_ids) == len(set(card_ids))

    def test_stability_lower_bound(self):
        """
        Ensure that a Card object's stability is always >= STABILITY_MIN
        """

        scheduler = Scheduler()

        card = Card()

        for _ in range(1000):
            card, _ = scheduler.review_card(
                card=card,
                rating=Rating.Again,
                review_datetime=card.due + timedelta(days=1),
            )
            assert card.stability >= STABILITY_MIN

    def test_same_day_hard_review_does_not_decrease_stability(self):
        scheduler = Scheduler(learning_steps=())
        review_datetime = datetime(2026, 1, 1, tzinfo=timezone.utc)
        card, _ = scheduler.review_card(Card(), Rating.Good, review_datetime)
        previous_stability = card.stability

        card, _ = scheduler.review_card(
            card, Rating.Hard, review_datetime + timedelta(minutes=1)
        )

        assert card.stability == previous_stability

    def test_scheduler_parameter_validation(self):
        # initializing a Scheduler object with valid parameters works
        good_parameters = DEFAULT_PARAMETERS
        assert type(Scheduler(parameters=good_parameters)) is Scheduler

        parameters_one_too_high = list(DEFAULT_PARAMETERS)
        parameters_one_too_high[6] = 100
        with pytest.raises(ValueError):
            Scheduler(parameters=parameters_one_too_high)

        parameters_one_too_low = list(DEFAULT_PARAMETERS)
        parameters_one_too_low[10] = -42
        with pytest.raises(ValueError):
            Scheduler(parameters=parameters_one_too_low)

        parameters_two_bad = list(DEFAULT_PARAMETERS)
        parameters_two_bad[0] = 0
        parameters_two_bad[3] = 101
        with pytest.raises(ValueError):
            Scheduler(parameters=parameters_two_bad)

        zero_parameters = []
        with pytest.raises(ValueError):
            Scheduler(parameters=zero_parameters)

        one_too_few_parameters = DEFAULT_PARAMETERS[:-1]
        with pytest.raises(ValueError):
            Scheduler(parameters=one_too_few_parameters)

        too_many_parameters = DEFAULT_PARAMETERS + (1, 2, 3)
        with pytest.raises(ValueError):
            Scheduler(parameters=too_many_parameters)

    def test_class___eq___methods(self):
        scheduler1 = Scheduler()
        scheduler2 = Scheduler(desired_retention=0.91)
        scheduler1_copy = deepcopy(scheduler1)

        assert scheduler1 != scheduler2
        assert scheduler1 == scheduler1_copy

        card_orig = Card()
        card_orig_copy = deepcopy(card_orig)

        assert card_orig == card_orig_copy

        card_review_1, review_log_review_1 = scheduler1.review_card(
            card=card_orig, rating=Rating.Good
        )

        review_log_review_1_copy = deepcopy(review_log_review_1)

        assert card_orig != card_review_1
        assert review_log_review_1 == review_log_review_1_copy

        _, review_log_review_2 = scheduler1.review_card(
            card=card_review_1, rating=Rating.Good
        )

        assert review_log_review_1 != review_log_review_2

    def test_learning_card_rate_hard_one_learning_step(self):
        first_learning_step = timedelta(minutes=10)

        scheduler_with_one_learning_step = Scheduler(
            learning_steps=(first_learning_step,)
        )

        card = Card()

        initial_due_datetime = card.due

        card, _ = scheduler_with_one_learning_step.review_card(
            card=card, rating=Rating.Hard, review_datetime=card.due
        )

        assert card.state == State.Learning

        new_due_datetime = card.due

        interval_length = new_due_datetime - initial_due_datetime

        expected_interval_length = first_learning_step * 1.5

        tolerance = timedelta(seconds=1)

        assert abs(interval_length - expected_interval_length) <= tolerance

    def test_learning_card_rate_hard_second_learning_step(self):
        first_learning_step = timedelta(minutes=1)
        second_learning_step = timedelta(minutes=10)

        scheduler_with_two_learning_steps = Scheduler(
            learning_steps=(first_learning_step, second_learning_step)
        )

        card = Card()

        assert card.state == State.Learning
        assert card.step == 0

        card, _ = scheduler_with_two_learning_steps.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )

        assert card.state == State.Learning
        assert card.step == 1

        due_datetime_after_first_review = card.due

        card, _ = scheduler_with_two_learning_steps.review_card(
            card=card,
            rating=Rating.Hard,
            review_datetime=due_datetime_after_first_review,
        )

        due_datetime_after_second_review = card.due

        assert card.state == State.Learning
        assert card.step == 1

        interval_length = (
            due_datetime_after_second_review - due_datetime_after_first_review
        )

        expected_interval_length = second_learning_step

        tolerance = timedelta(seconds=1)

        assert abs(interval_length - expected_interval_length) <= tolerance

    def test_long_term_stability_learning_state(self):
        # NOTE: currently, this test is mostly to make sure that
        # the unit tests cover the case when a card in the relearning state
        # is not reviewed on the same day to run the non-same-day stability calculations

        scheduler = Scheduler()

        card = Card()

        assert card.state == State.Learning

        card, _ = scheduler.review_card(
            card=card, rating=Rating.Easy, review_datetime=card.due
        )

        assert card.state == State.Review

        card, _ = scheduler.review_card(
            card=card, rating=Rating.Again, review_datetime=card.due
        )

        assert card.state == State.Relearning

        relearning_card_due_datetime = card.due

        # a full day after its next due date
        next_review_datetime_one_day_late = relearning_card_due_datetime + timedelta(
            days=1
        )

        card, _ = scheduler.review_card(
            card=card,
            rating=Rating.Good,
            review_datetime=next_review_datetime_one_day_late,
        )

        assert card.state == State.Review

    def test_relearning_card_rate_hard_one_relearning_step(self):
        first_relearning_step = timedelta(minutes=10)

        scheduler_with_one_relearning_step = Scheduler(
            relearning_steps=(first_relearning_step,)
        )

        card = Card()

        card, _ = scheduler_with_one_relearning_step.review_card(
            card=card, rating=Rating.Easy, review_datetime=card.due
        )

        assert card.state == State.Review

        card, _ = scheduler_with_one_relearning_step.review_card(
            card=card, rating=Rating.Again, review_datetime=card.due
        )

        assert card.state == State.Relearning
        assert card.step == 0

        prev_due_datetime = card.due

        card, _ = scheduler_with_one_relearning_step.review_card(
            card=card, rating=Rating.Hard, review_datetime=prev_due_datetime
        )

        assert card.state == State.Relearning
        assert card.step == 0

        new_due_datetime = card.due

        interval_length = new_due_datetime - prev_due_datetime

        expected_interval_length = first_relearning_step * 1.5

        tolerance = timedelta(seconds=1)

        assert abs(interval_length - expected_interval_length) <= tolerance

    def test_relearning_card_rate_hard_two_relearning_steps(self):
        first_relearning_step = timedelta(minutes=1)
        second_relearning_step = timedelta(minutes=10)

        scheduler_with_two_relearning_steps = Scheduler(
            relearning_steps=(first_relearning_step, second_relearning_step)
        )

        card = Card()

        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Easy, review_datetime=card.due
        )

        assert card.state == State.Review

        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Again, review_datetime=card.due
        )

        assert card.state == State.Relearning
        assert card.step == 0

        prev_due_datetime = card.due

        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Hard, review_datetime=prev_due_datetime
        )

        assert card.state == State.Relearning
        assert card.step == 0

        new_due_datetime = card.due

        interval_length = new_due_datetime - prev_due_datetime

        expected_interval_length = (
            first_relearning_step + second_relearning_step
        ) / 2.0

        tolerance = timedelta(seconds=1)

        assert abs(interval_length - expected_interval_length) <= tolerance

        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Good, review_datetime=card.due
        )

        assert card.state == State.Relearning
        assert card.step == 1

        prev_due_datetime = card.due

        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Hard, review_datetime=prev_due_datetime
        )

        new_due_datetime = card.due

        assert card.state == State.Relearning
        assert card.step == 1

        interval_length = new_due_datetime - prev_due_datetime

        expected_interval_length = second_relearning_step

        tolerance = timedelta(seconds=1)

        assert abs(interval_length - expected_interval_length) <= tolerance

        card, _ = scheduler_with_two_relearning_steps.review_card(
            card=card, rating=Rating.Easy, review_datetime=prev_due_datetime
        )

        assert card.state == State.Review
        assert card.step is None

    def test_reschedule_card_same_scheduler(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()

        review_logs = []
        for rating in TEST_RATINGS_1:
            card, review_log = scheduler.review_card(
                card=card, rating=rating, review_datetime=card.due
            )
            review_logs.append(review_log)

        rescheduled_card = scheduler.reschedule_card(card=card, review_logs=review_logs)

        assert card is not rescheduled_card
        assert card == rescheduled_card

    def test_reschedule_card_different_parameters(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()

        review_logs = []
        for rating in TEST_RATINGS_1:
            card, review_log = scheduler.review_card(
                card=card, rating=rating, review_datetime=card.due
            )
            review_logs.append(review_log)

        DIFFERENT_PARAMETERS = [
            0.12340357383516173,
            1.2931,
            2.397673571899466,
            8.2956,
            6.686820427099132,
            0.45021679958387956,
            3.077875127553957,
            0.053520395733247045,
            1.6539992229052127,
            0.1466206769107436,
            0.6300772488850335,
            1.611965002575047,
            0.012840136810798864,
            0.34853762746216305,
            1.8878958285806287,
            0.8546376191171063,
            1.8729,
            0.6748536823468675,
            0.20451266082721842,
            0.22622814695113844,
            0.46030603398979064,
        ]
        assert scheduler.parameters != DIFFERENT_PARAMETERS
        scheduler_with_different_parameters = Scheduler(parameters=DIFFERENT_PARAMETERS)
        rescheduled_card = scheduler_with_different_parameters.reschedule_card(
            card=card, review_logs=review_logs
        )

        assert card.card_id == rescheduled_card.card_id
        assert card.state == rescheduled_card.state
        assert card.step == rescheduled_card.step
        assert card.stability != rescheduled_card.stability
        assert card.difficulty != rescheduled_card.difficulty
        assert card.last_review == rescheduled_card.last_review
        assert card.due != rescheduled_card.due

    def test_reschedule_card_different_desired_retention(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()

        review_logs = []
        for rating in TEST_RATINGS_1:
            card, review_log = scheduler.review_card(
                card=card, rating=rating, review_datetime=card.due
            )
            review_logs.append(review_log)

        DIFFERENT_DESIRED_RETENTION = 0.8
        assert scheduler.desired_retention != DIFFERENT_DESIRED_RETENTION
        scheduler_with_different_retention = Scheduler(
            desired_retention=DIFFERENT_DESIRED_RETENTION
        )
        rescheduled_card = scheduler_with_different_retention.reschedule_card(
            card=card, review_logs=review_logs
        )

        assert card.card_id == rescheduled_card.card_id
        assert card.state == rescheduled_card.state
        assert card.step == rescheduled_card.step
        assert card.stability == rescheduled_card.stability
        assert card.difficulty == rescheduled_card.difficulty
        assert card.last_review == rescheduled_card.last_review
        assert card.due < rescheduled_card.due

    def test_reschedule_card_different_learning_steps(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()

        review_logs = []
        for rating in TEST_RATINGS_1:
            card, review_log = scheduler.review_card(
                card=card, rating=rating, review_datetime=card.due
            )
            review_logs.append(review_log)

        DIFFERENT_LEARNING_STEPS = [timedelta(minutes=1)] * len(review_logs)
        assert scheduler.learning_steps != DIFFERENT_LEARNING_STEPS
        scheduler_with_different_retention = Scheduler(
            learning_steps=DIFFERENT_LEARNING_STEPS
        )
        rescheduled_card = scheduler_with_different_retention.reschedule_card(
            card=card, review_logs=review_logs
        )

        assert card.card_id == rescheduled_card.card_id
        assert card.state != rescheduled_card.state
        assert card.step != rescheduled_card.step
        assert card.stability == rescheduled_card.stability
        assert card.difficulty == rescheduled_card.difficulty
        assert card.last_review == rescheduled_card.last_review
        assert card.due > rescheduled_card.due

    def test_reschedule_card_wrong_review_logs(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card = Card()

        review_logs = []
        for rating in TEST_RATINGS_1:
            card, review_log = scheduler.review_card(
                card=card, rating=rating, review_datetime=card.due
            )
            review_logs.append(review_log)

        DIFFERENT_CARD_ID = 123
        assert card.card_id != DIFFERENT_CARD_ID
        review_logs[0].card_id = DIFFERENT_CARD_ID

        EXPECTED_ERROR_MESSAGE = f"ReviewLog card_id {DIFFERENT_CARD_ID} does not match Card card_id {card.card_id}"
        with pytest.raises(ValueError, match=re.escape(EXPECTED_ERROR_MESSAGE)):
            _ = scheduler.reschedule_card(card=card, review_logs=review_logs)

    def test_Optimizer_lazy_loading(self):
        assert "fsrs.scheduler" in sys.modules
        assert "fsrs.card" in sys.modules
        assert "fsrs.review_log" in sys.modules

        assert "fsrs.optimizer" not in sys.modules

        from fsrs import Optimizer  # noqa: F401 (linter: unused import)

        assert "fsrs.optimizer" in sys.modules

    def test_import_non_existent_module(self):
        with pytest.raises(ImportError):
            from fsrs import NotAModule  # noqa: F401 (linter: unused import)


class TestFSRS7:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    @pytest.mark.parametrize(
        "index,bound",
        [
            (0, 0.0001),
            (1, 0.0001),
            (2, 0.0001),
            (3, 0.0001),
            (10, 0.01),
            (23, 0.01),
            (24, 0.01),
            (27, 0.01),
            (8, 1.2),
            (25, 0.85),
            (26, 0.99),
            (30, 1.1),
            (32, 0.6),
            (33, 0.6),
        ],
    )
    def test_rust_parameter_bounds(self, index, bound):
        parameters = list(FSRS7_DEFAULT_PARAMETERS)
        if index < 4:
            parameters[:index] = [bound] * index
        # A Rust optimizer can emit the nearest f32 on the outside of a bound.
        bits = struct.unpack("I", struct.pack("f", bound))[0]
        parameters[index] = struct.unpack("f", struct.pack("I", bits))[0]
        scheduler = Scheduler(parameters)
        assert scheduler.parameters[index] == bound
        assert Scheduler.from_json(scheduler.to_json()) == scheduler

        outside = bits + (1 if parameters[index] > bound else -1)
        parameters[index] = struct.unpack("f", struct.pack("I", outside))[0]
        with pytest.raises(ValueError, match=rf"parameters\[{index}\]"):
            Scheduler(parameters)

    def test_difficulty_round_trip(self):
        scheduler = Scheduler(FSRS7_DEFAULT_PARAMETERS, enable_fuzzing=False)
        card, _ = scheduler.review_card(Card(card_id=1), Rating.Good, self.start)
        when = self.start + timedelta(days=5)
        original = scheduler.get_card_retrievability(card, when)
        card.difficulty = 9
        restored = Card.from_json(card.to_json())
        recall = scheduler.get_card_retrievability(card, when)
        assert recall != original
        assert recall == scheduler.get_card_retrievability(restored, when)
        assert scheduler.review_card(card, Rating.Good, when) == scheduler.review_card(
            restored, Rating.Good, when
        )
        card.difficulty = 11
        with pytest.raises(ValueError, match="difficulty"):
            scheduler.get_card_retrievability(card, when)

    def test_replace_preserves_memory(self):
        scheduler = Scheduler(FSRS7_DEFAULT_PARAMETERS, enable_fuzzing=False)
        first, _ = scheduler.review_card(Card(card_id=1), Rating.Again, self.start)
        card, _ = scheduler.review_card(
            first, Rating.Easy, self.start + timedelta(seconds=1)
        )
        due = card.due + timedelta(minutes=5)
        copied = replace(card, due=due)
        assert copied.model_version == 7
        assert copied.step is None and copied.state == State.Learning
        assert copied.to_dict() == {**card.to_dict(), "due": due.isoformat()}
        assert scheduler.review_card(copied, Rating.Good, due) == scheduler.review_card(
            card, Rating.Good, due
        )
        with pytest.raises(ValueError, match="Conflicting"):
            replace(card, model_version=6)
        six, _ = Scheduler().review_card(Card(card_id=1), Rating.Good, self.start)
        assert replace(six) == six

    def test_migration_at_minimum_stability(self):
        scheduler = Scheduler(FSRS7_DEFAULT_PARAMETERS)
        card = Card(card_id=1, due=self.start)
        for _ in range(27):
            card, _ = scheduler.review_card(card, Rating.Again, card.due)
        assert card.stability_internal == card.stability_fast == 0.0001
        assert scheduler.migrate_card(card) == card

        # Changing a growth parameter leaves the forgetting curve unchanged.
        params = list(FSRS7_DEFAULT_PARAMETERS)
        params[7] += 0.1
        assert Scheduler(params).migrate_card(card) == card

        # A genuinely unattainable target must still fail.
        first, _ = scheduler.review_card(Card(card_id=1), Rating.Again, self.start)
        params[25] = 0.85
        with pytest.raises(ValueError, match="preserve S90"):
            Scheduler(params).migrate_card(first)

    # fsrs-rs 9fb0392, FSRS::new with the listed overrides. Carry the selected
    # next_states_with_elapsed_days memory into the next row. Columns are
    # rating, seconds, pre-review R, slow, fast, D, intervals at 70/90/97%.
    # fmt: off
    custom_histories = (
        (
            {8: 0.5, 14: 2.0, 29: 0.3},
            [
                (3, 0, 0.0, 3.9221, 3.13768, 3.5307243, 270.82022, 6.934984, 0.07219967),
                (2, 43200, 0.95854765, 4.82383, 74.27454, 6.1169777, 252.53899, 7.73044, 0.92320085),
                (4, 86400, 0.9685972, 6.3612275, 192.05057, 4.4859614, 545.0947, 17.139587, 2.493888),
                (1, 604800, 0.9401161, 1.7050927, 0.83849835, 9.087536, 5.5253725, 0.0061449953, 0.00016634438),
                (3, 60, 0.9418508, 2.0427895, 3.7767243, 8.9989605, 18.390144, 0.24970391, 0.001989663),
            ],
        ),
        (
            {23: 0.01, 25: 0.2},
            [
                (3, 0, 0.0, 3.9221, 3.13768, 3.5307243, 370.88272, 8.701794, 0.008084295),
                (2, 43200, 0.9620699, 5.55216, 28.596813, 6.1169777, 281.77652, 6.3121457, 2.2020695e-5),
                (4, 86400, 0.9495998, 8.712567, 87.917366, 4.4859614, 712.4518, 18.468872, 1.0169618),
                (1, 604800, 0.9371439, 2.1521988, 0.5259369, 9.0742655, 36.573135, 0.3015344, 9.557683e-16),
                (3, 60, 0.92603415, 2.8730521, 5.670181, 8.985824, 56.723843, 0.69997823, 2.5180661e-15),
            ],
        ),
    )
    # fmt: on
    @pytest.mark.parametrize(
        "overrides,history",
        custom_histories,
        ids=["growth-and-mix", "fast-exponent-cap"],
    )
    @pytest.mark.parametrize("retention", [0.7, 0.9, 0.97])
    def test_rust_custom_weights(self, overrides, history, retention):
        parameters = list(FSRS7_DEFAULT_PARAMETERS)
        for index, value in overrides.items():
            parameters[index] = value
        scheduler = Scheduler(parameters, retention, (), (), enable_fuzzing=False)
        rows = [
            (*state, s90, {0.7: s70, 0.9: s90, 0.97: s97}[retention])
            for *state, s70, s90, s97 in history
        ]
        self._check_rust_history(scheduler, rows)

    def test_rust_history(self):
        # fsrs-rs 9fb0392: next_states_with_elapsed_days, with the selected
        # memory carried forward. Columns: rating, seconds, pre-review R,
        # slow, fast, D, S90, raw interval at 85%. Rust uses f32.
        # fmt: off
        history = [
            (1, 0, 0.0, 0.1104, 0.08832, 6.1686, 3.8275626e-5, 0.00012021269),
            (4, 1, 0.94732344, 0.1754895, 1.2250855, 4.557968, 0.0012088841, 0.005727028),
            (3, 300, 0.86548394, 0.5487397, 22.120281, 4.5146885, 0.10093482, 0.45986193),
            (2, 43200, 0.84656245, 1.4178884, 92.99076, 6.6927185, 0.46821436, 1.4953657),
            (1, 86400, 0.86922085, 0.545651, 0.4365208, 9.223747, 0.00046705297, 0.0024731113),
            (1, 0, 0.99999, 0.2096807, 0.015195666, 9.825235, 5.506376e-6, 1.634103e-5),
            (3, 90, 0.69953465, 0.41459438, 2.6462805, 9.729283, 0.0019529574, 0.0073589394),
            (3, 172800, 0.59674126, 1.0497451, 27.473309, 9.634291, 0.053739328, 0.20879708),
            (4, 1209600, 0.6210138, 2.6446893, 86.04067, 9.392181, 0.45984194, 1.4810326),
            (1, 31536000, 0.54922175, 1.1888734, 0.95109874, 9.620097, 0.0029352135, 0.033121806),
        ]
        # fmt: on
        scheduler = Scheduler(
            FSRS7_DEFAULT_PARAMETERS, 0.85, (), (), enable_fuzzing=False
        )
        self._check_rust_history(scheduler, history)

    def _check_rust_history(self, scheduler, history):
        retention = scheduler.desired_retention
        assert Scheduler.from_json(scheduler.to_json()) == scheduler
        card = Card(card_id=1)
        now = self.start
        for grade, seconds, r, slow, fast, difficulty, s90, interval in history:
            now += timedelta(seconds=seconds)
            assert scheduler.get_card_retrievability(card, now) == pytest.approx(
                r, abs=1e-6
            )
            card, _ = scheduler.review_card(card, Rating(grade), now)
            assert card.model_version == 7
            assert (
                card.stability_internal,
                card.stability_fast,
                card.difficulty,
                card.stability,
            ) == pytest.approx((slow, fast, difficulty, s90), rel=1e-5)
            assert card._memory is not None and scheduler._fsrs7 is not None
            raw = Curve(scheduler._fsrs7, card._memory).interval(retention)
            # At 97% the flat fast curve amplifies Rust f32 rounding.
            assert raw == pytest.approx(
                interval, rel=3e-4 if retention == 0.97 else 1e-5, abs=0
            )
            expected = (
                max(1, int(interval * 86400))
                if interval < 1
                else round(interval) * 86400
            )
            assert (card.due - now).total_seconds() == pytest.approx(expected, abs=1)
            assert card == Card.from_json(card.to_json())

    def test_learning_ahead(self):
        scheduler = Scheduler(FSRS7_DEFAULT_PARAMETERS)
        card, _ = scheduler.review_card(Card(card_id=1), Rating.Again, self.start)
        assert card.due == self.start + timedelta(minutes=1)
        assert card.stability == pytest.approx(3.307 / 86400, rel=1e-4)
        now = self.start + timedelta(seconds=1)
        good, _ = scheduler.review_card(card, Rating.Good, now)
        easy, _ = scheduler.review_card(card, Rating.Easy, now)
        assert good.due == now + timedelta(minutes=10)
        assert easy.due == now + timedelta(seconds=104)
        assert easy.state == State.Learning and easy.step is None
        assert easy.stability_fast is not None and easy.stability_internal is not None
        assert easy.stability_fast > easy.stability_internal
        restored = Card.from_json(easy.to_json())
        assert restored == easy
        again, _ = scheduler.review_card(restored, Rating.Again, easy.due)
        assert again.step == 0 and again.due == easy.due + timedelta(minutes=1)
        assert card.step == 0

    @pytest.mark.parametrize("seconds", [0, 1, 43200, 86399, 86400, 172800])
    @pytest.mark.parametrize("state", [State.Learning, State.Relearning])
    def test_interval_boundary(self, monkeypatch, seconds, state):
        scheduler = Scheduler(
            FSRS7_DEFAULT_PARAMETERS, desired_retention=0.8, maximum_interval=1
        )
        card, _ = scheduler.review_card(Card(card_id=1), Rating.Again, self.start)
        card.state = state
        monkeypatch.setattr(
            Curve,
            "interval",
            lambda self, retention: seconds / 86400 if retention == 0.8 else 1.0,
        )
        reviewed, _ = scheduler.review_card(card, Rating.Easy, self.start)
        assert reviewed.step is None
        assert reviewed.state == (state if seconds < 86400 else State.Review)
        assert reviewed.due == self.start + timedelta(
            seconds=min(86400, max(seconds, 1))
        )

    @pytest.mark.parametrize("retention", [0.7, 0.9, 0.999, 0.9999])
    def test_replay(self, retention):
        scheduler = Scheduler(FSRS7_DEFAULT_PARAMETERS, retention, enable_fuzzing=False)
        card = Card(card_id=1)
        logs = []
        now = self.start
        for rating, delay in [
            (1, 0),
            (4, 1),
            (2, 0),
            (3, 90),
            (1, 86400),
            (3, 1),
            (4, 60),
        ]:
            now += timedelta(seconds=delay)
            card, log = scheduler.review_card(card, Rating(rating), now)
            logs.append(log)
            assert scheduler.reschedule_card(card, logs) == card
        with pytest.raises(ValueError):
            scheduler.review_card(card, Rating.Again, self.start)
        with pytest.raises(ValueError):
            scheduler.reschedule_card(Card(card_id=2), logs)

    def test_model_selection_and_migration(self):
        six, seven = Scheduler(), Scheduler(FSRS7_DEFAULT_PARAMETERS)
        assert six.model_version == 6 and six.parameters == FSRS6_DEFAULT_PARAMETERS
        assert seven.model_version == 7
        old, log = six.review_card(Card(card_id=1), Rating.Good, self.start)
        assert old.stability_internal == old.stability and old.stability_fast is None
        assert set(old.to_dict()) == {
            "card_id",
            "state",
            "step",
            "stability",
            "difficulty",
            "due",
            "last_review",
        }
        migrated = seven.migrate_card(Card.from_json(old.to_json()))
        assert (
            migrated.stability == old.stability
            and migrated.difficulty == old.difficulty
        )
        assert migrated.stability_internal is not None and old.stability is not None
        assert migrated.stability_fast == pytest.approx(
            0.8 * migrated.stability_internal
        )
        target = self.start + timedelta(days=old.stability)
        assert seven.get_card_retrievability(migrated, target) == pytest.approx(0.9)
        assert six.migrate_card(migrated) == old
        replayed = seven.reschedule_card(old, [log])
        assert replayed.stability == pytest.approx(4.77772, rel=1e-5)
        for scheduler, card in [(six, migrated), (seven, old)]:
            with pytest.raises(ValueError, match="migrate_card"):
                scheduler.get_card_retrievability(card)
            with pytest.raises(ValueError, match="migrate_card"):
                scheduler.review_card(card, Rating.Good)
        for key in [
            "stability_internal",
            "stability_fast",
            "model_version",
            "difficulty",
            "stability",
        ]:
            data = json.loads(migrated.to_json())
            data[key] = None
            with pytest.raises(ValueError):
                Card.from_json(json.dumps(data))

    def test_change_weights(self):
        old = Scheduler(FSRS7_DEFAULT_PARAMETERS)
        first, _ = old.review_card(Card(card_id=1), Rating.Again, self.start)
        card, _ = old.review_card(first, Rating.Easy, self.start + timedelta(seconds=1))
        params = list(FSRS7_DEFAULT_PARAMETERS)
        params[24] = 0.09
        new = Scheduler(params)
        migrated = new.migrate_card(card)
        assert card.stability is not None and migrated.last_review is not None
        assert migrated.stability == card.stability
        assert migrated.due == card.due
        assert migrated._memory is not None and card._memory is not None
        assert migrated._memory.fast / migrated._memory.slow == pytest.approx(
            card._memory.fast / card._memory.slow
        )
        when = migrated.last_review + timedelta(days=card.stability)
        assert new.get_card_retrievability(migrated, when) == pytest.approx(0.9)

    @pytest.mark.parametrize(
        "index,value", [(1, 0.01), (4, float("nan")), (25, 0.95), (33, 1)]
    )
    def test_parameters(self, index, value):
        params = list(FSRS7_DEFAULT_PARAMETERS)
        params[index] = value
        with pytest.raises(ValueError):
            Scheduler(params)

    def test_retention_limits(self):
        with pytest.raises(ValueError):
            Scheduler(FSRS7_DEFAULT_PARAMETERS, desired_retention=0)
        # Even at the model's upper time bound the target is unreachable.
        scheduler = Scheduler(
            FSRS7_DEFAULT_PARAMETERS, desired_retention=0.01, enable_fuzzing=False
        )
        card, _ = scheduler.review_card(Card(card_id=1), Rating.Easy, self.start)
        assert card.due == self.start + timedelta(days=36500)
        with pytest.raises(ValueError, match="UTC"):
            scheduler.get_card_retrievability(card, self.start.replace(tzinfo=None))

    def test_migration_limits(self):
        six, seven = Scheduler(), Scheduler(FSRS7_DEFAULT_PARAMETERS)
        new = Card(card_id=1)
        assert seven.migrate_card(new) == new
        with pytest.raises(ValueError, match="difficulty"):
            seven.migrate_card(Card(stability=1, card_id=1))
        with pytest.raises(ValueError, match="preserve S90"):
            seven.migrate_card(Card(stability=1e-20, difficulty=5, card_id=1))

        first, _ = seven.review_card(new, Rating.Again, self.start)
        easy, _ = seven.review_card(
            first, Rating.Easy, self.start + timedelta(seconds=1)
        )
        migrated = six.migrate_card(easy)
        assert migrated.state == State.Review and migrated.step is None
        assert migrated.due == easy.due and migrated.stability == easy.stability
        assert (
            six.get_card_retrievability(migrated, self.start + timedelta(days=2)) < 0.9
        )

    @pytest.mark.parametrize("invalid", [0, 5])
    def test_invalid_review(self, invalid):
        scheduler = Scheduler(FSRS7_DEFAULT_PARAMETERS)
        card = Card(card_id=1)
        with pytest.raises(ValueError, match="rating"):
            scheduler.review_card(card, invalid, self.start)
        card.state = invalid
        with pytest.raises(ValueError, match="card state"):
            scheduler.review_card(card, Rating.Good, self.start)
