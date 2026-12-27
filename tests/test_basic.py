import json
import random
import re
import sys
from copy import deepcopy
from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from fsrs.card import Card, State
from fsrs.memory_model import DEFAULT_PARAMETERS, STABILITY_MIN, from_fsrs6
from fsrs.review_log import Rating, ReviewLog
from fsrs.scheduler import Scheduler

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

        assert ivl_history == [0, 10, 43, 143, 445, 1331, 0, 0, 0, 2, 3, 6, 9]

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

        assert card.stability == pytest.approx(25.98572, abs=1e-4)
        assert card.difficulty == pytest.approx(5.877549, abs=1e-4)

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

        assert ivl_history == [0, 10, 43, 143, 445, 1331, 0, 0, 0, 2, 3, 6, 9]

        # initialize another scheduler and verify parameters are properly set
        parameters2 = (0.2, 2.5, *DEFAULT_PARAMETERS[2:])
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
        # longer than the relearning step
        assert card.due - prev_due > timedelta(minutes=10)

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

        assert interval.days == 40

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

        assert interval.days == 39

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
        assert card.due > card.last_review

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

        assert card.due > card.last_review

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

        assert card.stability >= previous_stability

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
            value * 0.95 if 4 <= i <= 12 else value
            for i, value in enumerate(DEFAULT_PARAMETERS)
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


START = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)

# computed with fsrs-rs 7.0.0 and its default parameters:
# (rating, days since the last review), (stability, stability_fast, difficulty,
# interval at 90% retention, retrievability after 1.5 days)
# fmt: off
REFERENCE_HISTORIES = [
    [
        ((3, 0), (3.9221, 3.13768, 3.53072, 4.77772, 0.930565)),
        ((3, 1), (8.21439, 135.77, 3.49772, 18.0046, 0.966859)),
        ((3, 3), (14.4099, 373.49, 3.46504, 38.1385, 0.980081)),
        ((1, 8), (3.02819, 0.910617, 9.01999, 0.0681383, 0.829249)),
        ((3, 0.01), (4.12603, 10.838, 8.9321, 0.584698, 0.870217)),
        ((3, 21), (10.2264, 84.9782, 8.84507, 4.36657, 0.934555)),
    ],
    [
        ((1, 0), (0.1104, 0.08832, 6.1686, 3.82756e-05, 0.506792)),
        ((1, 0.99791664), (0.0670645, 0.0165659, 8.04791, 3.97447e-06, 0.381156)),
        ((3, 0.0013888889), (0.283593, 7.14395, 7.96973, 0.0053469, 0.630967)),
        ((3, 0.0020833334), (0.413744, 11.6982, 7.89233, 0.012906, 0.681205)),
        ((2, 0.5), (0.979525, 44.865, 8.66905, 0.0949155, 0.770909)),
        ((4, 2.75), (2.60984, 119.596, 8.0458, 0.805853, 0.874095)),
    ],
    [
        ((4, 0), (11.7841, 9.42728, 1.0, 53.8694, 0.976629)),
        ((2, 0.001), (12.2295, 13.9513, 4.63619, 19.3677, 0.962916)),
        ((1, 0.25), (2.65884, 0.348517, 9.25937, 0.0139713, 0.807543)),
        ((3, 0), (2.65894, 0.348517, 9.16908, 0.0152433, 0.809487)),
        ((4, 1.5), (5.02867, 25.8262, 8.74326, 1.18408, 0.892111)),
        ((2, 2.75), (7.37282, 65.0005, 9.16695, 2.29732, 0.914599)),
        ((1, 100.5), (2.31633, 0.894785, 9.61569, 0.0149039, 0.791698)),
    ],
]
# fmt: on

# written by version 6.3.4 of this package: cards with their review logs
# fmt: off
FSRS6_SCHEDULER = '{"parameters": [0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796, 1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542], "desired_retention": 0.9, "learning_steps": [60, 600], "relearning_steps": [600], "maximum_interval": 36500, "enable_fuzzing": false}'
FSRS6_CARDS = [
    (
        '{"card_id": 1, "state": 1, "step": 0, "stability": null, "difficulty": null, "due": "2026-12-27T18:23:52.442788+00:00", "last_review": null}',
        [
        ],
    ),
    (
        '{"card_id": 2, "state": 1, "step": 1, "stability": 2.3065, "difficulty": 2.118103970459016, "due": "2026-01-01T12:10:00+00:00", "last_review": "2026-01-01T12:00:00+00:00"}',
        [
            '{"card_id": 2, "rating": 3, "review_datetime": "2026-01-01T12:00:00+00:00", "review_duration": null}',
        ],
    ),
    (
        '{"card_id": 3, "state": 2, "step": null, "stability": 2.3065, "difficulty": 2.111214235785395, "due": "2026-01-03T12:10:00+00:00", "last_review": "2026-01-01T12:10:00+00:00"}',
        [
            '{"card_id": 3, "rating": 3, "review_datetime": "2026-01-01T12:00:00+00:00", "review_duration": null}',
            '{"card_id": 3, "rating": 3, "review_datetime": "2026-01-01T12:10:00+00:00", "review_duration": null}',
        ],
    ),
    (
        '{"card_id": 4, "state": 3, "step": 0, "stability": 0.6077016626638644, "difficulty": 7.392238132342694, "due": "2026-01-03T12:20:00+00:00", "last_review": "2026-01-03T12:10:00+00:00"}',
        [
            '{"card_id": 4, "rating": 3, "review_datetime": "2026-01-01T12:00:00+00:00", "review_duration": null}',
            '{"card_id": 4, "rating": 3, "review_datetime": "2026-01-01T12:10:00+00:00", "review_duration": null}',
            '{"card_id": 4, "rating": 1, "review_datetime": "2026-01-03T12:10:00+00:00", "review_duration": null}',
        ],
    ),
    (
        '{"card_id": 5, "state": 2, "step": null, "stability": 153.00006571733257, "difficulty": 1.0, "due": "2026-07-20T12:00:00+00:00", "last_review": "2026-02-17T12:00:00+00:00"}',
        [
            '{"card_id": 5, "rating": 4, "review_datetime": "2026-01-01T12:00:00+00:00", "review_duration": null}',
            '{"card_id": 5, "rating": 3, "review_datetime": "2026-01-09T12:00:00+00:00", "review_duration": null}',
            '{"card_id": 5, "rating": 3, "review_datetime": "2026-02-17T12:00:00+00:00", "review_duration": null}',
        ],
    ),
]
# fmt: on


def scheduler_without_steps(**kwargs) -> Scheduler:
    return Scheduler(
        **{
            "learning_steps": (),
            "relearning_steps": (),
            "enable_fuzzing": False,
            **kwargs,
        }
    )


class TestMemoryModel:
    @pytest.mark.parametrize("history", REFERENCE_HISTORIES)
    def test_matches_reference_implementation(self, history):
        scheduler = scheduler_without_steps()
        card, now = Card(), START

        for (rating, days), expected in history:
            now += timedelta(days=days)
            card, _ = scheduler.review_card(card, Rating(rating), now)
            stability, stability_fast, difficulty, interval, retrievability = expected

            assert card.stability == pytest.approx(stability, rel=1e-4)
            assert card.stability_fast == pytest.approx(stability_fast, rel=1e-4)
            assert card.difficulty == pytest.approx(difficulty, rel=1e-4)
            assert scheduler.get_card_retrievability(
                card, now + timedelta(days=1.5)
            ) == pytest.approx(retrievability, rel=1e-4)

            # shorter than a day: to the second, at least one; otherwise whole days
            if interval < 1:
                expected_seconds = max(round(interval * 86400), 1)
                assert (card.due - now).total_seconds() == pytest.approx(
                    expected_seconds, abs=1, rel=1e-3
                )
            else:
                assert card.due - now == timedelta(days=round(interval))

    def test_parameters_out_of_bounds(self):
        parameters = list(DEFAULT_PARAMETERS)
        parameters[25] = 0.9
        with pytest.raises(ValueError, match=r"parameters\[25\]"):
            Scheduler(parameters=parameters)

    @pytest.mark.parametrize("desired_retention", [0.7, 0.8, 0.9])
    def test_card_is_due_at_desired_retention(self, desired_retention):
        scheduler = scheduler_without_steps(desired_retention=desired_retention)
        card, _ = scheduler.review_card(Card(), Rating.Hard, START)

        half_a_day = timedelta(days=0.5)  # intervals are rounded to whole days
        assert (
            scheduler.get_card_retrievability(card, card.due + half_a_day)
            <= desired_retention
            <= scheduler.get_card_retrievability(card, card.due - half_a_day)
        )

    def test_retrievability_changes_within_a_day(self):
        scheduler = scheduler_without_steps()
        assert scheduler.get_card_retrievability(Card()) == 0

        card, _ = scheduler.review_card(Card(), Rating.Good, START)
        retrievabilities = [
            scheduler.get_card_retrievability(card, START + timedelta(hours=hours))
            for hours in range(24)
        ]
        assert retrievabilities == sorted(set(retrievabilities), reverse=True)

    def test_learning_steps(self):
        scheduler = Scheduler(enable_fuzzing=False)

        card, _ = scheduler.review_card(Card(), Rating.Good, START)
        assert card.state == State.Learning
        assert card.due - START == timedelta(minutes=10)

        card, _ = scheduler.review_card(card, Rating.Good, card.due)
        assert card.state == State.Review

        card, _ = scheduler.review_card(card, Rating.Again, card.due)
        assert card.state == State.Relearning

    def test_maximum_interval(self):
        scheduler = scheduler_without_steps(maximum_interval=10)
        card, _ = scheduler.review_card(Card(), Rating.Easy, START)
        assert card.due - START == timedelta(days=10)

    def test_extreme_histories_stay_finite(self):
        scheduler = scheduler_without_steps()
        for rating in Rating:
            card, now = Card(), START
            for days in [0, 0, 1e-5, 3000] * 25:
                now += timedelta(days=days)
                card, _ = scheduler.review_card(card, rating, now)
                assert 0 < card.stability <= 36500
                assert 0 < card.stability_fast <= 36500
                assert 1 <= card.difficulty <= 10
                assert now < card.due <= now + timedelta(days=36500)

    def test_serialization(self):
        scheduler = scheduler_without_steps()
        assert Scheduler.from_json(scheduler.to_json()) == scheduler

        card, _ = scheduler.review_card(Card(), Rating.Good, START)
        assert card.stability_fast is not None
        assert Card.from_json(card.to_json()) == card

        # cards serialized by earlier versions of this package
        card_dict = Card().to_dict()
        del card_dict["stability_fast"]
        assert Card.from_dict(card_dict).stability_fast is None

    def test_fsrs6_scheduler(self):
        with pytest.raises(ValueError, match="FSRS-6"):
            Scheduler.from_json(FSRS6_SCHEDULER)

    @pytest.mark.parametrize("card_json, review_logs_json", FSRS6_CARDS)
    def test_fsrs6_card(self, card_json, review_logs_json):
        scheduler = scheduler_without_steps()
        card = Card.from_json(card_json)
        assert card.stability_fast is None

        # without the review logs, the memory state is estimated
        if card.stability is not None:
            assert scheduler.get_card_retrievability(
                card, card.last_review + timedelta(days=card.stability)
            ) == pytest.approx(0.9, abs=1e-6)
        reviewed, _ = scheduler.review_card(card, Rating.Good, card.due)
        assert reviewed.stability_fast is not None
        assert Card.from_json(reviewed.to_json()) == reviewed

        # with them, the card is as if it had always been scheduled with FSRS-7
        review_logs = [ReviewLog.from_json(log) for log in review_logs_json]
        expected = Card(card_id=card.card_id, due=card.due)
        for review_log in review_logs:
            expected, _ = scheduler.review_card(
                expected, review_log.rating, review_log.review_datetime
            )
        assert scheduler.reschedule_card(card, review_logs) == expected

    @pytest.mark.parametrize(
        "stability, expected",  # computed with fsrs-rs
        [(0.5, 2.002106), (20, 13.70686), (150, 69.55083)],
    )
    def test_fsrs6_memory_state(self, stability, expected):
        state = from_fsrs6(DEFAULT_PARAMETERS, stability, 5)
        assert state.stability == pytest.approx(expected, rel=1e-4)
        assert state.stability_fast == pytest.approx(0.8 * expected, rel=1e-4)
        assert state.difficulty == 5

    def test_review_before_last_review(self):
        scheduler = scheduler_without_steps()
        card, _ = scheduler.review_card(Card(), Rating.Good, START)

        earlier, _ = scheduler.review_card(card, Rating.Good, START - timedelta(days=3))
        same_time, _ = scheduler.review_card(card, Rating.Good, START)
        assert earlier.stability == same_time.stability
        assert earlier.difficulty == same_time.difficulty
