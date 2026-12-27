from copy import deepcopy
from datetime import datetime, timedelta, timezone
from random import Random, shuffle

import numpy as np
import pandas as pd
import pytest
import torch

from fsrs.card import Card
from fsrs.memory_model import DEFAULT_PARAMETERS, LOWER_BOUNDS_PARAMETERS
from fsrs.optimizer import Optimizer, _clamp_parameters, _predict
from fsrs.review_log import Rating, ReviewLog
from fsrs.scheduler import Scheduler

test_optimal_parameters = [
    0.09330149726356787,
    2.2395,
    3.8484982314503444,
    11.7841,
    6.269495668591749,
    0.6721036710880022,
    3.688659925264474,
    2.006958341034864,
    0.007366977590160477,
    1.4334623309296022,
    0.7485471751524936,
    0.8124269960833921,
    0.342975736851414,
    1.0,
    1.0,
    1.619261768705842,
    0.6986579501080533,
    4.173615092848394,
    0.7817353134845332,
    0.3626176640120845,
    2.322982553860296,
    0.9881620916449337,
    1.0869,
    0.17136071760597163,
    0.9499996646647074,
    0.22962720472040607,
    0.8354182965941597,
    0.26138009881237334,
    0.7105083816708441,
    0.27805535698044603,
    0.5017851293820116,
    0.3906270555138234,
    0.3580361107313039,
    0.20361583823307083,
]


def get_revlogs() -> list[ReviewLog]:
    """
    reads a csv of prepared exported anki review logs
    and returns them as a list of ReviewLog objects
    """

    df = pd.read_csv("tests/review_logs_josh_1711744352250_to_1728234780857.csv")

    review_logs = []
    for index, row in df.iterrows():
        card_id = row["card_id"]
        rating = Rating(row["review_rating"])
        review_datetime = datetime.fromisoformat(row["review_time"])
        review_duration = row["review_duration"]

        review_log = ReviewLog(
            card_id=card_id,
            rating=rating,
            review_datetime=review_datetime,
            review_duration=review_duration,
        )

        review_logs.append(review_log)

    return review_logs


class TestOptimizer:
    def test_zero_revlogs(self):
        """
        if no review logs are provided, the optimal parameters should not change
        from the starting parameters
        """

        review_logs = []

        optimizer = Optimizer(review_logs)

        optimal_parameters = optimizer.compute_optimal_parameters()

        assert optimal_parameters == list(DEFAULT_PARAMETERS)

    def test_review_logs(self):
        """
        test the optimizer on a set of exported anki review logs
        """

        review_logs = get_revlogs()

        optimizer = Optimizer(review_logs)

        optimal_parameters = optimizer.compute_optimal_parameters()

        # the optimal paramaters are no longer equal to the starting parameters
        assert optimal_parameters != list(DEFAULT_PARAMETERS)

        # the output is expected and deterministic
        assert np.allclose(optimal_parameters, test_optimal_parameters)

        # the computed loss with the optimized parameters are less than that of the starting parameters
        starting_loss = optimizer._compute_batch_loss(parameters=DEFAULT_PARAMETERS)
        optimized_loss = optimizer._compute_batch_loss(parameters=optimal_parameters)
        assert optimized_loss < starting_loss

        # calling the same optimizer again will yield the same parameters
        optimal_parameters_again = optimizer.compute_optimal_parameters()
        assert optimal_parameters == optimal_parameters_again

        # initializing another optimizer will give the same results as the original optimizer
        optimizer_new = Optimizer(review_logs)
        optimal_parameters_new = optimizer_new.compute_optimal_parameters()
        assert optimal_parameters == optimal_parameters_new

    def test_few_review_logs(self):
        """
        if very few review logs are provided to the optimizer, return unchanged default parameters
        """

        review_logs = get_revlogs()

        # with fewer than 512 reviews to predict, the starting parameters are returned
        few_revlogs = review_logs[0:500]

        optimizer = Optimizer(few_revlogs)

        optimal_parameters = optimizer.compute_optimal_parameters()

        assert optimal_parameters == list(DEFAULT_PARAMETERS)

    def test_unordered_review_logs(self):
        """
        the order of the ReviewLog objects passed to the Optimizer doesn't matter
        as they're sorted within the object
        """

        review_logs = get_revlogs()

        reviewlogs_copy1 = deepcopy(review_logs)
        reviewlogs_copy2 = deepcopy(review_logs)

        # randomly shuffle the review logs
        shuffle(reviewlogs_copy1)
        shuffle(reviewlogs_copy2)

        optimizer1 = Optimizer(reviewlogs_copy1)
        optimizer2 = Optimizer(reviewlogs_copy2)

        optimal_parameters1 = optimizer1.compute_optimal_parameters()
        optimal_parameters2 = optimizer2.compute_optimal_parameters()

        assert optimal_parameters1 == optimal_parameters2

    def test_optimal_retention(self):
        review_logs = get_revlogs()

        optimizer = Optimizer(review_logs)

        expected_optimal_retention = 0.85

        optimal_retention_optimal_parameters = optimizer.compute_optimal_retention(
            parameters=test_optimal_parameters
        )

        # deterministic outcome
        assert optimal_retention_optimal_parameters == expected_optimal_retention

        # computing the optimal retention on a new optimizer with the same review logs and parameters will return
        # the same result
        optimizer_2 = Optimizer(review_logs)
        optimal_retention_optimal_parameters_2 = optimizer_2.compute_optimal_retention(
            parameters=test_optimal_parameters
        )
        assert (
            optimal_retention_optimal_parameters_2
            == optimal_retention_optimal_parameters
        )

        # computing the optimal retention with a different set of parameters can yield a different result
        parameters_2 = [0.01, 0.01, 0.01, 0.01, *DEFAULT_PARAMETERS[4:]]
        optimal_retention_parameters_2 = optimizer_2.compute_optimal_retention(
            parameters=parameters_2
        )
        assert optimal_retention_parameters_2 != optimal_retention_optimal_parameters

    def test_optimal_retention_zero_review_logs(self):
        # can't compute optimal retention with zero review logs
        zero_revlogs = []
        optimizer = Optimizer(zero_revlogs)
        with pytest.raises(ValueError):
            _ = optimizer.compute_optimal_retention(parameters=DEFAULT_PARAMETERS)

    def test_optimal_retention_few_review_logs(self):
        review_logs = get_revlogs()
        few_revlogs = review_logs[:100]

        optimizer = Optimizer(few_revlogs)
        with pytest.raises(ValueError):
            _ = optimizer.compute_optimal_retention(parameters=DEFAULT_PARAMETERS)

    def test_optimal_retention_no_review_duration(self):
        review_logs = get_revlogs()

        review_log_without_review_duration = ReviewLog(
            card_id=42,
            rating=2,
            review_datetime=datetime(2025, 1, 1, 0, 0, 0, 0, timezone.utc),
            review_duration=None,
        )

        review_logs.append(review_log_without_review_duration)

        optimizer = Optimizer(review_logs)
        with pytest.raises(ValueError):
            _ = optimizer.compute_optimal_retention(parameters=DEFAULT_PARAMETERS)

    def test_simulated_costs(self):
        review_logs = get_revlogs()

        optimizer = Optimizer(review_logs)

        probs_and_costs_dict = optimizer._compute_probs_and_costs()

        simulation_cost_0_75 = optimizer._simulate_cost(
            desired_retention=0.75,
            parameters=test_optimal_parameters,
            num_cards_simulate=1000,
            probs_and_costs_dict=probs_and_costs_dict,
        )

        assert round(simulation_cost_0_75) == 269182

        simulation_cost_0_85 = optimizer._simulate_cost(
            desired_retention=0.85,
            parameters=test_optimal_parameters,
            num_cards_simulate=1000,
            probs_and_costs_dict=probs_and_costs_dict,
        )

        assert round(simulation_cost_0_85) == 229566

        simulation_cost_0_95 = optimizer._simulate_cost(
            desired_retention=0.95,
            parameters=test_optimal_parameters,
            num_cards_simulate=1000,
            probs_and_costs_dict=probs_and_costs_dict,
        )

        assert round(simulation_cost_0_95) == 299842

        # holds true for these specific revlogs
        assert simulation_cost_0_85 <= simulation_cost_0_75
        assert simulation_cost_0_85 <= simulation_cost_0_95

    def test_optimize_review_logs_with_difficulty_1_cards(self):
        """
        Create hypothetical review logs where cards have
        their difficulty values driven down to 1.0 after repeated easy ratings.
        """

        scheduler = Scheduler()
        review_logs = []
        for _ in range(100):
            card = Card()
            for day in range(100):
                card, review_log = scheduler.review_card(
                    card=card,
                    rating=Rating.Easy,
                    review_datetime=datetime(2022, 11, 29, 12, 30, 0, 0, timezone.utc)
                    + timedelta(days=day),
                )
                review_logs.append(review_log)

            assert card.difficulty == 1.0

        optimizer = Optimizer(review_logs)
        _ = optimizer.compute_optimal_parameters()  # this should not raise an exception

    def test_predictions_match_scheduler(self):
        """
        the optimizer's batched memory model is the same as the scheduler's
        """

        rng = Random(42)
        parameters = [
            max(value * rng.uniform(0.97, 1.0), lower_bound)
            for value, lower_bound in zip(DEFAULT_PARAMETERS, LOWER_BOUNDS_PARAMETERS)
        ]
        scheduler = Scheduler(parameters=parameters)

        num_cards, num_reviews = 50, 20
        elapsed_days = torch.zeros((num_reviews, num_cards), dtype=torch.float64)
        ratings = torch.zeros((num_reviews, num_cards), dtype=torch.int64)
        expected = torch.ones((num_reviews, num_cards), dtype=torch.float64)

        for column in range(num_cards):
            card = Card()
            review_datetime = datetime(2026, 1, 1, tzinfo=timezone.utc)
            for row in range(num_reviews):
                rating = rng.choice(list(Rating))
                if row > 0:
                    elapsed = timedelta(days=10 ** rng.uniform(-4, 2.5))
                    review_datetime += elapsed
                    elapsed_days[row, column] = elapsed / timedelta(days=1)
                    expected[row, column] = scheduler.get_card_retrievability(
                        card, review_datetime
                    )
                ratings[row, column] = int(rating)
                card, _ = scheduler.review_card(card, rating, review_datetime)

        predictions = _predict(
            torch.tensor(parameters, dtype=torch.float64), elapsed_days, ratings
        )
        assert torch.allclose(predictions, expected, rtol=1e-9, atol=0)

    def test_only_first_reviews(self):
        """
        first reviews have nothing to predict, so the parameters should not change
        """

        review_logs = [
            ReviewLog(
                card_id=card_id,
                rating=Rating.Good,
                review_datetime=datetime(2026, 1, 1, tzinfo=timezone.utc),
                review_duration=None,
            )
            for card_id in range(600)
        ]

        optimal_parameters = Optimizer(review_logs).compute_optimal_parameters()

        assert optimal_parameters == list(DEFAULT_PARAMETERS)

    def test_batches(self):
        """
        each review except first ones is in one batch, up to 1024 reviews per card
        """

        review_logs = [
            ReviewLog(
                card_id=card_id,
                rating=Rating.Good,
                review_datetime=datetime(2026, 1, 1, tzinfo=timezone.utc)
                + timedelta(days=day),
                review_duration=None,
            )
            for card_id, num_reviews in enumerate([1, 2, 3, 100, 1500])
            for day in range(num_reviews)
        ]

        batches = Optimizer(review_logs)._batches(recency_weights=False)

        num_predictions = sum(batch.weights.sum().item() for batch in batches)
        assert num_predictions == 1 + 2 + 99 + 1023

    def test_clamp_parameters(self):
        """
        whatever the optimization step, the Scheduler accepts the parameters
        """

        rng = Random(42)

        for _ in range(100):
            parameters = [value + rng.uniform(-10, 10) for value in DEFAULT_PARAMETERS]
            clamped = _clamp_parameters(
                torch.tensor(parameters, dtype=torch.float64)
            ).tolist()

            Scheduler(parameters=clamped)  # this should not raise an exception
            assert clamped[:4] == sorted(clamped[:4])
            assert clamped[25] <= clamped[26]
