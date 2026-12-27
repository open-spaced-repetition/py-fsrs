"""
fsrs.optimizer
---------

This module defines the optional Optimizer class.
"""

import math
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from random import Random
from statistics import mean

from fsrs.card import Card
from fsrs.memory_model import (
    DEFAULT_PARAMETERS,
    DIFFICULTY_MAX,
    DIFFICULTY_MIN,
    FAST_STABILITY_RATIO,
    LOWER_BOUNDS_PARAMETERS,
    STABILITY_MAX,
    STABILITY_MIN,
    UPPER_BOUNDS_PARAMETERS,
)
from fsrs.review_log import Rating, ReviewLog
from fsrs.scheduler import Scheduler

try:
    import pandas as pd
    import torch
    from torch import Tensor
    from tqdm import tqdm

    # The training recipe is the one of fsrs-rs, the reference implementation: NAdam with a cosine learning rate and
    # a pull towards the default parameters, over a fixed number of steps

    # hyper parameters
    num_epochs = 9  # at most, for collections with few batches
    max_steps = 400
    mini_batch_size = 192  # predictions per step
    learning_rate = 2.4e-2
    beta_1 = 0.7
    beta_2 = 0.98
    weight_decay = 8e-4
    max_seq_len = (
        1024  # up to the first 1024 reviews of each card are used for optimization
    )
    min_predictions = 512  # with fewer, the default parameters are returned

    # how much each parameter varies between users: the less it does, the stronger the pull to its default value
    # fmt: off
    PARAMETERS_STDDEV = (
        9999.0, 9999.0, 9999.0, 9999.0,
        0.523, 0.2528, 0.4329,
        0.2966, 0.2139, 0.2889, 0.1862, 0.175, 0.3812, 0.3013, 0.9104,
        0.3234, 0.2448, 0.3273, 0.1842, 0.1735, 0.4608, 0.311, 0.864,
        0.0418, 0.2596, 0.0798, 0.0682, 0.1282, 0.1397, 0.1407, 0.1489, 0.2, 0.15, 0.15,
    )
    # fmt: on

    def _tensor(values) -> Tensor:
        return torch.tensor(values, dtype=torch.float64)

    def _next_stability(
        w: tuple[Tensor, ...],
        *,
        stability: Tensor,
        retrievability: Tensor,
        growth: Tensor,
        again: Tensor,
    ) -> Tensor:
        """
        Computes the next stabilities from the 8 parameters w of one of the two stabilities.
        """

        forgetting = 1 - retrievability
        forget_stability = torch.minimum(
            stability,
            w[3] * ((stability + 1) ** w[4] - 1) * torch.exp(forgetting * w[5]),
        )
        recall_stability = stability * (
            1 + growth * stability ** -w[1] * torch.expm1(forgetting * w[2])
        )

        return torch.where(
            again, forget_stability, torch.maximum(forget_stability, recall_stability)
        )

    def _predict(parameters: Tensor, elapsed_days: Tensor, ratings: Tensor) -> Tensor:
        """
        Predicts the retrievability of each card at each of its reviews.

        This is the memory model of fsrs.memory_model for many cards at once.

        Args:
            parameters: The parameters.
            elapsed_days: The days since the previous review, with shape (reviews, cards).
            ratings: The ratings, with the same shape.

        Returns:
            Tensor: The retrievabilities, with the same shape. The first review of a card has nothing to predict: 1.
        """

        w = parameters.unbind()

        # everything that doesn't depend on the memory states is computed once, for all reviews
        again, hard, easy = (
            ratings == rating for rating in (Rating.Again, Rating.Hard, Rating.Easy)
        )
        slow_growth, fast_growth = (
            torch.exp(w[start] - 1.5)
            * torch.where(hard, w[start + 6], 1.0)
            * torch.where(easy, w[start + 7], 1.0)
            for start in (7, 15)
        )
        difficulty_change = -w[6] * (ratings - 3) / 9
        easy_difficulty = w[4] - torch.exp(w[5] * 3) + 1
        slow_decay = -w[24].clamp(0.01, 0.95)
        slow_factor = w[26] ** (1 / slow_decay) - 1
        log_fast_base = torch.log(w[25])

        stability = parameters[ratings[0] - 1]
        stability_fast = (FAST_STABILITY_RATIO * stability).clamp(
            STABILITY_MIN, STABILITY_MAX
        )
        stability = stability.clamp(STABILITY_MIN, STABILITY_MAX)
        difficulty = (w[4] - torch.exp(w[5] * (ratings[0] - 1)) + 1).clamp(
            DIFFICULTY_MIN, DIFFICULTY_MAX
        )

        predictions = [torch.ones_like(elapsed_days[0])]

        for i in range(1, len(ratings)):
            # the forgetting curve
            fast_decay = -(w[23] * stability_fast ** (w[33] - 0.3)).clamp(0.01, 0.95)
            fast_factor = torch.expm1((log_fast_base / fast_decay).clamp(max=60.0))
            fast = (1 + fast_factor * elapsed_days[i] / stability_fast) ** fast_decay

            factor = slow_factor * torch.exp((difficulty - 5) * (w[32] - 0.3))
            slow = (1 + factor * elapsed_days[i] / stability) ** slow_decay

            fast_weight = w[27] * stability_fast ** -w[29]
            slow_weight = (
                w[28] * stability ** w[30] * torch.exp((difficulty - 5) * (w[31] - 0.5))
            )
            retrievability = (fast_weight * fast + slow_weight * slow) / (
                fast_weight + slow_weight
            ) * (1 - 2e-5) + 1e-5
            predictions.append(retrievability)

            # the next memory states
            stability = _next_stability(
                w[7:15],
                stability=stability,
                retrievability=retrievability,
                growth=slow_growth[i] * (11 - difficulty),
                again=again[i],
            ).clamp(STABILITY_MIN, STABILITY_MAX)

            stability_fast = _next_stability(
                w[15:23],
                stability=stability_fast,
                retrievability=fast,
                growth=fast_growth[i] * (11 - difficulty),
                again=again[i],
            )
            stability_fast = torch.where(
                again[i],
                torch.minimum(stability_fast, FAST_STABILITY_RATIO * stability),
                stability_fast,
            ).clamp(STABILITY_MIN, STABILITY_MAX)

            change = torch.where(
                again[i],
                difficulty_change[i] * (retrievability + 0.1),
                difficulty_change[i],
            )
            difficulty = (
                0.01 * easy_difficulty
                + 0.99 * (difficulty + (10 - difficulty) * change)
            ).clamp(DIFFICULTY_MIN, DIFFICULTY_MAX)

        return torch.stack(predictions)

    @dataclass
    class _Batch:
        """
        The review histories of some cards, padded to the same length. All tensors have the shape (reviews, cards).
        """

        elapsed_days: Tensor
        ratings: Tensor
        recalled: Tensor
        weights: Tensor  # 0 for first reviews and padding, which are not predicted

        def loss(self, parameters: Tensor) -> Tensor:
            """
            Computes the weighted sum of the binary cross-entropies.
            """

            predictions = _predict(parameters, self.elapsed_days, self.ratings)
            losses = torch.where(
                self.recalled,
                -torch.log(predictions),
                -torch.log((1 - predictions).clamp(min=1e-12)),
            )

            return (losses * self.weights).sum()

    def _clamp_parameters(params: Tensor) -> Tensor:
        params = params.clamp(
            _tensor(LOWER_BOUNDS_PARAMETERS), _tensor(UPPER_BOUNDS_PARAMETERS)
        )
        # a better first rating never means a lower initial stability
        params[:4] = params[:4].cummax(dim=0).values
        params[26] = torch.maximum(params[26], params[25])

        return params

    class Optimizer:
        """
        The FSRS optimizer.

        Enables the optimization of FSRS scheduler parameters from existing review logs for more accurate interval calculations.

        Attributes:
            review_logs: A collection of previous ReviewLog objects from a user.
            _revlogs_train: The collection of review logs, sorted and formatted for optimization.
        """

        review_logs: tuple[ReviewLog, ...]
        _revlogs_train: dict

        def __init__(
            self, review_logs: tuple[ReviewLog, ...] | list[ReviewLog]
        ) -> None:
            """
            Initializes the Optimizer with a set of ReviewLogs. Also formats a copy of the review logs for optimization.

            Note that the ReviewLogs provided by the user don't need to be in order.
            """

            def _format_revlogs() -> dict:
                """
                Sorts and converts the tuple of ReviewLog objects to a dictionary format for optimizing
                """

                revlogs_train = {}
                for review_log in self.review_logs:
                    # pull data out of current ReviewLog object
                    card_id = review_log.card_id
                    rating = review_log.rating
                    review_datetime = review_log.review_datetime
                    review_duration = review_log.review_duration

                    # if the card was rated Again, it was not recalled
                    recall = 0 if rating == Rating.Again else 1

                    # as a ML problem, [x, y] = [ [review_datetime, rating, review_duration], recall ]
                    datum = [[review_datetime, rating, review_duration], recall]

                    if card_id not in revlogs_train:
                        revlogs_train[card_id] = []

                    revlogs_train[card_id].append(datum)
                    revlogs_train[card_id] = sorted(
                        revlogs_train[card_id], key=lambda x: x[0][0]
                    )  # keep reviews sorted

                # sort the dictionary in order of when each card history starts
                revlogs_train = dict(sorted(revlogs_train.items()))

                return revlogs_train

            self.review_logs = deepcopy(tuple(review_logs))

            # format the ReviewLog data for optimization
            self._revlogs_train = _format_revlogs()

        def _batches(self, *, recency_weights: bool) -> list[_Batch]:
            """
            Groups the cards into batches of similar history length with about mini_batch_size predictions each.
            """

            histories = [
                history[:max_seq_len]
                for history in self._revlogs_train.values()
                if len(history) > 1
            ]

            # every review except a card's first is predicted, in the order of review time
            reviews = sorted(
                (history[i][0][0], card_index, i)
                for card_index, history in enumerate(histories)
                for i in range(1, len(history))
            )
            # recent reviews say more about the user's memory today
            weights = {
                (card_index, i): (
                    0.0667 + 0.9333 * (position / len(reviews)) ** 11.25
                    if recency_weights
                    else 1.0
                )
                for position, (_, card_index, i) in enumerate(reviews)
            }

            groups: list[list[int]] = []
            predictions = 0
            for card_index in sorted(
                range(len(histories)), key=lambda index: len(histories[index])
            ):
                card_predictions = len(histories[card_index]) - 1
                if not groups or predictions + card_predictions > mini_batch_size:
                    groups.append([])
                    predictions = 0
                groups[-1].append(card_index)
                predictions += card_predictions

            batches = []
            for group in groups:
                shape = (max(len(histories[index]) for index in group), len(group))
                elapsed_days = torch.zeros(shape, dtype=torch.float64)
                ratings = torch.full(shape, int(Rating.Good))
                batch_weights = torch.zeros(shape, dtype=torch.float64)

                for column, card_index in enumerate(group):
                    history = histories[card_index]
                    dates = [review[0][0] for review in history]
                    length = len(history)

                    ratings[:length, column] = torch.tensor(
                        [int(review[0][1]) for review in history]
                    )
                    elapsed_days[1:length, column] = _tensor(
                        [
                            (date - previous) / timedelta(days=1)
                            for previous, date in pairwise(dates)
                        ]
                    )
                    batch_weights[1:length, column] = _tensor(
                        [weights[card_index, i] for i in range(1, length)]
                    )

                batches.append(
                    _Batch(
                        elapsed_days=elapsed_days,
                        ratings=ratings,
                        recalled=ratings != Rating.Again,
                        weights=batch_weights,
                    )
                )

            return batches

        def _compute_batch_loss(
            self, *, parameters: tuple[float, ...] | list[float]
        ) -> float:
            """
            Computes the current average loss over all review logs, without recency weights.
            """

            batches = self._batches(recency_weights=False)

            with torch.no_grad():
                loss = sum(batch.loss(_tensor(parameters)).item() for batch in batches)

            return loss / sum(batch.weights.sum().item() for batch in batches)

        def compute_optimal_parameters(self, verbose: bool = False) -> list[float]:
            """
            Computes a set of optimized parameters for the FSRS scheduler and returns it as a list of floats.

            High level explanation of optimization:
            ---------------------------------------
            FSRS is a many-to-many sequence model where the "State" at each step is the memory state of a card at a given point in time,
            the input is the time of the review and the output is the predicted retrievability of the card at the time of review.

            Each card's review history can be thought of as a sequence, each review as a step and each collection of card review histories
            as a batch.

            The loss is computed by comparing the predicted retrievability of the card at each step with whether the card was actually
            sucessfully recalled or not (0/1). Same-day reviews count too and recent reviews count more.

            The memory states are updated using the current parameters as well as the rating given to that card by the user.
            The parameters are what is being optimized. They are pulled towards the default parameters, so that they only move as far
            as the review logs justify.
            """

            batches = self._batches(recency_weights=True)
            num_predictions = sum(
                int((batch.weights > 0).sum().item()) for batch in batches
            )

            if num_predictions < min_predictions:
                return list(DEFAULT_PARAMETERS)

            # set local random seed for reproducibility
            rng = Random(42)

            initial_params = _tensor(DEFAULT_PARAMETERS)
            params = initial_params.clone()
            anchor = weight_decay / _tensor(PARAMETERS_STDDEV) ** 2
            momentum = torch.zeros_like(params)
            variance = torch.zeros_like(params)

            num_steps = min(max_steps, len(batches) * num_epochs)
            order: list[int] = []

            for step in tqdm(
                range(1, num_steps + 1),
                desc="Optimizing",
                unit="step",
                disable=(not verbose),
            ):
                # go through the batches in a new random order in each epoch
                if not order:
                    order = list(range(len(batches)))
                    rng.shuffle(order)

                params.requires_grad_(True)
                (gradient,) = torch.autograd.grad(
                    batches[order.pop()].loss(params), params
                )
                params = params.detach()

                # cosine annealing
                step_size = (
                    learning_rate * (1 + math.cos(math.pi * (step - 1) / num_steps)) / 2
                )

                # NAdam, with a decoupled pull towards the default parameters
                momentum = beta_1 * momentum + (1 - beta_1) * gradient
                variance = beta_2 * variance + (1 - beta_2) * gradient**2
                direction = beta_1 * momentum / (1 - beta_1 ** (step + 1)) + (
                    1 - beta_1
                ) * gradient / (1 - beta_1**step)
                scale = torch.sqrt(variance / (1 - beta_2**step)) + 1e-8

                params = _clamp_parameters(
                    params
                    - step_size * direction / scale
                    - step_size * anchor * (params - initial_params)
                )

            return params.tolist()

        def _compute_probs_and_costs(self) -> dict[str, float]:
            review_log_df = pd.DataFrame(
                vars(review_log) for review_log in self.review_logs
            )

            review_log_df = review_log_df.sort_values(
                by=["card_id", "review_datetime"], ascending=[True, True]
            ).reset_index(drop=True)

            # dictionary to return
            probs_and_costs_dict = {}

            # compute the probabilities and costs of the first rating
            first_reviews_df = review_log_df.loc[
                ~review_log_df["card_id"].duplicated(keep="first")
            ].reset_index(drop=True)

            first_again_reviews_df = first_reviews_df.loc[
                first_reviews_df["rating"] == Rating.Again
            ]
            first_hard_reviews_df = first_reviews_df.loc[
                first_reviews_df["rating"] == Rating.Hard
            ]
            first_good_reviews_df = first_reviews_df.loc[
                first_reviews_df["rating"] == Rating.Good
            ]
            first_easy_reviews_df = first_reviews_df.loc[
                first_reviews_df["rating"] == Rating.Easy
            ]

            # compute the probability of the user clicking again/hard/good/easy given it's their first review
            num_first_again = len(first_again_reviews_df)
            num_first_hard = len(first_hard_reviews_df)
            num_first_good = len(first_good_reviews_df)
            num_first_easy = len(first_easy_reviews_df)

            num_first_review = (
                num_first_again + num_first_hard + num_first_good + num_first_easy
            )

            prob_first_again = num_first_again / num_first_review
            prob_first_hard = num_first_hard / num_first_review
            prob_first_good = num_first_good / num_first_review
            prob_first_easy = num_first_easy / num_first_review

            probs_and_costs_dict["prob_first_again"] = prob_first_again
            probs_and_costs_dict["prob_first_hard"] = prob_first_hard
            probs_and_costs_dict["prob_first_good"] = prob_first_good
            probs_and_costs_dict["prob_first_easy"] = prob_first_easy

            # compute the cost of the user clicking again/hard/good/easy on their first review
            first_again_review_durations = list(
                first_again_reviews_df["review_duration"]
            )
            first_hard_review_durations = list(first_hard_reviews_df["review_duration"])
            first_good_review_durations = list(first_good_reviews_df["review_duration"])
            first_easy_review_durations = list(first_easy_reviews_df["review_duration"])

            avg_first_again_review_duration = (
                mean(first_again_review_durations)
                if first_again_review_durations
                else 0
            )
            avg_first_hard_review_duration = (
                mean(first_hard_review_durations) if first_hard_review_durations else 0
            )
            avg_first_good_review_duration = (
                mean(first_good_review_durations) if first_good_review_durations else 0
            )
            avg_first_easy_review_duration = (
                mean(first_easy_review_durations) if first_easy_review_durations else 0
            )

            probs_and_costs_dict["avg_first_again_review_duration"] = (
                avg_first_again_review_duration
            )
            probs_and_costs_dict["avg_first_hard_review_duration"] = (
                avg_first_hard_review_duration
            )
            probs_and_costs_dict["avg_first_good_review_duration"] = (
                avg_first_good_review_duration
            )
            probs_and_costs_dict["avg_first_easy_review_duration"] = (
                avg_first_easy_review_duration
            )

            # compute the probabilities and costs of non-first ratings
            non_first_reviews_df = review_log_df.loc[
                review_log_df["card_id"].duplicated(keep="first")
            ].reset_index(drop=True)

            again_reviews_df = non_first_reviews_df.loc[
                non_first_reviews_df["rating"] == Rating.Again
            ]
            hard_reviews_df = non_first_reviews_df.loc[
                non_first_reviews_df["rating"] == Rating.Hard
            ]
            good_reviews_df = non_first_reviews_df.loc[
                non_first_reviews_df["rating"] == Rating.Good
            ]
            easy_reviews_df = non_first_reviews_df.loc[
                non_first_reviews_df["rating"] == Rating.Easy
            ]

            # compute the probability of the user clicking hard/good/easy given they correctly recalled the card
            num_hard = len(hard_reviews_df)
            num_good = len(good_reviews_df)
            num_easy = len(easy_reviews_df)

            num_recall = num_hard + num_good + num_easy

            prob_hard = num_hard / num_recall
            prob_good = num_good / num_recall
            prob_easy = num_easy / num_recall

            probs_and_costs_dict["prob_hard"] = prob_hard
            probs_and_costs_dict["prob_good"] = prob_good
            probs_and_costs_dict["prob_easy"] = prob_easy

            again_review_durations = list(again_reviews_df["review_duration"])
            hard_review_durations = list(hard_reviews_df["review_duration"])
            good_review_durations = list(good_reviews_df["review_duration"])
            easy_review_durations = list(easy_reviews_df["review_duration"])

            avg_again_review_duration = (
                mean(again_review_durations) if again_review_durations else 0
            )
            avg_hard_review_duration = (
                mean(hard_review_durations) if hard_review_durations else 0
            )
            avg_good_review_duration = (
                mean(good_review_durations) if good_review_durations else 0
            )
            avg_easy_review_duration = (
                mean(easy_review_durations) if easy_review_durations else 0
            )

            probs_and_costs_dict["avg_again_review_duration"] = (
                avg_again_review_duration
            )
            probs_and_costs_dict["avg_hard_review_duration"] = avg_hard_review_duration
            probs_and_costs_dict["avg_good_review_duration"] = avg_good_review_duration
            probs_and_costs_dict["avg_easy_review_duration"] = avg_easy_review_duration

            return probs_and_costs_dict

        def _simulate_cost(
            self,
            *,
            desired_retention: float,
            parameters: tuple[float, ...] | list[float],
            num_cards_simulate: int,
            probs_and_costs_dict: dict[str, float],
        ) -> float:
            rng = Random(42)

            # simulate from the beginning of 2025 till before the beginning of 2026
            start_date = datetime(2025, 1, 1, 0, 0, 0, 0, timezone.utc)
            end_date = datetime(2026, 1, 1, 0, 0, 0, 0, timezone.utc)

            scheduler = Scheduler(
                parameters=parameters,
                desired_retention=desired_retention,
                enable_fuzzing=False,
            )

            # unpack probs_and_costs_dict
            prob_first_again = probs_and_costs_dict["prob_first_again"]
            prob_first_hard = probs_and_costs_dict["prob_first_hard"]
            prob_first_good = probs_and_costs_dict["prob_first_good"]
            prob_first_easy = probs_and_costs_dict["prob_first_easy"]

            avg_first_again_review_duration = probs_and_costs_dict[
                "avg_first_again_review_duration"
            ]
            avg_first_hard_review_duration = probs_and_costs_dict[
                "avg_first_hard_review_duration"
            ]
            avg_first_good_review_duration = probs_and_costs_dict[
                "avg_first_good_review_duration"
            ]
            avg_first_easy_review_duration = probs_and_costs_dict[
                "avg_first_easy_review_duration"
            ]

            prob_hard = probs_and_costs_dict["prob_hard"]
            prob_good = probs_and_costs_dict["prob_good"]
            prob_easy = probs_and_costs_dict["prob_easy"]

            avg_again_review_duration = probs_and_costs_dict[
                "avg_again_review_duration"
            ]
            avg_hard_review_duration = probs_and_costs_dict["avg_hard_review_duration"]
            avg_good_review_duration = probs_and_costs_dict["avg_good_review_duration"]
            avg_easy_review_duration = probs_and_costs_dict["avg_easy_review_duration"]

            simulation_cost = 0
            for i in range(num_cards_simulate):
                card = Card()
                curr_date = start_date
                while curr_date < end_date:
                    # the card is new
                    if curr_date == start_date:
                        rating = rng.choices(
                            [Rating.Again, Rating.Hard, Rating.Good, Rating.Easy],
                            weights=[
                                prob_first_again,
                                prob_first_hard,
                                prob_first_good,
                                prob_first_easy,
                            ],
                        )[0]

                        if rating == Rating.Again:
                            simulation_cost += avg_first_again_review_duration

                        elif rating == Rating.Hard:
                            simulation_cost += avg_first_hard_review_duration

                        elif rating == Rating.Good:
                            simulation_cost += avg_first_good_review_duration

                        elif rating == Rating.Easy:
                            simulation_cost += avg_first_easy_review_duration

                    # the card is not new
                    else:
                        rating = rng.choices(
                            ["recall", Rating.Again],
                            weights=[desired_retention, 1.0 - desired_retention],
                        )[0]

                        if rating == "recall":
                            # compute probability that the user chose hard/good/easy, GIVEN that they correctly recalled the card
                            rating = rng.choices(
                                [Rating.Hard, Rating.Good, Rating.Easy],
                                weights=[prob_hard, prob_good, prob_easy],
                            )[0]

                        if rating == Rating.Again:
                            simulation_cost += avg_again_review_duration

                        elif rating == Rating.Hard:
                            simulation_cost += avg_hard_review_duration

                        elif rating == Rating.Good:
                            simulation_cost += avg_good_review_duration

                        elif rating == Rating.Easy:
                            simulation_cost += avg_easy_review_duration

                    card, _ = scheduler.review_card(
                        card=card, rating=rating, review_datetime=curr_date
                    )
                    curr_date = card.due

            total_knowledge = desired_retention * num_cards_simulate
            simulation_cost = simulation_cost / total_knowledge

            return simulation_cost

        def compute_optimal_retention(
            self, parameters: tuple[float, ...] | list[float]
        ) -> list[float]:
            def _validate_review_logs() -> None:
                if len(self.review_logs) < 512:
                    raise ValueError(
                        "Not enough ReviewLog's: at least 512 ReviewLog objects are required to compute optimal retention"
                    )

                for review_log in self.review_logs:
                    if review_log.review_duration is None:
                        raise ValueError(
                            "ReviewLog.review_duration cannot be None when computing optimal retention"
                        )

            _validate_review_logs()

            NUM_CARDS_SIMULATE = 1000
            DESIRED_RETENTIONS = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

            probs_and_costs_dict = self._compute_probs_and_costs()

            simulation_costs = []
            for desired_retention in DESIRED_RETENTIONS:
                simulation_cost = self._simulate_cost(
                    desired_retention=desired_retention,
                    parameters=parameters,
                    num_cards_simulate=NUM_CARDS_SIMULATE,
                    probs_and_costs_dict=probs_and_costs_dict,
                )
                simulation_costs.append(simulation_cost)

            min_index = simulation_costs.index(min(simulation_costs))
            optimal_retention = DESIRED_RETENTIONS[min_index]

            return optimal_retention

except ImportError:

    class Optimizer:
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError(
                'Optimizer is not installed.\nInstall it with: pip install "fsrs[optimizer]"'
            )


__all__ = ["Optimizer"]
