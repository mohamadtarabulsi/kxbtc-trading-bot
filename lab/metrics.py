"""Scores for probabilities of 0/1 outcomes. Standard library only."""

import math
from dataclasses import dataclass

LOG_LOSS_EPS = 1e-6  # probabilities are clipped to [eps, 1 - eps] before taking logs


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float


def _check(probs, outcomes):
    if len(probs) != len(outcomes) or not probs:
        raise ValueError("need the same, non-zero number of probabilities and outcomes")
    if not all(0.0 <= p <= 1.0 for p in probs):  # also rejects NaN
        raise ValueError("probabilities must be in [0, 1]")
    if any(o not in (0, 1) for o in outcomes):
        raise ValueError("outcomes must be 0 or 1")


def brier_score(probs, outcomes):
    """Mean squared difference between probability and outcome. Lower is better."""
    _check(probs, outcomes)
    return sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / len(probs)


def log_loss(probs, outcomes, eps=LOG_LOSS_EPS):
    """Mean negative log-likelihood (natural log). Lower is better."""
    _check(probs, outcomes)
    total = 0.0
    for p, o in zip(probs, outcomes):
        p = min(max(p, eps), 1.0 - eps)
        total -= math.log(p) if o else math.log(1.0 - p)
    return total / len(probs)


def calibration_table(probs, outcomes, bins=10):
    """Equal-width probability bins with the mean prediction and the observed
    rate in each. Empty bins are left out; 1.0 goes in the top bin."""
    _check(probs, outcomes)
    grouped = [[] for _ in range(bins)]
    for p, o in zip(probs, outcomes):
        grouped[min(int(p * bins), bins - 1)].append((p, o))
    return [
        CalibrationBin(lower=i / bins, upper=(i + 1) / bins, count=len(members),
                       mean_predicted=sum(p for p, _ in members) / len(members),
                       observed_rate=sum(o for _, o in members) / len(members))
        for i, members in enumerate(grouped) if members
    ]
