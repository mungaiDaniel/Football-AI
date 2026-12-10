"""Goal-difference-adjusted Elo with home advantage.

Ratings start at 1500 and move after every match: K x G x (result - expected), where the expected
result is 1 / (1 + 10^(-d/400)) for d = home rating + home advantage - away rating, and G grows with the
goal difference (1 up to one goal, 1.5 for two, (11 + gd) / 8 beyond, as in the World Football Elo
ratings). The pre-match difference d is the feature handed to the ordered logit (ml/ordered_logit.py).

Nothing here sees a match before it is predicted: `pre_match_diffs` records d, THEN updates.
K and the home advantage are tuned on the selection window only (ml/rating_experiment.py).
"""

from __future__ import annotations

import numpy as np

START_RATING = 1500.0


def goal_multiplier(goal_difference: int) -> float:
    """1 for a draw or a one-goal win, 1.5 for two goals, (11 + gd) / 8 for three or more."""
    gd = abs(int(goal_difference))
    if gd <= 1:
        return 1.0
    return 1.5 if gd == 2 else (11.0 + gd) / 8.0


def expected_home_score(diff: float) -> float:
    """Expected result (win 1, draw 0.5, loss 0) for the home side given the rating difference incl. home advantage."""
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def pre_match_diffs(
    home: np.ndarray, away: np.ndarray, home_goals: np.ndarray, away_goals: np.ndarray, k: float, home_advantage: float,
) -> np.ndarray:
    """Rating difference (home + advantage - away) BEFORE each match, for matches given in date order.

    Teams enter at 1500. Ratings are updated only after the match's own difference has been recorded.
    """
    ratings: dict[int, float] = {}
    out = np.empty(len(home))
    for i, (h, a, hg, ag) in enumerate(zip(home, away, home_goals, away_goals)):
        rh, ra = ratings.get(h, START_RATING), ratings.get(a, START_RATING)
        diff = rh + home_advantage - ra
        out[i] = diff
        result = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = k * goal_multiplier(hg - ag) * (result - expected_home_score(diff))
        ratings[h], ratings[a] = rh + delta, ra - delta
    return out


def final_ratings(
    home: np.ndarray, away: np.ndarray, home_goals: np.ndarray, away_goals: np.ndarray, k: float, home_advantage: float,
) -> dict[int, float]:
    """Each team's rating after the last match given."""
    ratings: dict[int, float] = {}
    for h, a, hg, ag in zip(home, away, home_goals, away_goals):
        rh, ra = ratings.get(h, START_RATING), ratings.get(a, START_RATING)
        diff = rh + home_advantage - ra
        result = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = k * goal_multiplier(hg - ag) * (result - expected_home_score(diff))
        ratings[h], ratings[a] = rh + delta, ra - delta
    return ratings
