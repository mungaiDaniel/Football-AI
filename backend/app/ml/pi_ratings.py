"""Pi-ratings (Constantinou & Fenton, 2013).

Every team has a home rating and an away rating, both starting at 0 and measured on a goal-difference scale.
A rating r means the team is expected to beat an average opponent by sign(r) * (10^(|r|/3) - 1) goals. The
expected goal difference of a match is the home team's home expectation minus the away team's away expectation.

After each match the error e = |observed - expected goal difference| is damped, psi = 3 * log10(1 + e), and
moves the ratings: the venue rating of each team by psi x lam (up if it did better than expected), and the OTHER
venue rating of the same team by gamma x the change just made. `pre_match_expected_gd` records the expectation
BEFORE the update, so nothing sees a match before it is predicted. lam and gamma are tuned on the selection
window only (ml/rating_experiment.py); the expected goal difference then goes through the ordered logit.
"""

from __future__ import annotations

import numpy as np

BASE = 10.0
SCALE = 3.0


def expected_gd_vs_average(rating: float) -> float:
    """Expected goal difference against an average opponent for a venue rating."""
    return float(np.sign(rating) * (BASE ** (abs(rating) / SCALE) - 1.0))


def damped_error(error: float) -> float:
    """psi(e) = 3 log10(1 + e): large misses count for less than proportionally more."""
    return SCALE * float(np.log10(1.0 + error))


def pre_match_expected_gd(
    home: np.ndarray, away: np.ndarray, home_goals: np.ndarray, away_goals: np.ndarray, lam: float, gamma: float,
) -> np.ndarray:
    """Expected home goal difference BEFORE each match, for matches given in date order."""
    rating_h: dict[int, float] = {}  # home-venue ratings
    rating_a: dict[int, float] = {}  # away-venue ratings
    out = np.empty(len(home))
    for i, (h, a, hg, ag) in enumerate(zip(home, away, home_goals, away_goals)):
        expected = expected_gd_vs_average(rating_h.get(h, 0.0)) - expected_gd_vs_average(rating_a.get(a, 0.0))
        out[i] = expected
        observed = hg - ag
        psi = damped_error(abs(observed - expected))
        direction = 1.0 if observed > expected else -1.0  # the home side did better (or worse) than expected
        old_hh, old_aa = rating_h.get(h, 0.0), rating_a.get(a, 0.0)
        new_hh = old_hh + direction * psi * lam
        new_aa = old_aa - direction * psi * lam
        rating_h[h], rating_a[a] = new_hh, new_aa
        rating_a[h] = rating_a.get(h, 0.0) + gamma * (new_hh - old_hh)  # home form leaks into the same team's away rating
        rating_h[a] = rating_h.get(a, 0.0) + gamma * (new_aa - old_aa)
    return out
