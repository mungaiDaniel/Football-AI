"""Weighted averages of 1X2 probability forecasts, with the weights fitted on past matches only.

Weights are non-negative and sum to one; they minimise log loss on the matches given (the caller passes
only matches that finished before the block being predicted). Equal weights are the simple alternative.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

EPS = 1e-12


def equal_weights(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def blend(components: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Weighted average of (n, 3) probability arrays; rows still sum to one."""
    w = np.asarray(weights, float)
    return sum(wi * np.asarray(c, float) for wi, c in zip(w, components))


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, float)[np.arange(len(y)), np.asarray(y, int)], EPS, None)
    return float(-np.log(p).mean())


def fit_weights(components: Sequence[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Weights on the simplex minimising the log loss of the blend (softmax-parametrised, so always valid).

    With one component the weight is 1. Raises if there are no matches to fit on.
    """
    if len(y) == 0:
        raise ValueError("no matches to fit the weights on")
    n = len(components)
    if n == 1:
        return np.ones(1)
    comps = [np.asarray(c, float) for c in components]
    res = minimize(lambda z: log_loss(blend(comps, softmax(z)), y), np.zeros(n), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 400})
    return softmax(res.x)
