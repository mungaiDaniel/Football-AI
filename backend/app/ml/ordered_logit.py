"""Ordered logit: one rating-difference feature -> home / draw / away probabilities.

Latent y* = beta * x + logistic noise; away if y* < c1, draw if c1 <= y* < c2, home otherwise, with
c2 = c1 + exp(d) so the cut-points stay ordered. Three parameters (beta, c1, d), fitted by maximum likelihood.
The rating models (Elo, pi-ratings) use it to turn a strength difference into 1X2 probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

EPS = 1e-12
START = (1.0, -0.6, 0.0)  # beta, c1, d (c2 = c1 + e^d): a mild home edge with a 25% draw band to start from


@dataclass(frozen=True)
class OrderedLogit:
    beta: float
    c1: float
    d: float

    @property
    def c2(self) -> float:
        return self.c1 + float(np.exp(self.d))

    def params(self) -> tuple[float, float, float]:
        return self.beta, self.c1, self.d

    def predict(self, x: np.ndarray) -> np.ndarray:
        """(n, 3) probabilities in the order home, draw, away."""
        return _probs(np.asarray(x, float), *self.params())


def _probs(x: np.ndarray, beta: float, c1: float, d: float) -> np.ndarray:
    z1, z2 = c1 - beta * x, c1 + np.exp(d) - beta * x
    away, upto_draw = expit(z1), expit(z2)
    return np.column_stack([1.0 - upto_draw, upto_draw - away, away])


def _nll(params: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    p = _probs(x, *params)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).sum())


def fit(x: np.ndarray, y: np.ndarray, start: tuple[float, float, float] | None = None) -> OrderedLogit:
    """Maximum-likelihood fit. y is 0 home win, 1 draw, 2 away win (as everywhere in ml/evaluation).

    `start` warm-starts the optimiser (the previous block's parameters in a walk-forward loop).
    """
    x, y = np.asarray(x, float), np.asarray(y, int)
    if len(x) < 10 or len(set(y.tolist())) < 3:
        raise ValueError("need at least 10 matches containing all three results to fit")
    res = minimize(_nll, np.asarray(start or START, float), args=(x, y), method="BFGS")
    return OrderedLogit(*map(float, res.x))
