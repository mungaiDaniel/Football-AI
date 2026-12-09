"""Turn bookmaker decimal odds into margin-free probabilities.

`basic` is plain normalisation (each 1/odds divided by the booksum). `power` and `shin`
use penaltyblog's implementations, which put more of the margin on longshots (the
favourite-longshot bias) and are usually the better benchmark. Works for any number of
outcomes: 3-way 1X2 or 2-way over/under and Asian handicap.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import penaltyblog as pb

METHODS = ("basic", "power", "shin")


@dataclass(frozen=True)
class MarginFree:
    """Fair probabilities for each outcome, plus the margin that was removed."""

    probabilities: tuple[float, ...]
    margin: float  # booksum - 1, e.g. 0.05 for a 5% overround
    method: str

    @property
    def fair_odds(self) -> tuple[float, ...]:
        return tuple(1.0 / p for p in self.probabilities)


def _validate(odds: Sequence[float]) -> np.ndarray:
    arr = np.asarray(odds, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("need decimal odds for at least two outcomes")
    if not np.all(np.isfinite(arr)) or (arr <= 1.0).any():
        raise ValueError(f"decimal odds must be finite and greater than 1, got {list(odds)}")
    return arr


def booksum(odds: Sequence[float]) -> float:
    """Sum of raw implied probabilities (1.05 means a 5% margin)."""
    return float(np.sum(1.0 / _validate(odds)))


def remove_margin(odds: Sequence[float], method: str = "basic") -> MarginFree:
    """Implied probabilities with the bookmaker margin removed.

    method: "basic" (normalise), "power" or "shin" (penaltyblog).
    """
    arr = _validate(odds)
    total = float(np.sum(1.0 / arr))
    if total < 1.0:
        raise ValueError(f"odds have negative margin (booksum {total:.4f}); likely bad data")
    if method == "basic":
        probs = (1.0 / arr) / total
    elif method in ("power", "shin"):
        probs = np.asarray(pb.implied.calculate_implied(arr.tolist(), method=method).probabilities)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    return MarginFree(tuple(float(p) for p in probs), total - 1.0, method)
