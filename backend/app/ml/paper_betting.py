"""Paper betting arithmetic: the value rule, profit, closing line value and the plain verdict.

Everything here is hypothetical bookkeeping. Nothing is ever placed with a bookmaker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

VALUE_THRESHOLD = 1.02  # bet when model probability x best pre-match odds exceeds this
MIN_BETS_FOR_VERDICT = 200
CLV_SE_MULTIPLE = 2.0  # average CLV must beat zero by more than this many standard errors

TOO_EARLY = "Too early to judge"
BEATING = "Beating the closing line"
NOT_BEATING = "Not beating the closing line"


def edge(model_prob: float, odds: float) -> float:
    """Expected return per unit staked, plus one: model_prob x odds (above 1 is a positive expectation)."""
    return model_prob * odds


def is_value_bet(model_prob: float, odds: float, threshold: float = VALUE_THRESHOLD) -> bool:
    """True when model_prob x odds is strictly above the threshold."""
    return edge(model_prob, odds) > threshold


def profit(won: bool, odds: float, stake: float = 1.0) -> float:
    """Profit of a settled bet: stake x (odds - 1) when it won, minus the stake when it lost."""
    return stake * (odds - 1.0) if won else -stake


def closing_line_value(odds_taken: float, closing_odds: float) -> float:
    """odds taken / closing odds - 1. Positive means we got a better price than the market's last one."""
    if closing_odds <= 1.0:
        raise ValueError(f"closing odds must be greater than 1, got {closing_odds}")
    return odds_taken / closing_odds - 1.0


def mean_and_se(values: Sequence[float]) -> tuple[float | None, float | None]:
    """Sample mean and its standard error (sd / sqrt(n)); (None, None) for no values, SE None for one."""
    n = len(values)
    if n == 0:
        return None, None
    mean = sum(values) / n
    if n == 1:
        return mean, None
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var / n)


def verdict(n_bets: int, avg_clv: float | None, clv_se: float | None) -> str:
    """Fewer than 200 bets: too early. Otherwise 'beating' only if average CLV > 0 by more than 2 SE."""
    if n_bets < MIN_BETS_FOR_VERDICT:
        return TOO_EARLY
    if avg_clv is not None and clv_se is not None and avg_clv > CLV_SE_MULTIPLE * clv_se and avg_clv > 0:
        return BEATING
    return NOT_BEATING


@dataclass(frozen=True)
class BetSummary:
    """Numbers shown on the paper-bets page for one model."""

    bets: int  # all bets, open and settled
    settled: int
    open: int
    profit: float  # units, settled bets only
    roi: float | None  # profit / settled bets (1 unit each)
    avg_clv: float | None
    clv_se: float | None
    clv_bets: int  # settled bets that have a closing price
    verdict: str


def summarise(settled_profits: Sequence[float], clvs: Sequence[float], n_open: int) -> BetSummary:
    """Aggregate settled profits and CLVs (one entry per bet that has them) into the page's numbers."""
    settled = len(settled_profits)
    total = float(sum(settled_profits))
    avg, se = mean_and_se(list(clvs))
    return BetSummary(
        bets=settled + n_open, settled=settled, open=n_open, profit=total,
        roi=total / settled if settled else None, avg_clv=avg, clv_se=se, clv_bets=len(clvs),
        verdict=verdict(settled, avg, se),
    )
