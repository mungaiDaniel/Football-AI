"""Model probabilities next to the market's: margin-free prices from the latest pre-match odds we hold."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ml import evaluation as ev
from app.ml import markets
from app.models import Odds

SOURCE_BOOK = "avg"  # the same benchmark as the backtest
MARGIN_METHOD = "power"
SOURCE_TEXT = "average bookmaker price before the match, margin removed (power method)"
SELECTIONS_1X2 = ("home", "draw", "away")
SELECTIONS_OU = ("over", "under")


def pre_prices(db: Session, match_ids: list[int], books: tuple[str, ...] | None = None) -> dict[int, dict[str, dict[str, tuple[float, ...]]]]:
    """Pre-match prices per match -> market ('1x2' | 'ou25') -> bookmaker -> prices (home, draw, away | over, under)."""
    out: dict[int, dict[str, dict[str, tuple[float, ...]]]] = {}
    if not match_ids:
        return out
    stmt = select(Odds).where(Odds.match_id.in_(match_ids), Odds.timing == "pre", Odds.market.in_(("1x2", "ou25")))
    if books:
        stmt = stmt.where(Odds.bookmaker.in_(books))
    for o in db.scalars(stmt):
        prices = (o.price_1, o.price_x, o.price_2) if o.market == "1x2" else (o.price_1, o.price_2)
        if any(p is None for p in prices):
            continue
        out.setdefault(o.match_id, {}).setdefault(o.market, {})[o.bookmaker] = tuple(float(p) for p in prices)
    return out


def model_probs(grid: np.ndarray) -> dict[str, dict[str, float]]:
    """The model's 1X2 and over/under 2.5 probabilities from a score grid."""
    home, draw, away = markets.result_probs(grid)
    over = float(markets.total_pmf(grid)[3:].sum())
    return {"1x2": dict(zip(SELECTIONS_1X2, (home, draw, away))),
            "ou25": {"over": over, "under": 1.0 - over}}


def compare(grid: np.ndarray, prices: dict[str, dict[str, tuple[float, ...]]] | None) -> dict[str, Any] | None:
    """Model vs margin-free market probabilities for 1X2 and over/under 2.5; None when no average price is held."""
    if not prices:
        return None
    model = model_probs(grid)
    rows, margin = [], None
    for market, selections in (("1x2", SELECTIONS_1X2), ("ou25", SELECTIONS_OU)):
        quote = prices.get(market, {}).get(SOURCE_BOOK)
        if quote is None:
            continue
        probs = ev.market_probs(quote, MARGIN_METHOD)
        if probs is None:
            continue
        if market == "1x2":
            margin = float(sum(1.0 / p for p in quote) - 1.0)
        for sel, mp in zip(selections, probs):
            rows.append({"market": market, "selection": sel, "model_prob": model[market][sel],
                         "market_prob": float(mp), "difference": model[market][sel] - float(mp)})
    if not rows:
        return None
    return {"source": SOURCE_TEXT, "margin_1x2": margin, "rows": rows}
