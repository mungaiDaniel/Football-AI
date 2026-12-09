"""Scoring for the walk-forward backtest: probability metrics, calibration, value bets.

Everything here is pure (no database). A `MatchRecord` holds one match's result, the
model's scoreline grid and the bookmaker prices we compare against.

Conventions
-----------
* 1X2 outcomes are ordered home, draw, away (index 0, 1, 2).
* RPS (ranked probability score) is 1/2 * sum over the first two cumulative gaps, squared.
  Lower is better; it respects the home < draw < away ordering.
* Over/under 2.5 and the Asian-handicap main line are two-way markets, scored by log loss.
  For the handicap the probability is "home covers, pushes refunded" =
  win / (win + lose), the same quantity a margin-free pair of odds gives. The observed
  target is the realised settlement in the same terms (a half-win on a quarter line is 1/2
  of a stake won), so a full push carries no information and is skipped.
* A value bet is any selection whose expected return per unit staked, model_prob * odds
  (pushes refunded), exceeds 1 + threshold. Stakes are flat 1 unit.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Sequence

import numpy as np

from app.ml import markets
from app.ml.odds import remove_margin

EPS = 1e-12
MARKETS = ("1x2", "ou25", "ah")
THRESHOLDS = (0.0, 0.02, 0.05)


@dataclass(frozen=True)
class Quote:
    """Bookmaker prices for one market. 1x2: (home, draw, away); ou25: (over, under);
    ah: (home, away) at `line` (the home handicap)."""

    prices: tuple[float, ...]
    timing: str  # "closing" or "pre"
    line: float | None = None


@dataclass
class MatchRecord:
    match_id: int
    date: date
    season: str
    home_goals: int
    away_goals: int
    grid: np.ndarray
    odds: dict[tuple[str, str], Quote] = field(default_factory=dict)  # (bookmaker, market)

    @property
    def outcome(self) -> int:
        return outcome_index(self.home_goals, self.away_goals)


def outcome_index(home_goals: int, away_goals: int) -> int:
    """0 home win, 1 draw, 2 away win."""
    return 0 if home_goals > away_goals else 1 if home_goals == away_goals else 2


# ---------------------------------------------------------------------- 1X2 scores


def rps_each(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Ranked probability score per match; probs is (n, 3), outcomes is (n,) of 0/1/2."""
    probs, outcomes = np.asarray(probs, float), np.asarray(outcomes, int)
    cum_p = np.cumsum(probs, axis=1)[:, :2]
    cum_o = np.cumsum(np.eye(3)[outcomes], axis=1)[:, :2]
    return 0.5 * ((cum_p - cum_o) ** 2).sum(axis=1)


def log_loss_each(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, float)
    return -np.log(np.clip(probs[np.arange(len(probs)), np.asarray(outcomes, int)], EPS, 1.0))


def brier_each(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Multi-class Brier score: sum over outcomes of (p - 1{outcome})^2."""
    return ((np.asarray(probs, float) - np.eye(3)[np.asarray(outcomes, int)]) ** 2).sum(axis=1)


def score_1x2(probs: np.ndarray, outcomes: np.ndarray) -> dict:
    """RPS, log loss, Brier and accuracy (all means) for a set of 1X2 forecasts."""
    probs, outcomes = np.asarray(probs, float), np.asarray(outcomes, int)
    if len(probs) == 0:
        raise ValueError("no forecasts to score")
    rps = rps_each(probs, outcomes)
    return {
        "n": int(len(probs)),
        "rps": float(rps.mean()),
        "rps_se": float(rps.std(ddof=1) / np.sqrt(len(rps))) if len(rps) > 1 else 0.0,
        "log_loss": float(log_loss_each(probs, outcomes).mean()),
        "brier": float(brier_each(probs, outcomes).mean()),
        "accuracy": float((probs.argmax(axis=1) == outcomes).mean()),
    }


def paired_difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(mean(a - b), standard error) for per-match scores of two forecasters."""
    d = np.asarray(a, float) - np.asarray(b, float)
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return float(d.mean()), se


# ---------------------------------------------------------------------- two-way markets


def binary_log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Mean cross-entropy of probability p against target y (0..1, fractional allowed)."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _onehot_grid(home_goals: int, away_goals: int) -> np.ndarray:
    n = max(home_goals, away_goals) + 2
    grid = np.zeros((n, n))
    grid[home_goals, away_goals] = 1.0
    return grid


def settle_handicap(home_goals: int, away_goals: int, line: float, side: str) -> markets.HandicapPrice:
    """Stake-weighted win/push/lose of a handicap bet on the actual score (quarter lines split)."""
    return markets.handicap_price(_onehot_grid(home_goals, away_goals), line, side)


def over25_prob(grid: np.ndarray) -> float:
    return float(markets.total_pmf(grid)[3:].sum())


def handicap_cover_prob(price: markets.HandicapPrice) -> float:
    """P(cover) with pushes refunded: win / (win + lose)."""
    decided = price.win + price.lose
    return price.win / decided if decided > 0 else 0.5


def market_probs(prices: Sequence[float], method: str = "power") -> tuple[float, ...] | None:
    """Margin-free probabilities, or None if the prices are unusable.

    `method` falls back to plain normalisation if the iterative method fails.
    """
    try:
        return remove_margin(prices, method).probabilities
    except Exception:
        try:
            return remove_margin(prices, "basic").probabilities
        except ValueError:
            return None


def _usable(quote: Quote | None) -> bool:
    return quote is not None and all(p > 1.0 for p in quote.prices)


def score_two_way(records: Sequence[MatchRecord], market: str, book: str, method: str = "power") -> dict | None:
    """Log loss of the model vs the margin-free market on matches that have the quote.

    market is "ou25" or "ah". Returns None when no match qualifies.
    """
    model_p, market_p, target = [], [], []
    for r in records:
        q = r.odds.get((book, market))
        if not _usable(q):
            continue
        mp = market_probs(q.prices, method)
        if mp is None:
            continue
        if market == "ou25":
            model_p.append(over25_prob(r.grid))
            target.append(1.0 if r.home_goals + r.away_goals >= 3 else 0.0)
        else:
            if q.line is None:
                continue
            outcome = settle_handicap(r.home_goals, r.away_goals, q.line, "home")
            if outcome.win + outcome.lose == 0:  # full push: nothing to learn
                continue
            model_p.append(handicap_cover_prob(markets.handicap_price(r.grid, q.line, "home")))
            target.append(outcome.win / (outcome.win + outcome.lose))
        market_p.append(mp[0])
    if not model_p:
        return None
    return {
        "n": len(model_p),
        "model_log_loss": binary_log_loss(np.array(model_p), np.array(target)),
        "market_log_loss": binary_log_loss(np.array(market_p), np.array(target)),
    }


# ---------------------------------------------------------------------- calibration


def calibration_bins(probs: np.ndarray, hits: np.ndarray, bins: int = 10) -> list[dict]:
    """Reliability table: for each probability bucket, mean forecast vs observed frequency.

    probs and hits are flat (pool the three 1X2 outcomes before calling). Empty buckets
    are omitted.
    """
    probs, hits = np.asarray(probs, float).ravel(), np.asarray(hits, float).ravel()
    idx = np.minimum((probs * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            out.append({
                "low": b / bins,
                "high": (b + 1) / bins,
                "n": int(mask.sum()),
                "mean_forecast": float(probs[mask].mean()),
                "observed": float(hits[mask].mean()),
            })
    return out


def forecasts_1x2(records: Sequence[MatchRecord]) -> tuple[np.ndarray, np.ndarray]:
    """Model (n, 3) probabilities and outcomes for these records."""
    probs = np.array([markets.result_probs(r.grid) for r in records])
    return probs, np.array([r.outcome for r in records])


def score_1x2_vs_market(records: Sequence[MatchRecord], book: str, method: str = "power") -> dict | None:
    """Model and margin-free market 1X2 scores on the matches that have this book's prices."""
    keep, mkt = [], []
    for r in records:
        q = r.odds.get((book, "1x2"))
        mp = market_probs(q.prices, method) if _usable(q) else None
        if mp is not None:
            keep.append(r)
            mkt.append(mp)
    if not keep:
        return None
    probs, y = forecasts_1x2(keep)
    mkt = np.array(mkt)
    model_rps, market_rps = rps_each(probs, y), rps_each(mkt, y)
    diff, se = paired_difference(model_rps, market_rps)
    return {
        "model": score_1x2(probs, y),
        "market": score_1x2(mkt, y),
        "rps_diff": diff,  # model - market; negative means the model is better
        "rps_diff_se": se,
        "closing_share": float(np.mean([r.odds[(book, "1x2")].timing == "closing" for r in keep])),
        "calibration_model": calibration_bins(probs.ravel(), np.eye(3)[y].ravel()),
        "calibration_market": calibration_bins(mkt.ravel(), np.eye(3)[y].ravel()),
    }


def rps_by_season(records: Sequence[MatchRecord], book: str, method: str = "power") -> list[dict]:
    """Per-season model and market RPS (matches with this book's 1X2 prices only)."""
    out = []
    for season in sorted({r.season for r in records}):
        res = score_1x2_vs_market([r for r in records if r.season == season], book, method)
        if res:
            out.append({"season": season, "n": res["model"]["n"],
                        "model_rps": res["model"]["rps"], "market_rps": res["market"]["rps"]})
    return out


# ---------------------------------------------------------------------- value bets

BET_COLUMNS = ["match_id", "date", "season", "market", "selection", "odds", "expected_return", "profit"]


def _candidates(r: MatchRecord, market: str, q: Quote) -> Iterable[tuple[str, float, float, float]]:
    """(selection, odds, model expected return per unit, realised profit) for each selection."""
    if market == "1x2":
        probs = markets.result_probs(r.grid)
        for k, name in enumerate(("home", "draw", "away")):
            yield name, q.prices[k], probs[k] * q.prices[k], (q.prices[k] - 1.0) if r.outcome == k else -1.0
    elif market == "ou25":
        over = over25_prob(r.grid)
        went_over = r.home_goals + r.away_goals >= 3
        yield "over", q.prices[0], over * q.prices[0], (q.prices[0] - 1.0) if went_over else -1.0
        yield "under", q.prices[1], (1 - over) * q.prices[1], -1.0 if went_over else (q.prices[1] - 1.0)
    elif market == "ah" and q.line is not None:
        for side, odds in (("home", q.prices[0]), ("away", q.prices[1])):
            price = markets.handicap_price(r.grid, q.line, side)
            actual = settle_handicap(r.home_goals, r.away_goals, q.line, side)
            yield (f"{side} {q.line:+.2f}", odds, price.win * odds + price.push,
                   actual.win * (odds - 1.0) - actual.lose)


def value_bets(records: Sequence[MatchRecord], book: str, threshold: float, markets_: Sequence[str] = MARKETS):
    """Every flat 1-unit bet whose model expected return exceeds 1 + threshold.

    Returns a list of dicts with BET_COLUMNS, in match-date order.
    """
    bets = []
    for r in sorted(records, key=lambda r: (r.date, r.match_id)):
        for market in markets_:
            q = r.odds.get((book, market))
            if not _usable(q):
                continue
            for selection, odds, exp_return, profit in _candidates(r, market, q):
                if exp_return > 1.0 + threshold:
                    bets.append({"match_id": r.match_id, "date": r.date, "season": r.season,
                                 "market": market, "selection": selection, "odds": float(odds),
                                 "expected_return": float(exp_return), "profit": float(profit)})
    return bets


def summarise_bets(bets: Sequence[dict]) -> dict:
    """Bet count, profit, ROI (profit per unit staked) and its standard error."""
    n = len(bets)
    if n == 0:
        return {"bets": 0, "profit": 0.0, "roi": None, "roi_se": None, "avg_odds": None, "win_rate": None}
    profits = np.array([b["profit"] for b in bets])
    return {
        "bets": n,
        "profit": float(profits.sum()),
        "roi": float(profits.mean()),
        "roi_se": float(profits.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        "avg_odds": float(np.mean([b["odds"] for b in bets])),
        "win_rate": float((profits > 0).mean()),
    }


def betting_report(records: Sequence[MatchRecord], book: str, thresholds: Sequence[float] = THRESHOLDS) -> dict:
    """Bets by threshold, overall and per market, plus the profit-over-time curve (threshold 0)."""
    report: dict = {"book": book, "thresholds": {}}
    for t in thresholds:
        bets = value_bets(records, book, t)
        entry = summarise_bets(bets)
        entry["by_market"] = {m: summarise_bets([b for b in bets if b["market"] == m]) for m in MARKETS}
        entry["by_season"] = {s: summarise_bets([b for b in bets if b["season"] == s])
                              for s in sorted({b["season"] for b in bets})}
        report["thresholds"][str(t)] = entry
        if t == thresholds[0]:
            report["profit_curve"] = profit_curve(bets)
    return report


def profit_curve(bets: Sequence[dict]) -> list[list]:
    """Cumulative profit by match day: [[iso_date, cumulative_profit, cumulative_bets], ...]."""
    out, total, count, current = [], 0.0, 0, None
    for b in bets:
        if current is not None and b["date"] != current:
            out.append([current.isoformat(), round(total, 4), count])
        current = b["date"]
        total += b["profit"]
        count += 1
    if current is not None:
        out.append([current.isoformat(), round(total, 4), count])
    return out


# ---------------------------------------------------------------------- verdict


def verdict(model_rps: float, market_rps: float, bets: dict, min_bets: int = 500) -> dict:
    """The CLAUDE.md rule: hold-out RPS beats the market's AND flat value bets at the
    closing odds have ROI > 0 over at least `min_bets` bets.

    `bets` is one threshold's summary (summarise_bets output).
    """
    rps_ok = model_rps < market_rps
    n, roi = bets["bets"], bets["roi"]
    bets_ok = n >= min_bets
    roi_ok = roi is not None and roi > 0
    passed = rps_ok and roi_ok and bets_ok
    return {
        "passed": passed,
        "rps_beats_market": rps_ok,
        "roi_positive": roi_ok,
        "enough_bets": bets_ok,
        "min_bets": min_bets,
        "label": "PASS" if passed else "FAIL",
    }
