"""Price every full-time market from a scoreline probability grid.

All functions are pure. `grid[i, j]` is the probability the home team scores i and the
away team j goals; any square grid that sums to ~1 works (the app uses MAX_GOALS+1).

Output rows are MarketRow(market, selection, line, probability, fair_odds):
  * fair_odds = 1 / probability (None when the probability is 0);
  * handicap lines are expressed as the HOME team's handicap, as in football-data's AHh;
    selection "away" bets the away team at handicap -line;
  * refundable markets (draw no bet, Asian handicap) report probability = chance of a
    win (stake-weighted for quarter lines) and pushes-aware fair odds = 1 + lose / win,
    the price at which the bet has zero expected value when pushed stakes are refunded.
    Their push probability is reported as a separate "ah_push" / "dnb_push" row.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.signal import convolve2d

TOTAL_LINES = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5)
TEAM_GOAL_LINES = (0.5, 1.5, 2.5)
AH_LINES = tuple(float(x) for x in np.arange(-2.5, 2.5001, 0.25))
EH_LINES = (-3, -2, -1, 0, 1, 2, 3)
EXACT_TOTAL_MAX = 6  # "6+" is the last bucket
CORRECT_SCORE_MAX = 5


class MarketRow(NamedTuple):
    market: str
    selection: str
    line: float | None
    probability: float
    fair_odds: float | None


@dataclass(frozen=True)
class HandicapPrice:
    """Outcome probabilities of one handicap bet (quarter lines split across two half lines).

    win/push/lose are stake-weighted and sum to 1. fair_odds refunds pushes.
    """

    win: float
    push: float
    lose: float

    @property
    def fair_odds(self) -> float | None:
        return 1.0 + self.lose / self.win if self.win > 0 else None


def fair_odds(probability: float) -> float | None:
    """Decimal odds with no margin for a probability (None if the event is impossible)."""
    return 1.0 / probability if probability > 1e-12 else None


def _row(market: str, selection: str, line: float | None, probability: float) -> MarketRow:
    probability = float(probability)
    return MarketRow(market, selection, line, probability, fair_odds(probability))


# ---------------------------------------------------------------------- grid helpers


def check_grid(grid: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Validate a square, non-negative grid that sums to 1; return it as a float array."""
    g = np.asarray(grid, dtype=float)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or g.shape[0] < 2:
        raise ValueError("grid must be a square 2-D array with at least 2 rows")
    if (g < -1e-12).any():
        raise ValueError("grid contains negative probabilities")
    if abs(g.sum() - 1.0) > tol:
        raise ValueError(f"grid sums to {g.sum():.9f}, expected 1")
    return g


def result_probs(grid: np.ndarray) -> tuple[float, float, float]:
    """(home win, draw, away win)."""
    home = float(np.tril(grid, -1).sum())  # i > j
    draw = float(np.trace(grid))
    away = float(np.triu(grid, 1).sum())  # j > i
    return home, draw, away


def margin_pmf(grid: np.ndarray) -> dict[int, float]:
    """P(home goals - away goals = d) for every d."""
    n = grid.shape[0]
    return {d: float(np.trace(grid, offset=-d)) for d in range(-(n - 1), n)}


def total_pmf(grid: np.ndarray) -> np.ndarray:
    """P(total goals = t) for t = 0 .. 2*(N-1)."""
    n = grid.shape[0]
    totals = np.add.outer(np.arange(n), np.arange(n))
    return np.bincount(totals.ravel(), weights=grid.ravel(), minlength=2 * n - 1)


def _masked(grid: np.ndarray, condition: np.ndarray) -> float:
    return float(grid[condition].sum())


# ---------------------------------------------------------------------- handicaps


def _half_lines(line: float) -> tuple[float, ...]:
    """Split a quarter line into its two half-stake lines; other lines stay as they are."""
    if abs(line * 4 - round(line * 4)) > 1e-9:
        raise ValueError(f"handicap line {line} is not a multiple of 0.25")
    quarter = abs(line * 2 - round(line * 2)) > 1e-9  # x.25 or x.75
    return (line - 0.25, line + 0.25) if quarter else (line,)


def handicap_price(grid: np.ndarray, line: float, side: str = "home") -> HandicapPrice:
    """Win/push/lose probabilities for an Asian handicap bet.

    `line` is the home team's handicap. side="home" bets the home team at `line`;
    side="away" bets the away team at -line. Quarter lines split the stake over the
    two adjacent half lines; a push on one half refunds that half.
    """
    if side not in ("home", "away"):
        raise ValueError("side must be 'home' or 'away'")
    pmf = margin_pmf(grid)
    win = push = lose = 0.0
    parts = _half_lines(line)
    for part in parts:
        for d, p in pmf.items():
            outcome = d + part if side == "home" else -d - part
            if outcome > 1e-9:
                win += p
            elif outcome < -1e-9:
                lose += p
            else:
                push += p
    k = len(parts)
    return HandicapPrice(win / k, push / k, lose / k)


def draw_no_bet(grid: np.ndarray, side: str = "home") -> HandicapPrice:
    """Draw no bet is the Asian handicap at 0.0."""
    return handicap_price(grid, 0.0, side)


# ---------------------------------------------------------------------- half-time markets

HT_TOTAL_LINES = (0.5, 1.5)
_RESULTS = ("H", "D", "A")  # home / draw / away
HTFT_SELECTIONS = tuple(f"{ht}/{ft}" for ht in _RESULTS for ft in _RESULTS)  # "H/D" = HT home, FT draw


def _result(margin: int) -> str:
    return "H" if margin > 0 else "D" if margin == 0 else "A"


def half_time_markets(ht_grid: np.ndarray) -> list[MarketRow]:
    """Half-time 1X2 and first-half total goals over/under 0.5 and 1.5, from the HT grid."""
    g = check_grid(ht_grid)
    home, draw, away = result_probs(g)
    rows = [
        _row("ht_1x2", "home", None, home),
        _row("ht_1x2", "draw", None, draw),
        _row("ht_1x2", "away", None, away),
    ]
    totals = total_pmf(g)
    for line in HT_TOTAL_LINES:
        over = float(totals[int(line + 0.5):].sum())
        rows.append(_row("ht_goals_ou", "over", line, over))
        rows.append(_row("ht_goals_ou", "under", line, 1.0 - over))
    return rows


def half_time_full_time(ht_grid: np.ndarray, second_half_grid: np.ndarray) -> list[MarketRow]:
    """The nine HT/FT outcomes from a first-half grid and a second-half grid.

    The halves are assumed independent. The full-time margin is the half-time margin plus
    the second-half margin, so only the two margin distributions are needed:
    P(HT=r1, FT=r2) = sum over m1, m2 of P1(m1) * P2(m2) where result(m1)=r1 and
    result(m1+m2)=r2. The nine probabilities sum to 1.
    """
    pmf1, pmf2 = margin_pmf(check_grid(ht_grid)), margin_pmf(check_grid(second_half_grid))
    joint = dict.fromkeys(HTFT_SELECTIONS, 0.0)
    for m1, p1 in pmf1.items():
        for m2, p2 in pmf2.items():
            joint[f"{_result(m1)}/{_result(m1 + m2)}"] += p1 * p2
    return [_row("htft", sel, None, joint[sel]) for sel in HTFT_SELECTIONS]


def combine_halves(ht_grid: np.ndarray, second_half_grid: np.ndarray) -> np.ndarray:
    """Full-time scoreline grid implied by independent halves (2-D convolution).

    Shape is (n1 + n2 - 1) square: with two 11 x 11 grids, goals 0..20.
    """
    return convolve2d(check_grid(ht_grid), check_grid(second_half_grid), mode="full")


def result_gap(grid_a: np.ndarray, grid_b: np.ndarray) -> tuple[float, float, float]:
    """(home, draw, away) win probability of grid_a minus that of grid_b."""
    a, b = result_probs(grid_a), result_probs(grid_b)
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


# ---------------------------------------------------------------------- all markets


def all_markets(grid: np.ndarray) -> list[MarketRow]:
    """Every full-time market in CLAUDE.md priced from one scoreline grid."""
    g = check_grid(grid)
    n = g.shape[0]
    i, j = np.indices(g.shape)  # i = home goals, j = away goals
    rows: list[MarketRow] = []
    add = lambda m, s, l, p: rows.append(_row(m, s, l, p))  # noqa: E731

    home, draw, away = result_probs(g)
    totals = total_pmf(g)

    # 1X2, double chance, draw no bet
    for sel, p in (("home", home), ("draw", draw), ("away", away)):
        add("1x2", sel, None, p)
    add("double_chance", "1X", None, home + draw)
    add("double_chance", "12", None, home + away)
    add("double_chance", "X2", None, draw + away)
    for side in ("home", "away"):
        price = draw_no_bet(g, side)
        rows.append(MarketRow("dnb", side, None, price.win, price.fair_odds))
        add("dnb_push", side, None, price.push)

    # total goals over/under and exact total
    for line in TOTAL_LINES:
        over = float(totals[int(line + 0.5):].sum())
        add("total_goals_ou", "over", line, over)
        add("total_goals_ou", "under", line, 1.0 - over)
    for t in range(EXACT_TOTAL_MAX):
        add("exact_total_goals", str(t), None, totals[t] if t < len(totals) else 0.0)
    add("exact_total_goals", f"{EXACT_TOTAL_MAX}+", None, totals[EXACT_TOTAL_MAX:].sum())

    # both teams to score, combined with result and with total goals 2.5
    btts = (i >= 1) & (j >= 1)
    add("btts", "yes", None, _masked(g, btts))
    add("btts", "no", None, _masked(g, ~btts))
    outcome_masks = {"home": i > j, "draw": i == j, "away": i < j}
    over25 = (i + j) >= 3
    for name, mask in outcome_masks.items():
        add("result_btts", f"{name}&yes", None, _masked(g, mask & btts))
        add("result_btts", f"{name}&no", None, _masked(g, mask & ~btts))
        add("result_ou25", f"{name}&over", 2.5, _masked(g, mask & over25))
        add("result_ou25", f"{name}&under", 2.5, _masked(g, mask & ~over25))

    # team goals over/under, clean sheet, win to nil
    for team, goals in (("home", i), ("away", j)):
        for line in TEAM_GOAL_LINES:
            over = _masked(g, goals > line)
            add(f"{team}_goals_ou", "over", line, over)
            add(f"{team}_goals_ou", "under", line, 1.0 - over)
    add("clean_sheet", "home_yes", None, _masked(g, j == 0))
    add("clean_sheet", "home_no", None, _masked(g, j > 0))
    add("clean_sheet", "away_yes", None, _masked(g, i == 0))
    add("clean_sheet", "away_no", None, _masked(g, i > 0))
    add("win_to_nil", "home", None, _masked(g, (i > j) & (j == 0)))
    add("win_to_nil", "away", None, _masked(g, (j > i) & (i == 0)))

    # winning margin: draw, then home/away by 1, 2, 3 and 4+
    pmf = margin_pmf(g)
    add("winning_margin", "draw", None, pmf[0])
    for side, sign in (("home", 1), ("away", -1)):
        for by in (1, 2, 3):
            add("winning_margin", f"{side}_by_{by}", None, pmf.get(sign * by, 0.0))
        add(
            "winning_margin",
            f"{side}_by_4+",
            None,
            sum(p for d, p in pmf.items() if sign * d >= 4),
        )

    # Asian handicap (home handicap lines; quarter lines split, pushes refunded)
    for line in AH_LINES:
        for side in ("home", "away"):
            price = handicap_price(g, line, side)
            rows.append(MarketRow("ah", side, line, price.win, price.fair_odds))
            add("ah_push", side, line, price.push)

    # European (three-way) handicap on the home team
    for line in EH_LINES:
        add("eh", "home", float(line), sum(p for d, p in pmf.items() if d + line > 0))
        add("eh", "draw", float(line), pmf.get(-line, 0.0))
        add("eh", "away", float(line), sum(p for d, p in pmf.items() if d + line < 0))

    # correct score 0-0 .. 5-5 plus everything else
    k = min(CORRECT_SCORE_MAX, n - 1)
    listed = 0.0
    for h in range(CORRECT_SCORE_MAX + 1):
        for a in range(CORRECT_SCORE_MAX + 1):
            p = float(g[h, a]) if h <= k and a <= k else 0.0
            listed += p
            add("correct_score", f"{h}-{a}", None, p)
    add("correct_score", "any_other", None, max(1.0 - listed, 0.0))

    return rows
