import numpy as np
import pytest
from penaltyblog.models import create_dixon_coles_grid

from app.ml import markets
from app.ml.markets import all_markets, draw_no_bet, handicap_price

# A tiny 3x3 grid (goals 0-2), rows = home goals, columns = away goals.
TINY = np.array(
    [
        [0.10, 0.05, 0.02],
        [0.20, 0.15, 0.05],
        [0.15, 0.08, 0.20],
    ]
)


@pytest.fixture(scope="module")
def real_grid() -> np.ndarray:
    return np.asarray(create_dixon_coles_grid(1.7, 1.1, -0.08, max_goals=10).grid)


def table(grid: np.ndarray) -> dict[tuple, markets.MarketRow]:
    return {(r.market, r.selection, r.line): r for r in all_markets(grid)}


def total(rows: dict, market: str, **where) -> float:
    return sum(r.probability for k, r in rows.items() if k[0] == market and all(
        {"line": k[2], "selection": k[1]}.get(w) == v for w, v in where.items()
    ))


# ------------------------------------------------------------------ hand-checked tiny grid


def test_tiny_grid_hand_checked() -> None:
    rows = table(TINY)
    p = lambda m, s, l=None: rows[(m, s, l)].probability  # noqa: E731

    # home win: 1-0 .20, 2-0 .15, 2-1 .08 | draw: .10+.15+.20 | away: .05+.02+.05
    assert p("1x2", "home") == pytest.approx(0.43)
    assert p("1x2", "draw") == pytest.approx(0.45)
    assert p("1x2", "away") == pytest.approx(0.12)
    # both score: 1-1 .15, 1-2 .05, 2-1 .08, 2-2 .20
    assert p("btts", "yes") == pytest.approx(0.48)
    # 3+ goals: 1-2 .05, 2-1 .08, 2-2 .20 | 2+ goals adds 0-2 .02, 1-1 .15, 2-0 .15
    assert p("total_goals_ou", "over", 2.5) == pytest.approx(0.33)
    assert p("total_goals_ou", "over", 1.5) == pytest.approx(0.65)
    assert p("clean_sheet", "home_yes") == pytest.approx(0.45)  # away scores 0: .10+.20+.15
    assert p("win_to_nil", "home") == pytest.approx(0.35)  # 1-0 and 2-0
    assert p("correct_score", "2-1") == pytest.approx(0.08)
    assert p("correct_score", "any_other") == pytest.approx(0.0, abs=1e-12)
    assert rows[("1x2", "home", None)].fair_odds == pytest.approx(1 / 0.43)

    # winning margin 1: 1-0 .20, 2-1 .08 (home), 0-1 .05, 1-2 .05 (away)
    assert p("winning_margin", "home_by_1") == pytest.approx(0.28)
    assert p("winning_margin", "away_by_1") == pytest.approx(0.10)


def test_tiny_grid_asian_handicaps_hand_checked() -> None:
    # home -0.5: wins when the home side wins -> win .43, lose .57, no push
    half = handicap_price(TINY, -0.5)
    assert (half.win, half.push, half.lose) == (pytest.approx(0.43), 0.0, pytest.approx(0.57))

    # home -1: win by 2+ (2-0 .15), push on margin 1 (.20+.08), lose otherwise (.57)
    whole = handicap_price(TINY, -1.0)
    assert (whole.win, whole.push, whole.lose) == (
        pytest.approx(0.15), pytest.approx(0.28), pytest.approx(0.57)
    )
    assert whole.fair_odds == pytest.approx(1 + 0.57 / 0.15)  # = 4.8, pushes refunded

    # home -0.75 = half stake on -0.5 and half on -1
    quarter = handicap_price(TINY, -0.75)
    assert quarter.win == pytest.approx(0.5 * (0.43 + 0.15))  # 0.29
    assert quarter.push == pytest.approx(0.5 * (0.0 + 0.28))  # 0.14
    assert quarter.lose == pytest.approx(0.57)
    assert quarter.fair_odds == pytest.approx(1 + 0.57 / 0.29)

    # away +1 mirrors home -1
    away = handicap_price(TINY, -1.0, "away")
    assert (away.win, away.push, away.lose) == (
        pytest.approx(0.57), pytest.approx(0.28), pytest.approx(0.15)
    )


# ------------------------------------------------------------------ structural checks


def test_grid_validation() -> None:
    with pytest.raises(ValueError):
        markets.check_grid(np.ones((3, 3)))  # does not sum to 1
    with pytest.raises(ValueError):
        markets.check_grid(np.ones((2, 3)) / 6)  # not square
    with pytest.raises(ValueError):
        markets.check_grid(np.array([[1.5, -0.5], [0.0, 0.0]]))  # negative


def test_complementary_markets_sum_to_one(real_grid: np.ndarray) -> None:
    rows = table(real_grid)
    assert sum(rows[("1x2", s, None)].probability for s in ("home", "draw", "away")) == pytest.approx(1)
    assert rows[("btts", "yes", None)].probability + rows[("btts", "no", None)].probability == pytest.approx(1)
    for line in markets.TOTAL_LINES:
        pair = rows[("total_goals_ou", "over", line)].probability + rows[("total_goals_ou", "under", line)].probability
        assert pair == pytest.approx(1)
    for team in ("home", "away"):
        for line in markets.TEAM_GOAL_LINES:
            pair = rows[(f"{team}_goals_ou", "over", line)].probability + rows[(f"{team}_goals_ou", "under", line)].probability
            assert pair == pytest.approx(1)
    for side in ("home", "away"):
        pair = rows[("clean_sheet", f"{side}_yes", None)].probability + rows[("clean_sheet", f"{side}_no", None)].probability
        assert pair == pytest.approx(1)


def test_partitions_sum_to_one(real_grid: np.ndarray) -> None:
    rows = table(real_grid)
    assert total(rows, "exact_total_goals") == pytest.approx(1)
    assert total(rows, "correct_score") == pytest.approx(1)
    assert total(rows, "winning_margin") == pytest.approx(1)
    assert total(rows, "result_btts") == pytest.approx(1)
    assert total(rows, "result_ou25") == pytest.approx(1)
    for line in markets.EH_LINES:
        assert total(rows, "eh", line=float(line)) == pytest.approx(1)


def test_double_chance_equals_sum_of_parts(real_grid: np.ndarray) -> None:
    rows = table(real_grid)
    p = lambda s: rows[("1x2", s, None)].probability  # noqa: E731
    assert rows[("double_chance", "1X", None)].probability == pytest.approx(p("home") + p("draw"))
    assert rows[("double_chance", "12", None)].probability == pytest.approx(p("home") + p("away"))
    assert rows[("double_chance", "X2", None)].probability == pytest.approx(p("draw") + p("away"))


def test_asian_handicap_zero_equals_draw_no_bet(real_grid: np.ndarray) -> None:
    rows = table(real_grid)
    h, d, a = markets.result_probs(real_grid)
    for side, p_win in (("home", h), ("away", a)):
        ah, dnb = rows[("ah", side, 0.0)], rows[("dnb", side, None)]
        assert ah.probability == pytest.approx(dnb.probability) == pytest.approx(p_win)
        assert ah.fair_odds == pytest.approx(dnb.fair_odds)
        assert dnb.fair_odds == pytest.approx((1 - d) / p_win)  # draw refunded
        assert rows[("ah_push", side, 0.0)].probability == pytest.approx(d)
    assert draw_no_bet(real_grid) == handicap_price(real_grid, 0.0)


def test_asian_handicap_properties(real_grid: np.ndarray) -> None:
    assert len(markets.AH_LINES) == 21 and markets.AH_LINES[0] == -2.5 and markets.AH_LINES[-1] == 2.5
    for line in markets.AH_LINES:
        home, away = handicap_price(real_grid, line), handicap_price(real_grid, line, "away")
        assert home.win + home.push + home.lose == pytest.approx(1)
        # the two sides of one line are mirror images
        assert (home.win, home.push, home.lose) == pytest.approx((away.lose, away.push, away.win))
        # fair odds make the bet zero-EV with pushes refunded: win*(f-1) - lose = 0
        assert home.win * (home.fair_odds - 1) - home.lose == pytest.approx(0)

    # a quarter line is the average of the two half lines either side
    for line in (-1.25, -0.25, 0.75, 1.75):
        q = handicap_price(real_grid, line)
        lo, hi = handicap_price(real_grid, line - 0.25), handicap_price(real_grid, line + 0.25)
        assert q.win == pytest.approx((lo.win + hi.win) / 2)
        assert q.push == pytest.approx((lo.push + hi.push) / 2)
        assert q.lose == pytest.approx((lo.lose + hi.lose) / 2)

    with pytest.raises(ValueError):
        handicap_price(real_grid, 0.1)


def test_probabilities_and_fair_odds_are_consistent(real_grid: np.ndarray) -> None:
    for row in all_markets(real_grid):
        assert -1e-12 <= row.probability <= 1 + 1e-12
        if row.market in ("ah", "dnb", "ah_push", "dnb_push"):
            continue  # pushes-aware prices are checked above
        if row.probability > 1e-9:
            assert row.fair_odds == pytest.approx(1 / row.probability)
    assert markets.fair_odds(0.0) is None


# ------------------------------------------------------------------ half-time markets

# Tiny first-half and second-half grids (goals 0-1; rows = home goals, columns = away goals).
HT_TINY = np.array([[0.5, 0.2], [0.2, 0.1]])  # 0-0 .5, 0-1 .2, 1-0 .2, 1-1 .1
SH_TINY = np.array([[0.6, 0.1], [0.2, 0.1]])  # 0-0 .6, 0-1 .1, 1-0 .2, 1-1 .1


def test_half_time_markets_hand_checked() -> None:
    rows = {(r.market, r.selection, r.line): r.probability for r in markets.half_time_markets(HT_TINY)}
    # HT home win only 1-0 (.2); draw 0-0 + 1-1 (.6); away 0-1 (.2)
    assert rows[("ht_1x2", "home", None)] == pytest.approx(0.2)
    assert rows[("ht_1x2", "draw", None)] == pytest.approx(0.6)
    assert rows[("ht_1x2", "away", None)] == pytest.approx(0.2)
    # over 0.5: anything but 0-0; over 1.5: only 1-1
    assert rows[("ht_goals_ou", "over", 0.5)] == pytest.approx(0.5)
    assert rows[("ht_goals_ou", "under", 0.5)] == pytest.approx(0.5)
    assert rows[("ht_goals_ou", "over", 1.5)] == pytest.approx(0.1)
    assert rows[("ht_goals_ou", "under", 1.5)] == pytest.approx(0.9)


def test_half_time_full_time_hand_checked() -> None:
    """Worked by hand: HT margin pmf {0: .6, +1: .2, -1: .2}; 2H margin pmf {0: .7, +1: .2, -1: .1}."""
    rows = {r.selection: r for r in markets.half_time_full_time(HT_TINY, SH_TINY)}
    expected = {
        # HT draw (.6): FT home needs 2H margin +1 (.2), draw 0 (.7), away -1 (.1)
        "D/H": 0.12, "D/D": 0.42, "D/A": 0.06,
        # HT home (.2): FT home unless the 2H margin is -1 (.1) -> draw; never away
        "H/H": 0.18, "H/D": 0.02, "H/A": 0.0,
        # HT away (.2): FT draw needs 2H +1 (.2); away otherwise; never home
        "A/H": 0.0, "A/D": 0.04, "A/A": 0.16,
    }
    assert set(rows) == set(markets.HTFT_SELECTIONS) and len(rows) == 9
    for sel, p in expected.items():
        assert rows[sel].probability == pytest.approx(p), sel
    assert sum(r.probability for r in rows.values()) == pytest.approx(1.0)
    assert rows["D/D"].fair_odds == pytest.approx(1 / 0.42)
    assert rows["H/A"].fair_odds is None  # impossible outcome has no price


def test_combined_grid_matches_htft_marginals_on_tiny_example() -> None:
    combined = markets.combine_halves(HT_TINY, SH_TINY)
    assert combined.shape == (3, 3) and combined.sum() == pytest.approx(1.0)
    home, draw, away = markets.result_probs(combined)
    # FT home = H/H + D/H + A/H = .18 + .12 + 0 ; draw = .02 + .42 + .04 ; away = 0 + .06 + .16
    assert (home, draw, away) == pytest.approx((0.30, 0.48, 0.22))
    assert combined[0, 0] == pytest.approx(0.5 * 0.6)  # 0-0 at FT only from 0-0 and 0-0


@pytest.fixture(scope="module")
def half_grids() -> tuple[np.ndarray, np.ndarray]:
    ht = np.asarray(create_dixon_coles_grid(0.7, 0.5, 0.07, max_goals=10).grid)
    sh = np.asarray(create_dixon_coles_grid(1.0, 0.7, -0.01, max_goals=10).grid)
    return ht, sh


def test_half_time_markets_sum_to_one(half_grids) -> None:
    rows = {(r.market, r.selection, r.line): r.probability for r in markets.half_time_markets(half_grids[0])}
    assert sum(rows[("ht_1x2", s, None)] for s in ("home", "draw", "away")) == pytest.approx(1)
    for line in markets.HT_TOTAL_LINES:
        assert rows[("ht_goals_ou", "over", line)] + rows[("ht_goals_ou", "under", line)] == pytest.approx(1)
    assert rows[("ht_goals_ou", "over", 0.5)] > rows[("ht_goals_ou", "over", 1.5)]


def test_htft_sums_to_one_and_is_consistent_with_both_halves(half_grids) -> None:
    ht, sh = half_grids
    rows = {r.selection: r.probability for r in markets.half_time_full_time(ht, sh)}
    assert len(rows) == 9 and sum(rows.values()) == pytest.approx(1.0)
    assert all(p >= 0 for p in rows.values())

    # summing over the full-time result recovers the half-time 1X2 exactly...
    h, d, a = markets.result_probs(ht)
    assert sum(rows[f"H/{x}"] for x in "HDA") == pytest.approx(h)
    assert sum(rows[f"D/{x}"] for x in "HDA") == pytest.approx(d)
    assert sum(rows[f"A/{x}"] for x in "HDA") == pytest.approx(a)

    # ...and summing over the half-time result recovers the FT 1X2 of the combined grid
    fh, fd, fa = markets.result_probs(markets.combine_halves(ht, sh))
    assert sum(rows[f"{x}/H"] for x in "HDA") == pytest.approx(fh)
    assert sum(rows[f"{x}/D"] for x in "HDA") == pytest.approx(fd)
    assert sum(rows[f"{x}/A"] for x in "HDA") == pytest.approx(fa)

    # a side leading at the break is likelier to win than to lose
    assert rows["H/H"] > rows["H/A"] and rows["A/A"] > rows["A/H"]


def test_combined_grid_is_a_valid_full_time_grid(half_grids) -> None:
    combined = markets.combine_halves(*half_grids)
    assert combined.shape == (21, 21)
    assert combined.sum() == pytest.approx(1.0) and (combined >= 0).all()
    # expected goals add across independent halves
    goals = np.arange(21)
    assert combined.sum(axis=1) @ goals == pytest.approx(
        half_grids[0].sum(axis=1) @ np.arange(11) + half_grids[1].sum(axis=1) @ np.arange(11)
    )
    all_markets(combined)  # every FT market can be priced off it too


def test_result_gap() -> None:
    assert markets.result_gap(TINY, TINY) == pytest.approx((0, 0, 0))
    # other grid: home win 1-0 .3, draw .2 + .3, away 0-1 .2  ->  (.3, .5, .2); TINY is (.43, .45, .12)
    gap = markets.result_gap(TINY, np.array([[0.2, 0.2], [0.3, 0.3]]))
    assert gap == pytest.approx((0.13, -0.05, -0.08))
    assert sum(gap) == pytest.approx(0)  # both grids sum to 1, so the gaps cancel


def test_all_markets_covers_claude_md_list(real_grid: np.ndarray) -> None:
    names = {r.market for r in all_markets(real_grid)}
    assert {
        "1x2", "double_chance", "dnb", "total_goals_ou", "exact_total_goals", "btts",
        "result_btts", "result_ou25", "home_goals_ou", "away_goals_ou", "clean_sheet",
        "win_to_nil", "winning_margin", "ah", "eh", "correct_score",
    } <= names
    rows = table(real_grid)
    assert ("correct_score", "5-5", None) in rows and ("exact_total_goals", "6+", None) in rows
    assert ("ah", "home", -2.5) in rows and ("ah", "away", 2.5) in rows
    assert ("eh", "draw", -3.0) in rows and ("eh", "home", 3.0) in rows
