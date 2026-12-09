"""Scoring tests: hand-worked numbers wherever possible."""

from datetime import date

import numpy as np
import pytest
from penaltyblog.models import create_dixon_coles_grid

from app.ml import evaluation as ev
from app.ml import markets

# 2x2 grid, rows = home goals, columns = away goals. home win = [1,0] = .3, draw = .4 + .2, away = .1
TINY = np.array([[0.4, 0.1], [0.3, 0.2]])


def record(grid=TINY, hg=1, ag=0, odds=None, d=date(2024, 1, 1), match_id=1, season="2023-2024"):
    return ev.MatchRecord(match_id, d, season, hg, ag, grid, odds or {})


@pytest.fixture(scope="module")
def real_grid() -> np.ndarray:
    return np.asarray(create_dixon_coles_grid(1.6, 1.1, -0.05, max_goals=10).grid)


# ------------------------------------------------------------------ 1X2 scores


def test_rps_hand_checked() -> None:
    p = np.array([[0.5, 0.3, 0.2]])
    # home win: cumulative forecast (.5, .8) vs (1, 1) -> 1/2 * (.25 + .04)
    assert ev.rps_each(p, np.array([0]))[0] == pytest.approx(0.145)
    # away win: (.5, .8) vs (0, 0) -> 1/2 * (.25 + .64)
    assert ev.rps_each(p, np.array([2]))[0] == pytest.approx(0.445)
    # perfect forecast
    assert ev.rps_each(np.array([[0.0, 1.0, 0.0]]), np.array([1]))[0] == pytest.approx(0.0)
    # uniform forecast, draw: (1/3, 2/3) vs (0, 1) -> 1/2 * (1/9 + 1/9)
    assert ev.rps_each(np.full((1, 3), 1 / 3), np.array([1]))[0] == pytest.approx(1 / 9)


def test_rps_respects_ordering() -> None:
    """Predicting a draw when the home side wins is closer than predicting an away win."""
    outcome = np.array([0])
    near = ev.rps_each(np.array([[0.0, 1.0, 0.0]]), outcome)[0]
    far = ev.rps_each(np.array([[0.0, 0.0, 1.0]]), outcome)[0]
    assert near < far


def test_log_loss_brier_accuracy_hand_checked() -> None:
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    y = np.array([0, 0])
    s = ev.score_1x2(p, y)
    assert s["n"] == 2
    assert s["log_loss"] == pytest.approx((-np.log(0.5) - np.log(0.2)) / 2)
    # brier: (.5-1)^2+.3^2+.2^2 = .38 ; (.2-1)^2+.3^2+.5^2 = .98
    assert s["brier"] == pytest.approx((0.38 + 0.98) / 2)
    assert s["accuracy"] == pytest.approx(0.5)  # first forecast right, second picks away
    assert ev.score_1x2(p[:1], y[:1])["rps_se"] == 0.0  # one match: no spread


def test_score_requires_forecasts() -> None:
    with pytest.raises(ValueError):
        ev.score_1x2(np.empty((0, 3)), np.array([], dtype=int))


def test_paired_difference() -> None:
    mean, se = ev.paired_difference(np.array([0.2, 0.3, 0.4]), np.array([0.1, 0.1, 0.1]))
    assert mean == pytest.approx(0.2)
    assert se == pytest.approx(np.std([0.1, 0.2, 0.3], ddof=1) / np.sqrt(3))


def test_log_loss_never_infinite() -> None:
    assert np.isfinite(ev.log_loss_each(np.array([[1.0, 0.0, 0.0]]), np.array([1]))[0])
    assert np.isfinite(ev.binary_log_loss(np.array([0.0]), np.array([1.0])))


# ------------------------------------------------------------------ two-way markets


def test_binary_log_loss_with_fractional_target() -> None:
    # target 0.5 (a half win) against p=.5 is ln 2
    assert ev.binary_log_loss(np.array([0.5]), np.array([0.5])) == pytest.approx(np.log(2))
    assert ev.binary_log_loss(np.array([0.8, 0.8]), np.array([1.0, 0.0])) == pytest.approx(
        (-np.log(0.8) - np.log(0.2)) / 2
    )


def test_settle_handicap_hand_checked() -> None:
    win = ev.settle_handicap(2, 1, -0.5, "home")  # margin +1 beats -0.5
    assert (win.win, win.push, win.lose) == pytest.approx((1, 0, 0))
    push = ev.settle_handicap(2, 1, -1.0, "home")  # margin +1 on -1.0: refund
    assert (push.win, push.push, push.lose) == pytest.approx((0, 1, 0))
    half_win = ev.settle_handicap(2, 1, -0.75, "home")  # halves -0.5 (win) and -1.0 (push)
    assert (half_win.win, half_win.push, half_win.lose) == pytest.approx((0.5, 0.5, 0))
    half_loss = ev.settle_handicap(1, 1, -0.25, "home")  # halves 0 (push) and -0.5 (lose)
    assert (half_loss.win, half_loss.push, half_loss.lose) == pytest.approx((0, 0.5, 0.5))
    away = ev.settle_handicap(2, 1, -0.75, "away")  # the same bet from the other side
    assert (away.win, away.push, away.lose) == pytest.approx((0, 0.5, 0.5))
    assert ev.settle_handicap(7, 0, 0.0, "home").win == pytest.approx(1)  # large margin fits the grid


def test_handicap_cover_prob_refunds_pushes() -> None:
    assert ev.handicap_cover_prob(markets.HandicapPrice(0.3, 0.4, 0.3)) == pytest.approx(0.5)
    assert ev.handicap_cover_prob(markets.HandicapPrice(0.6, 0.2, 0.2)) == pytest.approx(0.75)
    assert ev.handicap_cover_prob(markets.HandicapPrice(0.0, 1.0, 0.0)) == pytest.approx(0.5)


def test_over25_prob(real_grid) -> None:
    totals = markets.total_pmf(real_grid)
    assert ev.over25_prob(real_grid) == pytest.approx(1 - totals[:3].sum())


def test_market_probs() -> None:
    p = ev.market_probs([2.0, 3.5, 4.0], "basic")
    assert sum(p) == pytest.approx(1.0)
    assert p[0] == pytest.approx((1 / 2.0) / (1 / 2.0 + 1 / 3.5 + 1 / 4.0))
    assert ev.market_probs([2.0, 3.5, 4.0], "power") is not None
    assert ev.market_probs([1.0, 3.5], "power") is None  # odds of 1.0 or less are unusable
    assert ev.market_probs([2.2, 2.2], "basic") is None  # booksum 0.91: negative margin, bad data
    assert ev.market_probs([1.5, 1.5], "basic") == pytest.approx((0.5, 0.5))  # 33% margin is usable


def _two_way_records(real_grid):
    over_odds = ev.Quote((1.9, 1.95), "closing")
    return [
        record(real_grid, 3, 1, {("avg", "ou25"): over_odds}, match_id=1),  # over
        record(real_grid, 0, 1, {("avg", "ou25"): over_odds}, match_id=2),  # under
        record(real_grid, 2, 0, {}, match_id=3),  # no odds: ignored
    ]


def test_score_two_way_ou25(real_grid) -> None:
    res = ev.score_two_way(_two_way_records(real_grid), "ou25", "avg", "basic")
    assert res["n"] == 2
    p = ev.over25_prob(real_grid)
    assert res["model_log_loss"] == pytest.approx((-np.log(p) - np.log(1 - p)) / 2)
    mp = (1 / 1.9) / (1 / 1.9 + 1 / 1.95)
    assert res["market_log_loss"] == pytest.approx((-np.log(mp) - np.log(1 - mp)) / 2)
    assert ev.score_two_way([record()], "ou25", "avg") is None


def test_score_two_way_asian_handicap_skips_full_push(real_grid) -> None:
    quote = ev.Quote((1.95, 1.95), "closing", line=-1.0)
    records = [record(real_grid, 2, 1, {("avg", "ah"): quote}, match_id=1),  # push: skipped
               record(real_grid, 3, 0, {("avg", "ah"): quote}, match_id=2)]  # home covers
    res = ev.score_two_way(records, "ah", "avg", "basic")
    assert res["n"] == 1
    p = ev.handicap_cover_prob(markets.handicap_price(real_grid, -1.0, "home"))
    assert res["model_log_loss"] == pytest.approx(-np.log(p))
    assert res["market_log_loss"] == pytest.approx(-np.log(0.5))


# ------------------------------------------------------------------ calibration


def test_calibration_bins_hand_checked() -> None:
    bins = ev.calibration_bins(np.array([0.05, 0.15, 0.95, 0.95, 1.0]), np.array([0, 1, 1, 0, 1]))
    by_low = {round(b["low"], 1): b for b in bins}
    assert set(by_low) == {0.0, 0.1, 0.9}  # empty buckets omitted; p = 1.0 falls in the top bucket
    assert by_low[0.0]["n"] == 1 and by_low[0.0]["observed"] == 0
    assert by_low[0.1]["observed"] == 1
    top = by_low[0.9]
    assert top["n"] == 3 and top["observed"] == pytest.approx(2 / 3)
    assert top["mean_forecast"] == pytest.approx((0.95 + 0.95 + 1.0) / 3)
    assert sum(b["n"] for b in bins) == 5


def test_calibration_of_a_calibrated_forecaster(real_grid) -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    hits = rng.uniform(0, 1, 20000) < p
    for b in ev.calibration_bins(p, hits):
        assert b["observed"] == pytest.approx(b["mean_forecast"], abs=0.05)


# ------------------------------------------------------------------ model vs market


def _fair_with_margin(probs, margin=1.05):
    return tuple(1.0 / (p * margin) for p in probs)


def test_market_equal_to_model_gives_zero_difference(real_grid) -> None:
    probs = markets.result_probs(real_grid)
    q = ev.Quote(_fair_with_margin(probs), "closing")
    records = [record(real_grid, hg, ag, {("avg", "1x2"): q}, match_id=i)
               for i, (hg, ag) in enumerate([(2, 1), (0, 0), (1, 3), (1, 0)])]
    res = ev.score_1x2_vs_market(records, "avg", "basic")
    assert res["rps_diff"] == pytest.approx(0, abs=1e-9)
    assert res["model"]["rps"] == pytest.approx(res["market"]["rps"])
    assert res["closing_share"] == 1.0
    assert ev.score_1x2_vs_market([record()], "avg") is None  # no prices


def test_a_better_forecaster_has_lower_rps(real_grid) -> None:
    probs = markets.result_probs(real_grid)
    bad = ev.Quote(_fair_with_margin((1 / 3, 1 / 3, 1 / 3)), "pre")
    records = [record(real_grid, 2, 0, {("avg", "1x2"): bad}, match_id=i) for i in range(30)]
    res = ev.score_1x2_vs_market(records, "avg", "basic")
    assert probs[0] > 1 / 3
    assert res["rps_diff"] < 0 and res["closing_share"] == 0.0  # home wins; model favours home


def test_rps_by_season(real_grid) -> None:
    q = ev.Quote(_fair_with_margin(markets.result_probs(real_grid)), "closing")
    records = [record(real_grid, 1, 0, {("avg", "1x2"): q}, match_id=1, season="2022-2023"),
               record(real_grid, 1, 0, {("avg", "1x2"): q}, match_id=2, season="2023-2024")]
    out = ev.rps_by_season(records, "avg", "basic")
    assert [s["season"] for s in out] == ["2022-2023", "2023-2024"] and all(s["n"] == 1 for s in out)


# ------------------------------------------------------------------ value bets


def test_value_bets_1x2_hand_checked() -> None:
    # model probabilities (home, draw, away) = (.3, .6, .1); score 1-0 so home wins
    odds = ev.Quote((4.0, 1.5, 12.0), "closing")  # returns 1.2, 0.9, 1.2 -> bet home and away
    bets = ev.value_bets([record(odds={("avg", "1x2"): odds})], "avg", 0.0, ("1x2",))
    assert [(b["selection"], round(b["expected_return"], 6), b["profit"]) for b in bets] == [
        ("home", 1.2, 3.0), ("away", 1.2, -1.0)]
    # a 25% threshold needs a return above 1.25: no bets
    assert ev.value_bets([record(odds={("avg", "1x2"): odds})], "avg", 0.25, ("1x2",)) == []
    # prices a hair under fair give a return just below 1.0 (no bet); a hair over, just above (bet)
    under = ev.Quote((0.999 / 0.3, 0.999 / 0.6, 0.999 / 0.1), "closing")
    over = ev.Quote((1.001 / 0.3, 1.001 / 0.6, 1.001 / 0.1), "closing")
    assert ev.value_bets([record(odds={("avg", "1x2"): under})], "avg", 0.0, ("1x2",)) == []
    assert len(ev.value_bets([record(odds={("avg", "1x2"): over})], "avg", 0.0, ("1x2",))) == 3


def test_value_bets_asian_handicap_pushes_and_half_results() -> None:
    # TINY margin pmf: +1 .3, 0 .6, -1 .1.  Home -1.0: win 0, push .3, lose .7 -> return .3 * 1 = .3
    # Away +1.0 side: win .7, push .3.  At odds 2.0: return .7*2 + .3 = 1.7 -> a bet
    quote = ev.Quote((2.0, 2.0), "closing", line=-1.0)
    bets = ev.value_bets([record(hg=2, ag=1, odds={("avg", "ah"): quote})], "avg", 0.0, ("ah",))
    assert len(bets) == 1 and bets[0]["selection"] == "away -1.00"  # labelled with the home line
    # 2-1 on home -1.0 is a push: the away bet is refunded, profit 0
    assert bets[0]["profit"] == pytest.approx(0.0)
    assert bets[0]["expected_return"] == pytest.approx(1.7)


def test_value_bets_over_under_settle_both_ways(real_grid) -> None:
    quote = ev.Quote((100.0, 100.0), "closing")  # silly prices: both sides look like value
    over = ev.value_bets([record(real_grid, 2, 1, {("avg", "ou25"): quote})], "avg", 0.0, ("ou25",))
    assert {b["selection"]: b["profit"] for b in over} == {"over": 99.0, "under": -1.0}
    under = ev.value_bets([record(real_grid, 1, 1, {("avg", "ou25"): quote})], "avg", 0.0, ("ou25",))
    assert {b["selection"]: b["profit"] for b in under} == {"over": -1.0, "under": 99.0}


def test_unusable_quotes_are_ignored(real_grid) -> None:
    bad = ev.Quote((1.0, 5.0, 5.0), "closing")
    assert ev.value_bets([record(real_grid, odds={("avg", "1x2"): bad})], "avg", 0.0) == []
    assert ev.value_bets([record(real_grid, odds={("max", "1x2"): ev.Quote((9.0, 9.0, 9.0), "pre")})],
                         "avg", 0.0) == []  # other bookmaker's prices are not used


def test_summarise_bets() -> None:
    assert ev.summarise_bets([])["roi"] is None and ev.summarise_bets([])["bets"] == 0
    bets = [{"profit": 1.5, "odds": 2.5}, {"profit": -1.0, "odds": 3.0}, {"profit": -1.0, "odds": 2.0},
            {"profit": 3.0, "odds": 4.0}]
    s = ev.summarise_bets(bets)
    assert s["bets"] == 4 and s["profit"] == pytest.approx(2.5) and s["roi"] == pytest.approx(0.625)
    assert s["win_rate"] == pytest.approx(0.5) and s["avg_odds"] == pytest.approx(2.875)
    assert s["roi_se"] == pytest.approx(np.std([1.5, -1, -1, 3], ddof=1) / 2)


def test_profit_curve_is_cumulative_by_day() -> None:
    d1, d2 = date(2024, 1, 1), date(2024, 1, 8)
    curve = ev.profit_curve([{"date": d1, "profit": 2.0}, {"date": d1, "profit": -1.0}, {"date": d2, "profit": -1.0}])
    assert curve == [["2024-01-01", 1.0, 2], ["2024-01-08", 0.0, 3]]
    assert ev.profit_curve([]) == []


def test_betting_report_structure(real_grid) -> None:
    quote = ev.Quote((100.0, 100.0, 100.0), "closing")
    records = [record(real_grid, 1, 0, {("avg", "1x2"): quote}, match_id=i) for i in range(3)]
    report = ev.betting_report(records, "avg")
    assert set(report["thresholds"]) == {"0.0", "0.02", "0.05"}
    zero = report["thresholds"]["0.0"]
    assert zero["bets"] == 9 and zero["by_market"]["1x2"]["bets"] == 9 and zero["by_market"]["ah"]["bets"] == 0
    assert zero["by_season"]["2023-2024"]["bets"] == 9
    assert report["profit_curve"][-1][2] == 9


# ------------------------------------------------------------------ verdict


@pytest.mark.parametrize(
    "model, market, n, roi, expected",
    [
        (0.19, 0.20, 600, 0.02, True),   # beats market, profitable, enough bets
        (0.21, 0.20, 600, 0.02, False),  # RPS worse
        (0.19, 0.20, 600, -0.01, False),  # losing money
        (0.19, 0.20, 499, 0.02, False),  # too few bets
        (0.19, 0.20, 500, 0.02, True),   # exactly 500 is enough
        (0.19, 0.19, 600, 0.02, False),  # a tie is not "beating"
        (0.19, 0.20, 0, None, False),    # no bets at all
        (0.19, 0.20, 600, 0.0, False),   # break-even is not positive
    ],
)
def test_verdict_rule(model, market, n, roi, expected) -> None:
    v = ev.verdict(model, market, {"bets": n, "roi": roi})
    assert v["passed"] is expected and v["label"] == ("PASS" if expected else "FAIL")
