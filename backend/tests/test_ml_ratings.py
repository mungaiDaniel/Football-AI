"""Elo, pi-ratings, ordered logit, ensemble weights and the rating experiment's walk-forward rules."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.ml import elo, ensemble, ordered_logit, pi_ratings
from app.ml import experiments as ex
from app.ml import markets
from app.ml import rating_experiment as rx


def league(n_seasons: int = 4, seed: int = 3) -> pd.DataFrame:
    """A small league with real strength differences, in date order, shaped like ExperimentData.df."""
    rng = np.random.default_rng(seed)
    strength = np.array([0.5, 0.3, 0.1, 0.0, -0.2, -0.4])
    rows, mid = [], 0
    for s in range(n_seasons):
        start = date(2006 + s, 8, 15)
        k = 0
        for r in range(2):
            for h in range(6):
                for a in range(6):
                    if h == a:
                        continue
                    hg = rng.poisson(np.exp(0.25 + strength[h] - strength[a] / 2))
                    ag = rng.poisson(np.exp(strength[a] - strength[h] / 2))
                    rows.append((mid, f"{2006 + s}-{2007 + s}", pd.Timestamp(start + timedelta(days=k)), h, a, hg, ag))
                    mid += 1
                    k += 1
    df = pd.DataFrame(rows, columns=["match_id", "season", "date", "home_team_id", "away_team_id", "home_goals", "away_goals"])
    df["has_dc"] = True
    df.index = pd.Index(df["match_id"].to_numpy())
    return df


# ------------------------------------------------------------------ ordered logit


def test_ordered_logit_probabilities_are_ordered_and_sum_to_one() -> None:
    m = ordered_logit.OrderedLogit(beta=1.2, c1=-0.7, d=-0.2)
    p = m.predict(np.array([-2.0, 0.0, 2.0]))
    assert np.allclose(p.sum(axis=1), 1.0) and (p > 0).all()
    assert p[0, 0] < p[1, 0] < p[2, 0] and p[0, 2] > p[1, 2] > p[2, 2]  # stronger home -> more home, fewer away
    assert m.c2 > m.c1


def test_ordered_logit_recovers_the_parameters_it_generated() -> None:
    rng = np.random.default_rng(0)
    true = ordered_logit.OrderedLogit(beta=0.9, c1=-0.8, d=0.1)
    x = rng.normal(0, 1.2, 8000)
    p = true.predict(x)
    y = np.array([rng.choice(3, p=row) for row in p])
    fit = ordered_logit.fit(x, y)
    assert fit.beta == pytest.approx(0.9, abs=0.08) and fit.c1 == pytest.approx(-0.8, abs=0.08)
    assert fit.c2 == pytest.approx(true.c2, abs=0.1)
    with pytest.raises(ValueError):
        ordered_logit.fit(x[:5], y[:5])


# ------------------------------------------------------------------ Elo


def test_goal_multiplier_and_expected_score() -> None:
    assert [elo.goal_multiplier(g) for g in (0, 1, -1, 2, -2)] == [1.0, 1.0, 1.0, 1.5, 1.5]
    assert elo.goal_multiplier(3) == pytest.approx(14 / 8) and elo.goal_multiplier(-5) == pytest.approx(2.0)
    assert elo.expected_home_score(0) == 0.5 and elo.expected_home_score(400) == pytest.approx(10 / 11)


def test_elo_moves_ratings_zero_sum_and_a_bigger_win_moves_them_more() -> None:
    home, away = np.array([1]), np.array([2])
    small = elo.final_ratings(home, away, np.array([1]), np.array([0]), k=20, home_advantage=60)
    big = elo.final_ratings(home, away, np.array([4]), np.array([0]), k=20, home_advantage=60)
    assert small[1] + small[2] == pytest.approx(3000.0) and small[1] > 1500 > small[2]
    assert big[1] - 1500 > small[1] - 1500
    draw = elo.final_ratings(home, away, np.array([1]), np.array([1]), k=20, home_advantage=60)
    assert draw[1] < 1500 < draw[2]  # with home advantage a draw is a better result for the away side


def test_elo_feature_is_recorded_before_the_update_and_ignores_the_future() -> None:
    df = league()
    args = (df["home_team_id"].to_numpy(), df["away_team_id"].to_numpy())
    x = elo.pre_match_diffs(*args, df["home_goals"].to_numpy(), df["away_goals"].to_numpy(), 20, 60)
    assert x[0] == 60.0  # first match: equal ratings, only the home advantage
    altered = df["away_goals"].to_numpy().copy()
    altered[100:] += 3  # change the results from match 100 on
    x2 = elo.pre_match_diffs(*args, df["home_goals"].to_numpy(), altered, 20, 60)
    assert np.array_equal(x[:101], x2[:101])  # nothing up to and including match 100's own prediction moves
    assert not np.array_equal(x[101:], x2[101:])


# ------------------------------------------------------------------ pi-ratings


def test_pi_expectation_is_signed_and_zero_at_zero() -> None:
    assert pi_ratings.expected_gd_vs_average(0.0) == 0.0
    assert pi_ratings.expected_gd_vs_average(3.0) == pytest.approx(9.0)  # 10^1 - 1
    assert pi_ratings.expected_gd_vs_average(-3.0) == pytest.approx(-9.0)
    assert pi_ratings.damped_error(0.0) == 0.0 and pi_ratings.damped_error(9.0) == pytest.approx(3.0)


def test_pi_ratings_learn_who_is_strong_and_never_peek() -> None:
    df = league()
    args = (df["home_team_id"].to_numpy(), df["away_team_id"].to_numpy(), df["home_goals"].to_numpy(), df["away_goals"].to_numpy())
    x = pi_ratings.pre_match_expected_gd(*args, lam=0.05, gamma=0.7)
    assert x[0] == 0.0
    late = df["date"] > df["date"].iloc[-1] - pd.Timedelta(days=200)
    strong_home = (df["home_team_id"] == 0) & (df["away_team_id"] == 5) & late
    weak_home = (df["home_team_id"] == 5) & (df["away_team_id"] == 0) & late
    assert x[strong_home.to_numpy()].mean() > x[weak_home.to_numpy()].mean()
    g = df["away_goals"].to_numpy().copy()
    g[200:] += 4
    x2 = pi_ratings.pre_match_expected_gd(args[0], args[1], args[2], g, 0.05, 0.7)
    assert np.array_equal(x[:201], x2[:201])


# ------------------------------------------------------------------ ensemble


def test_weights_sit_on_the_simplex_and_favour_the_better_forecaster() -> None:
    rng = np.random.default_rng(1)
    truth = rng.dirichlet([4, 2, 3], 3000)
    y = np.array([rng.choice(3, p=p) for p in truth])
    good = truth
    bad = np.full_like(truth, 1 / 3)
    w = ensemble.fit_weights([good, bad], y)
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all() and w[0] > 0.8
    assert ensemble.fit_weights([good], y).tolist() == [1.0]
    assert np.allclose(ensemble.equal_weights(3), 1 / 3)
    b = ensemble.blend([good, bad], np.array([0.5, 0.5]))
    assert np.allclose(b.sum(axis=1), 1.0) and ensemble.log_loss(b, y) > ensemble.log_loss(good, y)
    with pytest.raises(ValueError):
        ensemble.fit_weights([good, bad], y[:0])


# ------------------------------------------------------------------ rating experiment rules


def test_pseudo_grid_reads_back_as_the_1x2_forecast() -> None:
    p = np.array([0.5, 0.3, 0.2])
    assert markets.result_probs(rx.pseudo_grid(p)) == pytest.approx(tuple(p))


def test_walk_forward_forecasts_do_not_change_when_only_later_results_change() -> None:
    df = league(n_seasons=4)
    seasons = ["2008-2009"]
    x = rx.feature(df, "elo", 20.0, 60.0)
    base = rx.walk_forward_logit(df, x, seasons)
    season = df[df["season"] == "2008-2009"]
    cut = season["date"].iloc[len(season) // 2]
    changed = df.copy()
    later = changed["date"] >= cut  # rewrite every result from mid-season on
    changed.loc[later, "home_goals"] = changed.loc[later, "home_goals"] + 5
    again = rx.walk_forward_logit(changed, rx.feature(changed, "elo", 20.0, 60.0), seasons)
    before = [m for m in base if df.loc[m, "date"] <= cut]
    assert len(before) > 30
    for m in before:  # forecasts made before the first changed result are identical
        assert np.allclose(base[m], again[m])
    assert any(not np.allclose(base[m], again[m]) for m in base if df.loc[m, "date"] > cut)
    assert all(p.shape == (3,) and p.sum() == pytest.approx(1.0) for p in base.values())


def test_tuning_and_selection_refuse_the_validation_seasons() -> None:
    df = league()
    with pytest.raises(ex.ExperimentError):
        rx.tune(df, "elo", ex.SELECTION_SEASONS + ex.VALIDATION_SEASONS)
    with pytest.raises(ex.ExperimentError):
        rx.run_selection(None, None, ex.VALIDATION_SEASONS)  # type: ignore[arg-type]


def test_candidates_need_more_than_one_standard_error_and_come_best_first() -> None:
    def v(name: str, rps: float, diff: float | None, se: float = 0.001) -> ex.Variant:
        return ex.Variant(name, None, {"rps": rps}, {}, vs_base=None if diff is None else {"diff": diff, "se": se, "n": 10})

    out = rx.candidates([v("base", 0.2, None), v("a", 0.198, 0.002), v("b", 0.197, 0.0015), v("c", 0.199, 0.0005)])
    assert [x.name for x in out] == ["b", "a"]
