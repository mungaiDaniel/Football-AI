"""The second-stage feature model: rho recovery, no look-ahead, the offset fit, grids."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from app.core.config import settings
from app.ml import feature_model as fm
from app.ml import markets
from app.ml.dixon_coles import DixonColesModel
from test_ml_dixon_coles import CUTOFF, synthetic_matches

# ------------------------------------------------------------------ rho and grids


@pytest.fixture(scope="module")
def dc() -> DixonColesModel:
    return DixonColesModel(min_team_matches=10).fit(synthetic_matches(), CUTOFF)


def test_rho_is_recovered_exactly_from_a_stored_grid(dc: DixonColesModel) -> None:
    for home, away in (("Strong", "Weak"), ("Mid1", "Mid2"), ("Weak", "Strong")):
        p = dc.predict(home, away)
        assert fm.recover_rho(p.grid, p.exp_home_goals, p.exp_away_goals) == pytest.approx(dc._rho, abs=1e-4)


def test_grid_from_the_same_means_and_rho_is_the_dixon_coles_grid(dc: DixonColesModel) -> None:
    p = dc.predict("Strong", "Weak")
    rho = fm.recover_rho(p.grid, p.exp_home_goals, p.exp_away_goals)
    rebuilt = fm.build_grid(p.exp_home_goals, p.exp_away_goals, rho, settings.MAX_GOALS)
    assert rebuilt == pytest.approx(p.grid, abs=1e-4)
    assert rebuilt.shape == (settings.MAX_GOALS + 1,) * 2 and rebuilt.sum() == pytest.approx(1.0, abs=1e-6)


def test_rho_is_clamped_like_the_live_model_does(dc: DixonColesModel) -> None:
    original = dc._rho
    try:
        dc._rho = -0.95  # invalid for lambdas above ~1.05
        p = dc.predict("Strong", "Weak")
        live_rho = fm.recover_rho(p.grid, p.exp_home_goals, p.exp_away_goals)
        assert fm.valid_rho(-0.95, p.exp_home_goals, p.exp_away_goals) == pytest.approx(live_rho, abs=1e-4)
        grid = fm.build_grid(p.exp_home_goals, p.exp_away_goals, -0.95, settings.MAX_GOALS)
        assert (grid >= 0).all()  # never an error, never a negative probability
    finally:
        dc._rho = original


# ------------------------------------------------------------------ rolling form (no look-ahead)


def form(day, home, away, fh, fa, **kw):
    return fm.rolling_form(np.array(day, float), np.array(home), np.array(away),
                           np.array(fh, float), np.array(fa, float), **kw)


def test_form_is_zero_before_any_history_and_uses_only_earlier_days() -> None:
    f = form([0, 7, 14], [1, 1, 1], [2, 2, 2], [3.0, 3.0, 3.0], [0.5, 0.5, 0.5])
    assert f["att_h"][0] == 0 and f["def_h"][0] == 0  # nothing known yet
    assert f["att_h"][1] > 0 > f["def_h"][1]  # team 1 scored a lot and conceded little
    # changing the LAST match must not change any earlier row
    g = form([0, 7, 14], [1, 1, 1], [2, 2, 2], [3.0, 3.0, 99.0], [0.5, 0.5, 99.0])
    assert g["att_h"][:2] == pytest.approx(f["att_h"][:2]) and g["def_a"][:2] == pytest.approx(f["def_a"][:2])


def test_same_day_matches_do_not_see_each_other() -> None:
    f = form([0, 0], [1, 3], [2, 4], [5.0, 0.1], [0.0, 0.0])
    assert f["att_h"].tolist() == [0.0, 0.0]


def test_missing_metric_values_are_skipped_not_zero() -> None:
    f = form([0, 7, 14], [1, 1, 1], [2, 2, 2], [2.0, np.nan, 2.0], [1.0, np.nan, 1.0])
    # row 1 has only match 0 to learn from; the NaN match 1 is invisible to row 2 as well
    assert f["att_h"][1] == pytest.approx(f["att_h"][2], abs=0.05)
    assert np.isfinite(f["att_h"]).all()


def test_attack_and_defence_signs_follow_the_data() -> None:
    # team 1 is strong at home and away; team 2 weak
    day, home, away = [0, 7, 14, 21, 28, 35], [1, 2, 1, 2, 1, 2], [2, 1, 2, 1, 2, 1]
    fh = [2.5, 0.4, 2.5, 0.4, 2.5, 0.4]
    fa = [0.4, 2.5, 0.4, 2.5, 0.4, 2.5]
    f = form(day, home, away, fh, fa)
    assert f["att_h"][4] > 0 and f["def_h"][4] < 0  # team 1 at home
    assert f["att_a"][4] < 0 and f["def_a"][4] > 0  # team 2 away


def test_older_games_count_less() -> None:
    recent = form([0, 300, 330], [1, 1, 1], [2, 2, 2], [4.0, 0.2, 0.2], [1.0, 1.0, 1.0])
    stale = form([0, 30, 330], [1, 1, 1], [2, 2, 2], [4.0, 0.2, 0.2], [1.0, 1.0, 1.0])
    assert recent["att_h"][2] < stale["att_h"][2] + 10  # sanity: finite
    old_big = form([0, 330], [1, 1], [2, 2], [4.0, 1.0], [1.0, 1.0])
    new_big = form([320, 330], [1, 1], [2, 2], [4.0, 1.0], [1.0, 1.0])
    assert new_big["att_h"][1] > old_big["att_h"][1]  # the same big game matters more when recent


# ------------------------------------------------------------------ the stage-2 model


def make_frame(n: int = 1500, seed: int = 3, wind_effect: float = 0.0) -> pd.DataFrame:
    """Matches whose goals come from lambda, optionally scaled by a wind effect lambda knows nothing about."""
    rng = np.random.default_rng(seed)
    lam_h = rng.uniform(0.9, 2.2, n)
    lam_a = rng.uniform(0.7, 1.8, n)
    wind = rng.normal(15, 6, n)
    scale = np.exp(wind_effect * (wind - 15) / 6)
    df = pd.DataFrame({
        "lam_h": lam_h, "lam_a": lam_a, "rho": -0.05,
        "home_goals": rng.poisson(lam_h * scale), "away_goals": rng.poisson(lam_a * scale),
        "home_team_id": rng.integers(1, 9, n), "away_team_id": rng.integers(9, 17, n),
        "wind_kmh": wind, "temperature_c": rng.normal(10, 5, n), "rain_mm": rng.exponential(0.3, n),
        "rest_h": rng.integers(2, 9, n).astype(float), "rest_a": rng.integers(2, 9, n).astype(float),
        "euro_h": 0.0, "euro_a": 0.0, "h2h_n": 3, "h2h_ppg_h": 1.4, "h2h_ppg_a": 1.3,
        "h2h_gdpg_h": 0.0, "h2h_gdpg_a": 0.0,
        "xg_att_h": 0.0, "xg_att_a": 0.0, "xg_def_h": 0.0, "xg_def_a": 0.0,
        "sot_att_h": 0.0, "sot_att_a": 0.0, "sot_def_h": 0.0, "sot_def_a": 0.0,
    })
    for side in "ha":
        for col in ("miss_att", "miss_def", "gk_changed", "scorer_missing"):
            df[f"{col}_{side}"] = 0.0
        for sig in fm.NEWS_SIGNALS:
            df[f"news_{sig}_{side}"] = 0.0
            df[f"newsc_{sig}_{side}"] = 0.0
    df.index = np.arange(1000, 1000 + n)
    return df


def test_with_no_real_effect_the_model_stays_close_to_dixon_coles() -> None:
    df = make_frame()
    model = fm.FeatureModel((), alpha=fm.ALPHA).fit(df)
    mu_h, mu_a = model.means(df)
    assert mu_h == pytest.approx(df["lam_h"].to_numpy(), rel=0.12)
    assert mu_h.mean() == pytest.approx(df["lam_h"].mean(), rel=0.03)
    assert mu_a.mean() == pytest.approx(df["lam_a"].mean(), rel=0.03)


def test_a_planted_wind_effect_is_found_and_has_the_right_sign() -> None:
    df = make_frame(n=4000, wind_effect=-0.15)  # windy days mean fewer goals
    base = fm.FeatureModel((), alpha=0.01).fit(df)
    windy = fm.FeatureModel(("weather",), alpha=0.01).fit(df)
    coefs = windy.coefficients()["h"]
    assert coefs["wind"] < -0.05 and abs(coefs["temp"]) < 0.04
    # the weather model fits the data better than plain lambda, on the data it was fitted to
    def nll(model: fm.FeatureModel) -> float:
        mu_h, mu_a = model.means(df)
        return float((mu_h - df["home_goals"] * np.log(mu_h)).sum() + (mu_a - df["away_goals"] * np.log(mu_a)).sum())
    assert nll(windy) < nll(base) - 5


def test_a_huge_penalty_collapses_to_dixon_coles() -> None:
    df = make_frame(wind_effect=-0.3)
    model = fm.FeatureModel(("weather", "rest", "h2h", "home_adv"), alpha=1e6).fit(df)
    mu_h, mu_a = model.means(df)
    # the unpenalised intercept may still shift the overall level (this data is windier than
    # lambda knows), but no feature may bend any single match away from that level
    for mu, lam in ((mu_h, df["lam_h"].to_numpy()), (mu_a, df["lam_a"].to_numpy())):
        ratio = mu / lam
        assert ratio.std() / ratio.mean() < 0.01


def test_offset_trick_equals_a_direct_poisson_fit_with_offset() -> None:
    """y/lambda with weight lambda must give the same coefficients as maximising the offset likelihood."""
    df = make_frame(n=1200, wind_effect=-0.2)
    model = fm.FeatureModel(("weather",), alpha=1e-9).fit(df)
    x, names = fm.design(df, ("weather",), "h", model._teams)
    x = (x - x.mean(0)) / x.std(0)
    y, lam = df["home_goals"].to_numpy(float), df["lam_h"].to_numpy(float)

    def nll(w):
        mu = lam * np.exp(w[0] + x @ w[1:])
        return (mu - y * np.log(mu)).sum()

    best = minimize(nll, np.zeros(1 + x.shape[1]), method="BFGS", options={"gtol": 1e-8})
    ours = np.array(list(model.coefficients()["h"].values()))
    assert ours == pytest.approx(best.x[1:], abs=2e-3)


def test_grids_are_valid_distributions_and_equal_dc_when_means_are_unchanged() -> None:
    df = make_frame(n=300)
    model = fm.FeatureModel((), alpha=1e6).fit(df)  # coefficients ~ 0 -> mu ~ lambda
    sub = df.iloc[:5]
    grids = model.predict_grids(sub)
    assert list(grids) == list(sub.index)
    for mid, g in grids.items():
        assert g.shape == (settings.MAX_GOALS + 1,) * 2 and g.sum() == pytest.approx(1.0, abs=1e-6) and (g >= 0).all()
        row = sub.loc[mid]
        assert g == pytest.approx(fm.build_grid(row.lam_h, row.lam_a, row.rho, settings.MAX_GOALS), abs=0.01)
    h, d, a = markets.result_probs(grids[sub.index[0]])
    assert h + d + a == pytest.approx(1.0, abs=1e-6)


def test_missing_weather_is_filled_not_fatal() -> None:
    df = make_frame(n=400)
    df.loc[df.index[:40], ["temperature_c", "rain_mm", "wind_kmh"]] = np.nan
    model = fm.FeatureModel(("weather",)).fit(df)
    mu_h, _ = model.means(df)
    assert np.isfinite(mu_h).all()


def test_bad_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown feature groups"):
        fm.FeatureModel(("astrology",))
    with pytest.raises(ValueError, match="too few"):
        fm.FeatureModel(()).fit(make_frame(n=20))


def test_every_group_builds_a_design_matrix_with_named_columns() -> None:
    df = make_frame(n=200)
    for side in ("h", "a"):
        x, names = fm.design(df, tuple(fm.GROUPS), side, sorted(df["home_team_id"].unique()))
        assert x.shape == (200, len(names)) and names[0] == f"log_lambda_{side}"
        assert {"xg_att_own", "sot_def_opp", "rest_diff", "euro_own", "h2h_ppg", "temp", "rain", "wind",
                "miss_att_own", "miss_def_opp", "scorer_missing_own", "gk_changed_opp",
                "news_manager_pressure_own", "news_overall_tone_opp", "newsc_manager_pressure_own"} <= set(names)
        assert sum(n.startswith("home_adv_") for n in names) == 8
    # rest difference is own minus opponent, from each side's own view
    xh, nh = fm.design(df, ("rest",), "h", [])
    xa, na = fm.design(df, ("rest",), "a", [])
    assert xh[:, nh.index("rest_diff")] == pytest.approx(-xa[:, na.index("rest_diff")])
