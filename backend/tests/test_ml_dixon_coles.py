from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from penaltyblog.models import DixonColesGoalModel, dixon_coles_weights

from app.core.config import settings
from app.ml import markets
from app.ml.dixon_coles import ConvergenceError, DixonColesModel, HalfTimeModels

CUTOFF = date(2024, 6, 1)
TRUE_ATTACK = {"Strong": 0.5, "Good": 0.25, "Mid1": 0.0, "Mid2": 0.0, "Poor": -0.25, "Weak": -0.5}
TRUE_DEFENCE = {"Strong": -0.4, "Good": -0.2, "Mid1": 0.0, "Mid2": 0.0, "Poor": 0.2, "Weak": 0.4}
HOME_ADV = 0.25


def synthetic_matches(seasons: int = 4, seed: int = 7) -> pd.DataFrame:
    """Double round-robin seasons of Poisson goals from known team strengths."""
    rng = np.random.default_rng(seed)
    teams = list(TRUE_ATTACK)
    rows = []
    start = CUTOFF - timedelta(days=365 * seasons)
    day = 0
    for _ in range(seasons):
        for home in teams:
            for away in teams:
                if home == away:
                    continue
                lam_h = np.exp(HOME_ADV + TRUE_ATTACK[home] + TRUE_DEFENCE[away] + 0.1)
                lam_a = np.exp(TRUE_ATTACK[away] + TRUE_DEFENCE[home] + 0.1)
                rows.append(
                    (start + timedelta(days=day % 360), home, away, rng.poisson(lam_h), rng.poisson(lam_a))
                )
                day += 1
    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return synthetic_matches()


@pytest.fixture(scope="module")
def model(data: pd.DataFrame) -> DixonColesModel:
    return DixonColesModel(min_team_matches=10).fit(data, CUTOFF)


def test_fit_converges_and_recovers_structure(model: DixonColesModel) -> None:
    assert model.fit_info["converged"] is True
    assert model.fit_info["n_teams"] == 6
    assert model.fit_info["n_matches"] == 4 * 30
    assert model.fit_info["home_advantage"] > 0.05  # true value 0.25
    assert -1 < model.fit_info["rho"] < 1

    strong_vs_weak = model.predict("Strong", "Weak")
    weak_vs_strong = model.predict("Weak", "Strong")
    assert strong_vs_weak.exp_home_goals > weak_vs_strong.exp_home_goals
    h, _, a = markets.result_probs(strong_vs_weak.grid)
    assert h > 0.6 > a


def test_grid_shape_and_normalisation(model: DixonColesModel) -> None:
    pred = model.predict("Mid1", "Mid2")
    n = settings.MAX_GOALS + 1
    assert pred.grid.shape == (n, n)
    assert pred.grid.sum() == pytest.approx(1.0)
    assert (pred.grid >= 0).all()
    assert pred.thin_teams == ()
    # the grid's mean goals sit close to the model's goal rates
    goals = np.arange(n)
    assert (pred.grid.sum(axis=1) @ goals) == pytest.approx(pred.exp_home_goals, rel=0.05)
    assert (pred.grid.sum(axis=0) @ goals) == pytest.approx(pred.exp_away_goals, rel=0.05)


def test_matches_penaltyblog_predict(data: pd.DataFrame, model: DixonColesModel) -> None:
    """Our parameter-based grid must equal penaltyblog's own predict() for known teams."""
    ref = DixonColesGoalModel(
        data.home_goals, data.away_goals, data.home_team, data.away_team,
        weights=dixon_coles_weights(data["date"], xi=model.xi, base_date=pd.Timestamp(CUTOFF)),
    )
    ref.fit()
    for home, away in (("Strong", "Weak"), ("Mid1", "Good"), ("Poor", "Mid2")):
        ours = model.predict(home, away)
        theirs = ref.predict(home, away, max_goals=settings.MAX_GOALS + 1)
        assert theirs.grid.shape == ours.grid.shape
        np.testing.assert_allclose(ours.grid, theirs.grid, atol=1e-6)
        assert ours.exp_home_goals == pytest.approx(theirs.home_goal_expectation, rel=1e-4)
        assert ours.exp_away_goals == pytest.approx(theirs.away_goal_expectation, rel=1e-4)


def test_time_decay_favours_recent_form() -> None:
    """A team that was strong long ago but poor lately is rated below its raw average."""
    rng = np.random.default_rng(1)
    rows = []
    for k in range(240):
        day = CUTOFF - timedelta(days=720 - 3 * k)
        old = k < 120
        lam_a = 2.2 if old else 0.5  # "Fader" scored freely early, little recently
        rows.append((day, "Fader", "Other", rng.poisson(lam_a), rng.poisson(1.0)))
        rows.append((day, "Other", "Fader", rng.poisson(1.0), rng.poisson(lam_a)))
    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"])
    flat = DixonColesModel(xi=0.0).fit(df, CUTOFF).predict("Fader", "Other").exp_home_goals
    decayed = DixonColesModel(xi=0.01).fit(df, CUTOFF).predict("Fader", "Other").exp_home_goals
    assert decayed < flat


def test_no_future_data(data: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="cutoff"):
        DixonColesModel().fit(data, data["date"].max().date())  # last match is ON the cutoff
    with pytest.raises(ValueError, match="no matches"):
        DixonColesModel().fit(data.iloc[0:0], CUTOFF)


def test_unseen_team_gets_the_promoted_prior(model: DixonColesModel) -> None:
    pred = model.predict("Newcomer", "Strong")
    assert pred.thin_teams == ("Newcomer",)
    assert pred.grid.sum() == pytest.approx(1.0)
    # the prior is the weakest teams' mean, so a newcomer is rated below a strong side...
    assert pred.exp_home_goals < model.predict("Strong", "Mid1").exp_home_goals
    # ...and its goal rates equal those of the mean of the weakest teams
    weakest = sorted(model._attack, key=lambda t: model._attack[t] - model._defence[t])[:3]
    assert model._prior[0] == pytest.approx(np.mean([model._attack[t] for t in weakest]))
    both = model.predict("Newcomer", "Another Newcomer")
    assert set(both.thin_teams) == {"Newcomer", "Another Newcomer"}
    assert both.exp_home_goals > both.exp_away_goals  # home advantage only


def test_thin_team_is_shrunk_towards_the_prior(data: pd.DataFrame) -> None:
    extra = pd.DataFrame(
        [(CUTOFF - timedelta(days=10 * k + 5), "Rookie", "Strong", 5, 0) for k in range(3)],
        columns=data.columns,
    )
    big = pd.concat([data, extra], ignore_index=True)
    shrunk = DixonColesModel(min_team_matches=10).fit(big, CUTOFF)
    raw = DixonColesModel(min_team_matches=1).fit(big, CUTOFF)  # 3 matches counts as solid
    assert shrunk.team_matches["Rookie"] == 3
    assert shrunk.predict("Rookie", "Mid1").thin_teams == ("Rookie",)
    assert raw.predict("Rookie", "Mid1").thin_teams == ()
    # three 5-0 wins make the raw fit rate Rookie's attack very high; shrinkage tempers it
    assert shrunk.predict("Rookie", "Mid1").exp_home_goals < raw.predict("Rookie", "Mid1").exp_home_goals


def test_predict_requires_a_fit_and_distinct_teams(model: DixonColesModel) -> None:
    with pytest.raises(RuntimeError):
        DixonColesModel().predict("A", "B")
    with pytest.raises(ValueError):
        model.predict("Mid1", "Mid1")


# ------------------------------------------------------------------ half-time models


def with_half_time(df: pd.DataFrame, seed: int = 3, share: float = 0.45) -> pd.DataFrame:
    """Add half-time goals by thinning each side's goals (halves are then independent Poisson)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["ht_home_goals"] = pd.array(rng.binomial(out["home_goals"], share), dtype="Int64")
    out["ht_away_goals"] = pd.array(rng.binomial(out["away_goals"], share), dtype="Int64")
    return out


@pytest.fixture(scope="module")
def half_data(data: pd.DataFrame) -> pd.DataFrame:
    return with_half_time(data)


@pytest.fixture(scope="module")
def half_models(half_data: pd.DataFrame) -> HalfTimeModels:
    return HalfTimeModels(min_team_matches=10).fit(half_data, CUTOFF)


def test_half_models_share_cutoff_teams_and_converge(half_models: HalfTimeModels) -> None:
    ht, sh = half_models.first_half, half_models.second_half
    assert ht.cutoff == sh.cutoff == CUTOFF
    assert ht.fit_info["converged"] and sh.fit_info["converged"]
    assert ht.fit_info["n_matches"] == sh.fit_info["n_matches"] == 4 * 30
    assert ht.team_matches == sh.team_matches  # same games, same teams
    assert half_models.n_dropped == 0


def test_half_predictions_are_valid_grids_that_add_up(
    half_models: HalfTimeModels, model: DixonColesModel
) -> None:
    n = settings.MAX_GOALS + 1
    first_half_total = second_half_total = 0.0
    for home, away in (("Strong", "Weak"), ("Mid1", "Mid2"), ("Poor", "Good")):
        pred = half_models.predict(home, away)
        for half in (pred.first_half, pred.second_half):
            assert half.grid.shape == (n, n)
            assert half.grid.sum() == pytest.approx(1.0)
        first_half_total += pred.first_half.exp_home_goals + pred.first_half.exp_away_goals
        second_half_total += pred.second_half.exp_home_goals + pred.second_half.exp_away_goals
        # the two halves' expected goals add up to roughly the full-time model's
        full = model.predict(home, away)
        assert pred.first_half.exp_home_goals + pred.second_half.exp_home_goals == pytest.approx(
            full.exp_home_goals, rel=0.15
        )
        assert pred.first_half.exp_away_goals + pred.second_half.exp_away_goals == pytest.approx(
            full.exp_away_goals, rel=0.15
        )
    # the data was thinned to 45% for the first half, so it has fewer goals overall
    # (checked in total: a single team's split is noisy with only 120 matches)
    assert first_half_total < second_half_total


def test_combined_halves_are_close_to_the_full_time_model(
    half_models: HalfTimeModels, model: DixonColesModel
) -> None:
    """With truly independent halves the HT+2H model and the FT model should agree closely."""
    for home, away in (("Strong", "Weak"), ("Mid1", "Mid2"), ("Poor", "Good")):
        pred = half_models.predict(home, away)
        gap = markets.result_gap(
            markets.combine_halves(pred.first_half.grid, pred.second_half.grid),
            model.predict(home, away).grid,
        )
        assert max(abs(g) for g in gap) < 0.05, (home, away, gap)
        assert sum(gap) == pytest.approx(0, abs=1e-9)


def test_half_models_drop_rows_without_half_time_data(half_data: pd.DataFrame) -> None:
    broken = half_data.copy()
    broken.loc[0, "ht_home_goals"] = pd.NA  # missing
    broken.loc[1, "ht_home_goals"] = broken.loc[1, "home_goals"] + 1  # more than full time
    fitted = HalfTimeModels().fit(broken, CUTOFF)
    assert fitted.n_dropped == 2
    assert fitted.first_half.fit_info["n_matches"] == len(half_data) - 2


def test_half_models_need_half_time_data_and_respect_the_cutoff(half_data: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="half-time"):
        HalfTimeModels().fit(half_data.assign(ht_home_goals=pd.NA, ht_away_goals=pd.NA), CUTOFF)
    with pytest.raises(ValueError, match="cutoff"):
        HalfTimeModels().fit(half_data, half_data["date"].max().date())


def test_half_models_rate_unseen_teams_with_the_prior(half_models: HalfTimeModels) -> None:
    pred = half_models.predict("Newcomer", "Strong")
    assert pred.thin_teams == ("Newcomer",)
    assert pred.first_half.grid.sum() == pytest.approx(1.0)


def test_out_of_range_rho_is_clamped_not_fatal(model: DixonColesModel) -> None:
    """A fitted rho that is invalid for a fixture's lambdas gives a valid grid, not an error."""
    ok = model.predict("Strong", "Weak")
    original = model._rho
    try:
        model._rho = -0.95  # far below the allowed minimum for lambdas above 1
        pred = model.predict("Strong", "Weak")
        assert pred.grid.shape == ok.grid.shape and pred.grid.sum() == pytest.approx(1.0)
        assert (pred.grid >= 0).all()
        model._rho = 5.0  # and far above the maximum
        assert model.predict("Strong", "Weak").grid.sum() == pytest.approx(1.0)
    finally:
        model._rho = original
    assert model.predict("Strong", "Weak").grid == pytest.approx(ok.grid)  # in-range rho is unchanged


def test_rho_clamp_logs_a_warning_with_teams_and_values(
    model: DixonColesModel, caplog: pytest.LogCaptureFixture
) -> None:
    """Clamping rho is logged with both teams and the fitted and clamped values; in-range is silent."""
    with caplog.at_level("WARNING", logger="app.ml.dixon_coles"):
        model.predict("Strong", "Weak")
        assert not caplog.records
        original = model._rho
        try:
            model._rho = -0.95
            model.predict("Strong", "Weak")
        finally:
            model._rho = original
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "Strong v Weak" in msg and "-0.9500" in msg and "clamped" in msg


def test_convergence_failure_is_reported() -> None:
    class Result:
        success = False
        message = "Maximum number of iterations reached"

    class Failing:
        _res = Result()
        calls = 0

        def fit(self, **kwargs) -> None:
            Failing.calls += 1

    with pytest.raises(ConvergenceError, match="Maximum number of iterations"):
        DixonColesModel._fit_with_retry(Failing())
    assert Failing.calls == 2  # retried once without gradients

    class Raising:
        def fit(self, **kwargs) -> None:
            raise FloatingPointError("overflow")

    with pytest.raises(ConvergenceError, match="overflow"):
        DixonColesModel._fit_with_retry(Raising())
