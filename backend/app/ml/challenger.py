"""The promoted second-stage model, used live as a challenger to plain Dixon-Coles.

Pure functions on data frames; the database work lives in controllers/challenger_controller.py.

The challenger takes the live Dixon-Coles prediction of a fixture (expected goals and rho),
adds the rolling shots-on-target form of both teams computed from matches BEFORE the fixture,
and corrects the expected goals with a stage-2 Poisson regression fitted on the cached
walk-forward Dixon-Coles predictions (each of which was itself made before its match). The
promoted feature groups come from the promotion record, so the same code serves any group
that needs only shots-on-target form.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.ml import feature_model as fm

SUPPORTED_GROUPS = ("sot",)  # groups this live path can build features for
MIN_TRAIN_MATCHES = 300  # same floor as the experiments


class ChallengerError(RuntimeError):
    """The challenger cannot be built (unsupported group, too little training data)."""


def check_groups(groups: tuple[str, ...]) -> None:
    unsupported = set(groups) - set(SUPPORTED_GROUPS)
    if unsupported:
        raise ChallengerError(f"the live challenger cannot build feature groups {sorted(unsupported)} yet")


def _day_number(dates: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(dates) - pd.Timestamp("2000-01-01")).dt.days).to_numpy(float)


def with_sot_form(history: pd.DataFrame, fixtures: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add rolling shots-on-target form columns (sot_att_h, sot_def_h, sot_att_a, sot_def_a).

    `history`: finished matches with date, home_team_id, away_team_id, home_sot, away_sot.
    `fixtures`: matches still to play (same columns minus the shots). A fixture's form uses
    only history on earlier days, and fixtures never feed each other (their shots are unknown).
    Returns (history with form, fixtures with form), each keeping its own index.
    """
    fixtures = fixtures if fixtures is not None else history.iloc[0:0]
    n_h = len(history)
    both = pd.concat([history[["date", "home_team_id", "away_team_id", "home_sot", "away_sot"]],
                      fixtures.assign(home_sot=np.nan, away_sot=np.nan)[
                          ["date", "home_team_id", "away_team_id", "home_sot", "away_sot"]]], ignore_index=True)
    form = fm.rolling_form(_day_number(both["date"]), both["home_team_id"].to_numpy(), both["away_team_id"].to_numpy(),
                           both["home_sot"].to_numpy(float), both["away_sot"].to_numpy(float))
    cols = {f"sot_{k}": v for k, v in form.items()}
    hist = history.assign(**{k: v[:n_h] for k, v in cols.items()})
    fix = fixtures.assign(**{k: v[n_h:] for k, v in cols.items()})
    return hist, fix


def lambda_frame(rows: list[tuple[int, float, float, np.ndarray]]) -> pd.DataFrame:
    """match_id, expected goals and the recovered rho from stored Dixon-Coles predictions."""
    return pd.DataFrame(
        [(mid, eh, ea, fm.recover_rho(np.asarray(grid, dtype=float), eh, ea)) for mid, eh, ea, grid in rows],
        columns=["match_id", "lam_h", "lam_a", "rho"],
    )


def fit(train: pd.DataFrame, groups: tuple[str, ...], alpha: float, max_goals: int) -> fm.FeatureModel:
    """Fit the stage-2 model on walk-forward Dixon-Coles predictions that have their results."""
    check_groups(groups)
    if len(train) < MIN_TRAIN_MATCHES:
        raise ChallengerError(f"only {len(train)} training matches (need {MIN_TRAIN_MATCHES})")
    return fm.FeatureModel(groups, alpha, max_goals).fit(train)


def predict(model: fm.FeatureModel, fixtures: pd.DataFrame) -> dict[int, np.ndarray]:
    """match_id -> scoreline grid. `fixtures` is indexed by match id with lam_h, lam_a, rho and the form columns."""
    return model.predict_grids(fixtures)
