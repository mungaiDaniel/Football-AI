"""Second-stage Poisson model: correct Dixon-Coles goal expectations with extra features.

Stage 1 is the walk-forward Dixon-Coles model (expected home and away goals, lambda).
Stage 2 fits, for home goals and for away goals separately, a regularised Poisson regression

    log mu = log lambda + intercept + X . beta

so with every coefficient at zero the model IS Dixon-Coles. This is a Poisson regression with
`log lambda` as an offset, done with scikit-learn's PoissonRegressor through the identity
"offset = fit y / lambda with sample weight lambda". The ridge penalty shrinks toward zero,
that is, toward plain Dixon-Coles. The base feature is log lambda itself (a fitted slope lets
stage 2 recalibrate Dixon-Coles); optional feature groups come from GROUPS.

The scoreline grid is built from the two new means and Dixon-Coles' own rho (clamped into
the range that keeps every scoreline probability non-negative), and then priced with
ml/markets.py like any other prediction.

Every feature of a match uses only information from before its kick-off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from penaltyblog.models import create_dixon_coles_grid
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

# ---------------------------------------------------------------------- feature groups

GROUPS: dict[str, str] = {
    "xg": "rolling xG for / against (decayed)",
    "sot": "rolling shots on target for / against (decayed)",
    "rest": "rest days (own, opponent, difference)",
    "euro": "played a European match in the previous 4 days (own, opponent)",
    "home_adv": "team-specific home advantage",
    "h2h": "head-to-head, last 6 meetings (points and goal difference per game)",
    "weather": "temperature, rain and wind at kick-off",
    "avail": "missing attacking and defensive strength (players absent from the last match)",
    "avail_flags": "goalkeeper changed, top scorer missing",
    "news": "Guardian headlines in the 7 days before kick-off (pressure, new manager, unrest, injuries, tone)",
    "news_canary": "LEAK CANARY, never selectable: the same news signals from 8-14 days before kick-off",
}
CANARY_GROUPS = ("news_canary",)  # evaluated as a control, never offered to forward selection

NEWS_SIGNALS = ("manager_pressure", "new_manager", "squad_unrest", "injury_crisis", "overall_tone")

ALPHA = 0.1  # ridge strength on standardised features; fixed before any result was seen
FORM_TAU_DAYS = 90.0  # a game's weight halves roughly every 62 days
FORM_MAX_GAMES = 38
FORM_PRIOR_GAMES = 3.0  # shrinkage toward the league average, in game-equivalents
H2H_PRIOR_GAMES = 3.0
H2H_PRIOR_PPG = 1.37  # average points per team per game
REST_FEATURE_CAP = 8.0  # more than a week behaves like a week
MU_MIN, MU_MAX = 0.05, 6.0


# ---------------------------------------------------------------------- rho

def recover_rho(grid: np.ndarray, lam_home: float, lam_away: float) -> float:
    """The Dixon-Coles rho that produced a stored grid.

    Only the cells 0-0, 0-1, 1-0 and 1-1 are adjusted by rho; every other cell is a plain
    product of Poisson probabilities divided by the grid's normalising constant S (the grid
    is cut at MAX_GOALS and renormalised). So S comes from the untouched 2-2 cell, and the
    1-1 cell, poisson(1)*poisson(1)*(1 - rho)/S, then gives rho. Predictions are cached as
    grids only, and this gets rho back exactly.
    """
    p = lambda k, lam: poisson.pmf(k, lam)  # noqa: E731
    s = p(2, lam_home) * p(2, lam_away) / grid[2, 2]
    return float(1.0 - grid[1, 1] * s / (p(1, lam_home) * p(1, lam_away)))


def valid_rho(rho: float, lam_home: float, lam_away: float) -> float:
    """rho limited to the range that keeps every scoreline probability non-negative."""
    lo = max(-1.0 / lam_home, -1.0 / lam_away)
    hi = min(1.0, 1.0 / (lam_home * lam_away))
    return min(max(rho, lo), hi)


def build_grid(mu_home: float, mu_away: float, rho: float, max_goals: int) -> np.ndarray:
    """Scoreline grid from two means and the Dixon-Coles rho."""
    grid = create_dixon_coles_grid(mu_home, mu_away, valid_rho(rho, mu_home, mu_away), max_goals=max_goals)
    return np.asarray(grid.grid, dtype=float)


# ---------------------------------------------------------------------- rolling form

def rolling_form(
    day: np.ndarray,
    home_id: np.ndarray,
    away_id: np.ndarray,
    for_home: np.ndarray,
    for_away: np.ndarray,
    *,
    tau: float = FORM_TAU_DAYS,
    max_games: int = FORM_MAX_GAMES,
    prior_games: float = FORM_PRIOR_GAMES,
) -> dict[str, np.ndarray]:
    """Decayed rolling attack and defence of each side, as log ratios to the league average.

    `day` is a day number per match; for_home / for_away are the metric (e.g. xG) each side
    produced in that match, NaN where unknown. For match i the home side's attack is
    log( shrunk decayed mean of the metric it produced in its previous games / league mean ),
    its defence the same for the metric it conceded. Only matches on EARLIER days count, and
    the league mean is the mean over all earlier matches, so nothing looks ahead.
    Returns arrays att_h, def_h, att_a, def_a (0 where there is no history yet).
    """
    n = len(day)
    # long form: one row per team-game
    team = np.concatenate([home_id, away_id])
    match = np.concatenate([np.arange(n), np.arange(n)])
    is_home = np.concatenate([np.ones(n, bool), np.zeros(n, bool)])
    d = np.concatenate([day, day]).astype(float)
    made = np.concatenate([for_home, for_away]).astype(float)
    conceded = np.concatenate([for_away, for_home]).astype(float)
    valid = ~(np.isnan(made) | np.isnan(conceded))

    # league mean of the metric over strictly earlier days (made == conceded league-wide)
    order = np.argsort(d, kind="stable")
    d_sorted = d[order]
    csum = np.concatenate([[0.0], np.cumsum(np.where(valid[order], made[order], 0.0))])
    ccnt = np.concatenate([[0.0], np.cumsum(valid[order].astype(float))])
    before = np.searchsorted(d_sorted, d, side="left")  # rows with a strictly earlier day
    league = np.where(ccnt[before] > 0, csum[before] / np.maximum(ccnt[before], 1.0), np.nan)

    att = np.zeros(2 * n)
    dfn = np.zeros(2 * n)
    for t in np.unique(team):
        idx = np.flatnonzero(team == t)
        idx = idx[np.argsort(d[idx], kind="stable")]
        td, tm, tc, tv = d[idx], made[idx], conceded[idx], valid[idx]
        for k, row in enumerate(idx):
            lo = max(0, k - max_games)
            prev = np.arange(lo, k)
            prev = prev[(td[prev] < td[k]) & tv[prev]]
            lg = league[row]
            if not np.isfinite(lg) or lg <= 0:
                continue
            w = np.exp(-(td[k] - td[prev]) / tau) if len(prev) else np.empty(0)
            denom = w.sum() + prior_games
            att[row] = np.log(((w * tm[prev]).sum() + prior_games * lg) / denom / lg)
            dfn[row] = np.log(((w * tc[prev]).sum() + prior_games * lg) / denom / lg)

    out = {
        "att_h": np.zeros(n), "def_h": np.zeros(n), "att_a": np.zeros(n), "def_a": np.zeros(n),
    }
    for arr, name in ((att, "att"), (dfn, "def")):
        out[f"{name}_h"][match[is_home]] = arr[is_home]
        out[f"{name}_a"][match[~is_home]] = arr[~is_home]
    return out


# ---------------------------------------------------------------------- design matrices

def _teams(frame: pd.DataFrame) -> list[int]:
    return sorted(frame["home_team_id"].unique().tolist())


def design(frame: pd.DataFrame, groups: tuple[str, ...], side: str, teams: list[int]) -> tuple[np.ndarray, list[str]]:
    """Feature matrix for one side's goals. side is "h" (home goals) or "a" (away goals).

    Columns: log lambda of that side, then each requested group's columns. "own" is the side
    being predicted, "opp" the other one. frame must hold the columns the groups need.
    """
    own, opp = side, "a" if side == "h" else "h"
    cols: dict[str, np.ndarray] = {f"log_lambda_{side}": np.log(frame[f"lam_{side}"].to_numpy(float))}
    f = frame
    if "xg" in groups:
        cols["xg_att_own"], cols["xg_def_opp"] = f[f"xg_att_{own}"].to_numpy(), f[f"xg_def_{opp}"].to_numpy()
    if "sot" in groups:
        cols["sot_att_own"], cols["sot_def_opp"] = f[f"sot_att_{own}"].to_numpy(), f[f"sot_def_{opp}"].to_numpy()
    if "rest" in groups:
        r_own = np.minimum(f[f"rest_{own}"].to_numpy(float), REST_FEATURE_CAP)
        r_opp = np.minimum(f[f"rest_{opp}"].to_numpy(float), REST_FEATURE_CAP)
        cols["rest_own"], cols["rest_opp"], cols["rest_diff"] = r_own, r_opp, r_own - r_opp
    if "euro" in groups:
        cols["euro_own"] = f[f"euro_{own}"].to_numpy(float)
        cols["euro_opp"] = f[f"euro_{opp}"].to_numpy(float)
    if "h2h" in groups:
        n = f["h2h_n"].to_numpy(float)
        ppg = np.nan_to_num(f[f"h2h_ppg_{own}"].to_numpy(float))
        gd = np.nan_to_num(f[f"h2h_gdpg_{own}"].to_numpy(float))
        cols["h2h_ppg"] = (n * ppg + H2H_PRIOR_GAMES * H2H_PRIOR_PPG) / (n + H2H_PRIOR_GAMES)
        cols["h2h_gdpg"] = n * gd / (n + H2H_PRIOR_GAMES)
    if "weather" in groups:
        cols["temp"] = f["temperature_c"].to_numpy(float)
        cols["rain"] = np.log1p(f["rain_mm"].to_numpy(float))
        cols["wind"] = f["wind_kmh"].to_numpy(float)
    if "avail" in groups:
        cols["miss_att_own"] = f[f"miss_att_{own}"].to_numpy(float)
        cols["miss_def_opp"] = f[f"miss_def_{opp}"].to_numpy(float)
    if "avail_flags" in groups:
        cols["scorer_missing_own"] = f[f"scorer_missing_{own}"].to_numpy(float)
        cols["gk_changed_opp"] = f[f"gk_changed_{opp}"].to_numpy(float)
    if "news" in groups:
        for sig in NEWS_SIGNALS:
            cols[f"news_{sig}_own"] = f[f"news_{sig}_{own}"].to_numpy(float)
            cols[f"news_{sig}_opp"] = f[f"news_{sig}_{opp}"].to_numpy(float)
    if "news_canary" in groups:
        for sig in NEWS_SIGNALS:
            cols[f"newsc_{sig}_own"] = f[f"newsc_{sig}_{own}"].to_numpy(float)
            cols[f"newsc_{sig}_opp"] = f[f"newsc_{sig}_{opp}"].to_numpy(float)
    if "home_adv" in groups:
        home = f["home_team_id"].to_numpy()
        for t in teams:
            cols[f"home_adv_{t}"] = (home == t).astype(float)
    return np.column_stack(list(cols.values())), list(cols)


# ---------------------------------------------------------------------- the model

@dataclass
class _SideFit:
    names: list[str]
    mean: np.ndarray
    std: np.ndarray
    fill: np.ndarray  # training means used for missing (NaN) feature values
    reg: PoissonRegressor


class FeatureModel:
    """Two Poisson regressions (home goals, away goals) on top of Dixon-Coles expectations."""

    def __init__(self, groups: tuple[str, ...] = (), alpha: float = ALPHA, max_goals: int = 10) -> None:
        unknown = set(groups) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown feature groups: {sorted(unknown)}")
        self.groups = tuple(groups)
        self.alpha = alpha
        self.max_goals = max_goals
        self._fits: dict[str, _SideFit] = {}
        self._teams: list[int] = []

    def fit(self, train: pd.DataFrame) -> "FeatureModel":
        """Fit on finished matches (columns of `design`, plus lam_h, lam_a, home_goals, away_goals)."""
        if len(train) < 50:
            raise ValueError(f"too few training matches ({len(train)})")
        self._teams = _teams(train)
        for side, goals, lam in (("h", "home_goals", "lam_h"), ("a", "away_goals", "lam_a")):
            x, names = design(train, self.groups, side, self._teams)
            fill = np.nanmean(x, axis=0)
            fill = np.where(np.isnan(fill), 0.0, fill)
            x = np.where(np.isnan(x), fill, x)
            mean, std = x.mean(axis=0), x.std(axis=0)
            std = np.where(std < 1e-9, 1.0, std)
            lam_v = train[lam].to_numpy(float)
            reg = PoissonRegressor(alpha=self.alpha, max_iter=500, tol=1e-7)
            # offset trick: y / lambda with weight lambda has the Poisson likelihood of y with mean lambda * m
            reg.fit((x - mean) / std, train[goals].to_numpy(float) / lam_v, sample_weight=lam_v)
            self._fits[side] = _SideFit(names, mean, std, fill, reg)
        return self

    def means(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Expected home and away goals for these matches."""
        out = []
        for side, lam in (("h", "lam_h"), ("a", "lam_a")):
            fit = self._fits[side]
            x, _ = design(frame, self.groups, side, self._teams)
            x = np.where(np.isnan(x), fit.fill, x)
            mu = frame[lam].to_numpy(float) * fit.reg.predict((x - fit.mean) / fit.std)
            out.append(np.clip(mu, MU_MIN, MU_MAX))
        return out[0], out[1]

    def predict_grids(self, frame: pd.DataFrame) -> dict[int, np.ndarray]:
        """match_id -> scoreline grid (frame is indexed by match_id and holds the Dixon-Coles rho)."""
        mu_h, mu_a = self.means(frame)
        rho = frame["rho"].to_numpy(float)
        return {
            int(mid): build_grid(float(h), float(a), float(r), self.max_goals)
            for mid, h, a, r in zip(frame.index, mu_h, mu_a, rho)
        }

    def coefficients(self) -> dict[str, dict[str, float]]:
        """Fitted coefficients per side (on standardised features), for inspection."""
        return {s: dict(zip(f.names, f.reg.coef_.tolist())) for s, f in self._fits.items()}
