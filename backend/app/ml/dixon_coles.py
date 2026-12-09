"""Dixon-Coles goals model (penaltyblog 1.13) with time decay and a promoted-team prior.

penaltyblog fits attack/defence strengths, a home advantage and the low-score
correlation rho by weighted maximum likelihood. Its own `predict()` builds an N x N grid
(goals 0..N-1) and cannot rate a team it has not seen, so predictions here are built
from the fitted parameters instead:

    lambda_home = exp(home_advantage + attack[home] + defence[away])
    lambda_away = exp(attack[away] + defence[home])

and passed to penaltyblog's `create_dixon_coles_grid`, giving a (MAX_GOALS+1) square grid
that matches penaltyblog's own `predict()` for any team it knows (tested).

Teams with little history (typically just promoted) have their attack/defence shrunk
towards a "promoted-team prior": the mean strength of the weakest well-observed teams.
A team with no matches in the window gets exactly the prior.
"""

import logging
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from penaltyblog.models import (
    DixonColesGoalModel,
    create_dixon_coles_grid,
    dixon_coles_weights,
)

log = logging.getLogger(__name__)

from app.core.config import settings
from app.ml.features import half_time_frame, second_half_frame


class ConvergenceError(RuntimeError):
    """The optimiser did not converge to a sane Dixon-Coles fit."""


@dataclass(frozen=True)
class ScorePrediction:
    """Expected goals and the scoreline probability grid for one fixture."""

    home_team: str
    away_team: str
    exp_home_goals: float
    exp_away_goals: float
    grid: np.ndarray  # grid[i, j] = P(home scores i, away scores j); shape (MAX_GOALS+1,)*2
    thin_teams: tuple[str, ...] = ()  # teams rated partly or wholly from the prior


@dataclass
class DixonColesModel:
    """Time-decayed Dixon-Coles model fitted on matches before a cutoff date.

    xi: decay rate per day (weight = exp(-xi * days before the cutoff)).
    min_team_matches: teams with fewer matches than this in the fit are shrunk to the prior.
    prior_teams: how many of the weakest well-observed teams define the prior.
    """

    xi: float = settings.DC_TIME_DECAY_XI
    max_goals: int = settings.MAX_GOALS
    min_team_matches: int = 10
    prior_teams: int = 3

    cutoff: date | None = field(default=None, init=False)
    fit_info: dict = field(default_factory=dict, init=False)
    team_matches: dict[str, int] = field(default_factory=dict, init=False)
    _attack: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _defence: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _home_advantage: float = field(default=0.0, init=False, repr=False)
    _rho: float = field(default=0.0, init=False, repr=False)
    _prior: tuple[float, float] = field(default=(0.0, 0.0), init=False, repr=False)

    # ------------------------------------------------------------------ fitting

    def fit(self, matches: pd.DataFrame, cutoff: date) -> "DixonColesModel":
        """Fit on `matches` (columns date, home_team, away_team, home_goals, away_goals).

        Raises ValueError if any match is on or after `cutoff` (no future data), and
        ConvergenceError if the optimiser fails.
        """
        if matches.empty:
            raise ValueError("no matches to fit")
        dates = pd.to_datetime(matches["date"])
        if dates.max().date() >= cutoff:
            raise ValueError(f"matches on or after the cutoff {cutoff} must not be used to fit")

        weights = dixon_coles_weights(dates, xi=self.xi, base_date=pd.Timestamp(cutoff))
        model = DixonColesGoalModel(
            matches["home_goals"].to_numpy(),
            matches["away_goals"].to_numpy(),
            matches["home_team"].astype(str).to_numpy(),
            matches["away_team"].astype(str).to_numpy(),
            weights=weights,
        )
        self._fit_with_retry(model)

        params = model.params
        teams = [str(t) for t in model.teams]
        self._attack = {t: float(params[f"attack_{t}"]) for t in teams}
        self._defence = {t: float(params[f"defence_{t}"]) for t in teams}
        self._home_advantage = float(params["home_advantage"])
        self._rho = float(params["rho"])
        self._check_sane()

        counts = pd.concat([matches["home_team"], matches["away_team"]]).value_counts()
        self.team_matches = {str(t): int(n) for t, n in counts.items()}
        self._prior = self._promoted_prior()
        self.cutoff = cutoff
        self.fit_info = {
            "n_matches": int(len(matches)),
            "n_teams": len(teams),
            "log_likelihood": float(model.loglikelihood),
            "aic": float(model.aic),
            "home_advantage": self._home_advantage,
            "rho": self._rho,
            "xi": self.xi,
            "window_start": str(dates.min().date()),
            "converged": True,
        }
        return self

    @staticmethod
    def _fit_with_retry(model: DixonColesGoalModel) -> None:
        """Fit, retrying once without analytic gradients; raise ConvergenceError on failure."""
        attempts = (
            {"use_gradient": True},
            {"use_gradient": False, "minimizer_options": {"maxiter": 2000}},
        )
        last = "optimiser did not report a result"
        for kwargs in attempts:
            try:
                model.fit(**kwargs)
            except Exception as exc:  # optimiser failures surface as various types
                last = f"{type(exc).__name__}: {exc}"
                continue
            result = getattr(model, "_res", None)
            if result is None or getattr(result, "success", False):
                return
            last = str(getattr(result, "message", "optimiser reported failure"))
        raise ConvergenceError(f"Dixon-Coles fit did not converge: {last}")

    def _check_sane(self) -> None:
        values = [*self._attack.values(), *self._defence.values(), self._home_advantage, self._rho]
        if not np.all(np.isfinite(values)):
            raise ConvergenceError("Dixon-Coles fit produced non-finite parameters")
        if not -1.0 < self._rho < 1.0:
            raise ConvergenceError(f"rho={self._rho:.3f} is outside (-1, 1)")

    def _promoted_prior(self) -> tuple[float, float]:
        """Mean (attack, defence) of the weakest well-observed teams."""
        solid = [t for t, n in self.team_matches.items() if n >= self.min_team_matches]
        pool = solid or list(self._attack)
        weakest = sorted(pool, key=lambda t: self._attack[t] - self._defence[t])[: self.prior_teams]
        return (
            float(np.mean([self._attack[t] for t in weakest])),
            float(np.mean([self._defence[t] for t in weakest])),
        )

    # ------------------------------------------------------------------ prediction

    def _strengths(self, team: str) -> tuple[float, float, bool]:
        """(attack, defence, thin) for a team, shrunk to the prior when history is thin."""
        n = self.team_matches.get(team, 0) if team in self._attack else 0
        if n >= self.min_team_matches:
            return self._attack[team], self._defence[team], False
        w = n / self.min_team_matches  # 0 = pure prior, 1 = fully fitted
        attack = w * self._attack.get(team, 0.0) + (1 - w) * self._prior[0]
        defence = w * self._defence.get(team, 0.0) + (1 - w) * self._prior[1]
        return attack, defence, True

    def predict(self, home_team: str, away_team: str) -> ScorePrediction:
        """Expected goals and scoreline grid for home_team v away_team."""
        if self.cutoff is None:
            raise RuntimeError("model is not fitted")
        if home_team == away_team:
            raise ValueError("home and away team must differ")
        att_h, def_h, thin_h = self._strengths(home_team)
        att_a, def_a, thin_a = self._strengths(away_team)
        lam_home = float(np.exp(self._home_advantage + att_h + def_a))
        lam_away = float(np.exp(att_a + def_h))
        # rho must keep every scoreline probability non-negative for these lambdas; a fitted
        # value outside that range (rare, mostly with very little data) is clamped to it
        rho_min = max(-1.0 / lam_home, -1.0 / lam_away)
        rho_max = min(1.0, 1.0 / (lam_home * lam_away))
        rho = min(max(self._rho, rho_min), rho_max)
        if rho != self._rho:
            log.warning(
                "rho clamped for %s v %s: fitted %.4f -> %.4f (valid range %.4f..%.4f, "
                "lambda home %.3f, away %.3f)",
                home_team, away_team, self._rho, rho, rho_min, rho_max, lam_home, lam_away,
            )
        grid = create_dixon_coles_grid(lam_home, lam_away, rho, max_goals=self.max_goals)
        return ScorePrediction(
            home_team=home_team,
            away_team=away_team,
            exp_home_goals=lam_home,
            exp_away_goals=lam_away,
            grid=np.asarray(grid.grid, dtype=float),
            thin_teams=tuple(t for t, thin in ((home_team, thin_h), (away_team, thin_a)) if thin),
        )


def fit_dixon_coles(
    matches: pd.DataFrame, cutoff: date, **kwargs
) -> DixonColesModel:
    """Convenience wrapper: build a DixonColesModel (kwargs go to it) and fit it."""
    return DixonColesModel(**kwargs).fit(matches, cutoff)


@dataclass(frozen=True)
class HalfTimePrediction:
    """First-half and second-half scoreline grids for one fixture."""

    first_half: ScorePrediction
    second_half: ScorePrediction

    @property
    def thin_teams(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.first_half.thin_teams + self.second_half.thin_teams))


@dataclass
class HalfTimeModels:
    """Two Dixon-Coles models: one on half-time goals, one on second-half goals (FT - HT).

    Both are fitted on the same matches with the same cutoff and decay weights, so they
    describe the two halves of the same games. Combining the halves (see
    markets.half_time_full_time) assumes the two halves are independent given the teams.
    """

    xi: float = settings.DC_TIME_DECAY_XI
    max_goals: int = settings.MAX_GOALS
    min_team_matches: int = 10

    first_half: DixonColesModel = field(init=False)
    second_half: DixonColesModel = field(init=False)
    n_dropped: int = field(default=0, init=False)

    def fit(self, matches: pd.DataFrame, cutoff: date) -> "HalfTimeModels":
        """Fit both halves on `matches` (needs ht_home_goals / ht_away_goals columns)."""
        ht = half_time_frame(matches)
        if ht.empty:
            raise ValueError("no matches with usable half-time goals to fit")
        self.n_dropped = len(matches) - len(ht)
        kwargs = {"xi": self.xi, "max_goals": self.max_goals, "min_team_matches": self.min_team_matches}
        self.first_half = DixonColesModel(**kwargs).fit(ht, cutoff)
        self.second_half = DixonColesModel(**kwargs).fit(second_half_frame(matches), cutoff)
        return self

    def predict(self, home_team: str, away_team: str) -> HalfTimePrediction:
        """First- and second-half grids for home_team v away_team."""
        return HalfTimePrediction(
            first_half=self.first_half.predict(home_team, away_team),
            second_half=self.second_half.predict(home_team, away_team),
        )


__all__ = [
    "ConvergenceError",
    "DixonColesModel",
    "HalfTimeModels",
    "HalfTimePrediction",
    "ScorePrediction",
    "fit_dixon_coles",
]
