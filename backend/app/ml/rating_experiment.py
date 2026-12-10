"""Step 14: rating models (Elo, pi-ratings) and an ensemble with Dixon-Coles, tested like any other variant.

Every rule of the feature experiments is unchanged: selection 2015/16-2019/20 (all tuning and every choice),
validation 2020/21-2021/22 (scored once, only for a variant that beats base DC by more than 1 standard error on
selection), the 2022/23+ hold-out never loaded, Dixon-Coles at xi = 0.002 (the cached walk-forward grids).

Walk-forward throughout:
* ratings are updated match by match in date order; the pre-match rating difference is recorded first;
* the ordered logit for a 7-day block is fitted only on matches dated before the block (from LOGIT_TRAIN_START,
  after a season of rating burn-in);
* ensemble weights for a block are fitted only on earlier matches (from ENSEMBLE_TRAIN_START) that have every
  component's forecast, by minimising log loss; the equal-weight blend is tried as well.

Elo's K and home advantage and the pi-ratings' lam and gamma are tuned on the selection window only (by RPS).
The scorer in ml/experiments works on score grids, so each 1X2 forecast is packed into a 2x2 pseudo-grid
[[draw, away], [home, 0]] that `markets.result_probs` reads back exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.ml import backtest as bt
from app.ml import elo, ensemble, ordered_logit, pi_ratings
from app.ml import evaluation as ev
from app.ml import experiments as ex
from app.ml import markets

LOGIT_TRAIN_START = date(2006, 8, 1)  # ratings have had one season to settle
PREDICT_FROM_YEAR = 2008  # rating-model forecasts exist from the 2008/09 season on
ENSEMBLE_TRAIN_START = date(2010, 8, 1)
ELO_K = (10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)
ELO_HOME_ADVANTAGE = (40.0, 60.0, 80.0, 100.0)
PI_LAMBDA = (0.01, 0.02, 0.035, 0.05, 0.07, 0.10)
PI_GAMMA = (0.3, 0.5, 0.7, 0.9)
STAGE_SELECTION = "selection_ratings"
STAGE_VALIDATION = "validation_ratings"
PROMOTION_MODEL_NAME = "ratings_promotion"
COMPONENT_NAMES = ("DC", "Elo", "pi")


# ---------------------------------------------------------------------- features and walk-forward logit


def outcomes(df: pd.DataFrame) -> np.ndarray:
    """0 home win, 1 draw, 2 away win for every row."""
    hg, ag = df["home_goals"].to_numpy(), df["away_goals"].to_numpy()
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def feature(df: pd.DataFrame, kind: str, a: float, b: float) -> np.ndarray:
    """Pre-match strength difference for every match (df in date order): kind 'elo' (K=a, home adv=b) or 'pi' (lam=a, gamma=b)."""
    args = (df["home_team_id"].to_numpy(), df["away_team_id"].to_numpy(),
            df["home_goals"].to_numpy(), df["away_goals"].to_numpy())
    if kind == "elo":
        return elo.pre_match_diffs(*args, k=a, home_advantage=b) / 400.0
    if kind == "pi":
        return pi_ratings.pre_match_expected_gd(*args, lam=a, gamma=b)
    raise ValueError(f"unknown rating model {kind!r}")


def prediction_seasons(df: pd.DataFrame, last_season: str) -> list[str]:
    """Seasons from 2008/09 up to and including `last_season`."""
    return [s for s in sorted(df["season"].unique()) if int(s[:4]) >= PREDICT_FROM_YEAR and s <= last_season]


def walk_forward_logit(df: pd.DataFrame, x: np.ndarray, seasons: list[str]) -> dict[int, np.ndarray]:
    """Match id -> (home, draw, away) for `seasons`; each 7-day block is fitted only on matches before it."""
    y = outcomes(df)
    dates = df["date"].to_numpy()
    ids = df["match_id"].to_numpy()
    out: dict[int, np.ndarray] = {}
    start = None
    for season in seasons:
        sdf = df[df["season"] == season]
        for block in bt.make_blocks(sdf[["match_id", "date"]], season):
            cutoff = np.datetime64(pd.Timestamp(block.start))
            train = (dates >= np.datetime64(pd.Timestamp(LOGIT_TRAIN_START))) & (dates < cutoff)
            model = ordered_logit.fit(x[train], y[train], start)
            start = model.params()
            sel = np.isin(ids, list(block.match_ids))
            for mid, p in zip(ids[sel], model.predict(x[sel])):
                out[int(mid)] = p
    return out


def _rps(probs: dict[int, np.ndarray], df: pd.DataFrame, wanted: set[int]) -> float:
    sub = df[df["match_id"].isin(wanted & set(probs))]
    p = np.array([probs[m] for m in sub["match_id"]])
    return float(ev.rps_each(p, outcomes(sub)).mean())


@dataclass
class Tuning:
    kind: str
    results: list[tuple[float, float, float]]  # (a, b, RPS), best first
    best: tuple[float, float]


def tune(df: pd.DataFrame, kind: str, seasons: tuple[str, ...], progress: Callable[[str], None] | None = None) -> Tuning:
    """Grid-search the two rating parameters by walk-forward RPS on the selection seasons only."""
    if set(seasons) & set(ex.VALIDATION_SEASONS):
        raise ex.ExperimentError("tuning may not use the validation seasons")
    grid = list(product(ELO_K, ELO_HOME_ADVANTAGE)) if kind == "elo" else list(product(PI_LAMBDA, PI_GAMMA))
    wanted = set(df.index[df["season"].isin(seasons) & df["has_dc"]])
    results = []
    for a, b in grid:
        probs = walk_forward_logit(df, feature(df, kind, a, b), list(seasons))
        results.append((a, b, _rps(probs, df, wanted)))
        if progress:
            progress(f"  {kind} {a:g} / {b:g}: RPS {results[-1][2]:.4f}")
    results.sort(key=lambda r: r[2])
    return Tuning(kind, results, (results[0][0], results[0][1]))


# ---------------------------------------------------------------------- ensembles


def dc_probs(data: ex.ExperimentData) -> dict[int, np.ndarray]:
    """The cached walk-forward Dixon-Coles 1X2 probabilities."""
    return {m: np.array(markets.result_probs(g)) for m, g in data.dc_grids.items()}


def ensemble_walk_forward(
    df: pd.DataFrame, components: list[dict[int, np.ndarray]], seasons: tuple[str, ...], equal: bool,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Blend the components for `seasons`; returns match id -> probs and the mean weights used.

    Weights for a block come only from matches before it (from ENSEMBLE_TRAIN_START) that every component covers.
    """
    common = set(components[0])
    for c in components[1:]:
        common &= set(c)
    sub = df[df["match_id"].isin(common)]
    ids = sub["match_id"].to_numpy()
    probs = [np.array([c[m] for m in ids]) for c in components]
    y = outcomes(sub)
    dates = sub["date"].to_numpy()
    out: dict[int, np.ndarray] = {}
    used = []
    for season in seasons:
        sdf = sub[sub["season"] == season]
        for block in bt.make_blocks(sdf[["match_id", "date"]], season):
            if equal:
                w = ensemble.equal_weights(len(components))
            else:
                cutoff = np.datetime64(pd.Timestamp(block.start))
                train = (dates >= np.datetime64(pd.Timestamp(ENSEMBLE_TRAIN_START))) & (dates < cutoff)
                w = ensemble.fit_weights([p[train] for p in probs], y[train])
            used.append(w)
            sel = np.isin(ids, list(block.match_ids))
            blended = ensemble.blend([p[sel] for p in probs], w)
            out.update({int(m): b for m, b in zip(ids[sel], blended)})
    return out, np.mean(used, axis=0)


def pseudo_grid(p: np.ndarray) -> np.ndarray:
    """A 2x2 grid whose 1X2 reading is exactly p = (home, draw, away)."""
    return np.array([[p[1], p[2]], [p[0], 0.0]])


# ---------------------------------------------------------------------- variants


@dataclass
class RatingResult:
    variants: list[ex.Variant]
    elo_params: tuple[float, float]
    pi_params: tuple[float, float]
    weights: dict[str, dict[str, float]] = field(default_factory=dict)  # variant -> component -> mean weight
    tuning: dict[str, Tuning] = field(default_factory=dict)


def _variant(db: Session, name: str, probs: dict[int, np.ndarray], wanted: set[int]) -> ex.Variant:
    grids = {m: pseudo_grid(p) for m, p in probs.items() if m in wanted}
    metrics, per_match = ex.score_grids(db, grids)
    return ex.Variant(name, None, metrics, per_match)


def build_variants(
    db: Session, data: ex.ExperimentData, elo_params: tuple[float, float], pi_params: tuple[float, float],
    seasons: tuple[str, ...], only: set[str] | None = None, progress: Callable[[str], None] | None = None,
) -> tuple[list[ex.Variant], dict[str, dict[str, float]]]:
    """Base DC plus every rating and ensemble variant on `seasons`, each with its paired gain over base DC.

    `only`: names of the variants to build (base DC is always first); None builds them all.
    """
    say = progress or (lambda _m: None)
    df = data.df
    last = max(seasons)
    pred = prediction_seasons(df, last)
    wanted = set(df.index[df["season"].isin(seasons) & df["has_dc"]])
    say("  rating models: walk-forward forecasts")
    elo_p = walk_forward_logit(df, feature(df, "elo", *elo_params), pred)
    pi_p = walk_forward_logit(df, feature(df, "pi", *pi_params), pred)
    dc_p = dc_probs(data)
    comps = {"DC": dc_p, "Elo": elo_p, "pi": pi_p}

    base = ex.evaluate(db, data, None, seasons)
    variants = [base]
    weights: dict[str, dict[str, float]] = {}
    plan: list[tuple[str, dict[int, np.ndarray] | None, tuple[str, ...], bool]] = [
        ("Elo alone", elo_p, (), False), ("pi alone", pi_p, (), False),
    ]
    for combo in (("DC", "Elo"), ("DC", "pi"), ("DC", "Elo", "pi")):
        label = "DC + " + " + ".join(c for c in combo if c != "DC")
        plan.append((label, None, combo, False))
        plan.append((label + " (equal weights)", None, combo, True))
    for name, probs, combo, equal in plan:
        if only is not None and name not in only:
            continue
        say(f"  evaluating {name}")
        if probs is None:
            probs, mean_w = ensemble_walk_forward(df, [comps[c] for c in combo], seasons, equal)
            weights[name] = dict(zip(combo, (float(w) for w in mean_w)))
        v = _variant(db, name, probs, wanted)
        d, se, n = ex.paired(base.per_match, v.per_match)  # base - variant: positive = variant better
        v.vs_base = {"diff": d, "se": se, "n": n}
        variants.append(v)
    return variants, weights


def run_selection(
    db: Session, data: ex.ExperimentData, seasons: tuple[str, ...] = ex.SELECTION_SEASONS,
    progress: Callable[[str], None] | None = None,
) -> RatingResult:
    """Tune both rating models on the selection window, then score every variant there."""
    if set(seasons) & set(ex.VALIDATION_SEASONS):
        raise ex.ExperimentError("selection may not use the validation seasons")
    tunings = {k: tune(data.df, k, seasons, progress) for k in ("elo", "pi")}
    variants, weights = build_variants(db, data, tunings["elo"].best, tunings["pi"].best, seasons, progress=progress)
    return RatingResult(variants, tunings["elo"].best, tunings["pi"].best, weights, tunings)


def candidates(variants: list[ex.Variant]) -> list[ex.Variant]:
    """Variants that beat base DC on selection by more than 1 standard error, best RPS first."""
    return sorted((v for v in variants if v.vs_base and v.vs_base["diff"] > v.vs_base["se"]),
                  key=lambda v: v.metrics["rps"])


def run_validation(
    db: Session, data: ex.ExperimentData, chosen: ex.Variant, result: RatingResult, *, force: bool = False,
    seasons: tuple[str, ...] = ex.VALIDATION_SEASONS, stage: str = STAGE_VALIDATION,
) -> dict:
    """Score base DC and the chosen variant once on the validation window, with the parameters fixed from selection."""
    used = ex.validation_scored(db, stage)
    if used is not None and not force:
        raise ex.ExperimentError(f"the rating variants were already scored on validation (run {used.id}); "
                                 "scoring again with other choices would be peeking")
    variants, weights = build_variants(db, data, result.elo_params, result.pi_params, seasons, only={chosen.name})
    base, cand = variants[0], variants[1]
    d, se, n = cand.vs_base["diff"], cand.vs_base["se"], cand.vs_base["n"]
    promote = d > se
    return {"base": base, "chosen": cand, "gain": {"diff": d, "se": se, "n": n}, "promote": promote,
            "weights": weights.get(chosen.name), "reason": ("beats base DC on validation by more than 1 standard error"
            if promote else "does not beat base DC on validation by more than 1 standard error")}
