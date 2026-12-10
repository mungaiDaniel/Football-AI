"""Feature experiments: ablation, forward selection and a single validation scoring.

Windows (the 2022/23+ hold-out is NEVER loaded here; `HOLDOUT_START` is a hard cut-off):

* selection   2015/16-2019/20  every choice (which features to keep) is made here
* validation  2020/21-2021/22  the chosen variant is scored ONCE, at the end

Everything is walk-forward as in Step 9: the stage-1 Dixon-Coles predictions are the cached
walk-forward ones (each fitted only on matches before its 7-day block), and the stage-2
model for a block is fitted only on matches dated before that block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app.controllers import backtest_controller as bc
from app.core.config import settings
from app.ml import backtest as bt
from app.ml import evaluation as ev
from app.ml import feature_model as fm
from app.models import EuroFixture, Match, MatchWeather, MatchXG, ModelRun, Prediction, Team
from app.ml import news_signals as ns
from app.services import guardian_api, vaastav
from app.services.availability_features import availability_table
from app.services.head_to_head import head_to_head
from app.services.rest_days import rest_table

MODEL_NAME = "feature_experiment"
PROMOTION_MODEL_NAME = "feature_model_promotion"
HOLDOUT_START = date(2022, 8, 1)  # nothing on or after this date is ever read
TRAIN_START = date(2014, 8, 1)  # stage 2 learns from the xG era on
SELECTION_SEASONS = ("2015-2016", "2016-2017", "2017-2018", "2018-2019", "2019-2020")
VALIDATION_SEASONS = ("2020-2021", "2021-2022")
# Step 13b: availability and news data start in 2016/17, so its selection window is one season shorter
SELECTION_SEASONS_13B = SELECTION_SEASONS[1:]
VALIDATION_STAGE_13B = "validation_13b"
MIN_STAGE2_TRAIN = 300
MIN_COVERAGE = 0.95  # a group is testable only if its data covers this share of the windows
MIN_COVERAGE_BY_GROUP = {"news": 0.90}  # news: share of matches with >= NEWS_MIN_ARTICLES usable articles per team
# Decided by the user on 2026-12-10 after the 3-article rule gave only 69.1% coverage of the selection window:
# at least 1 usable article per team in the 7 days before kick-off (93.4%). Chosen on coverage alone, before any RPS.
NEWS_MIN_ARTICLES = 1
LEAK_MAX_GAIN = 0.005  # a news variant gaining more RPS than this over base DC is suspect (the market gap is about as big)
LEAK_CANARY_MARGIN = 0.003  # ...and so is the 0-7 day window beating the 8-14 day canary by this much and by 2 SE
BENCHMARKS = ("avg", "pinnacle")  # margin-free: average market (as in Step 9) and Pinnacle


class ExperimentError(RuntimeError):
    """The experiment cannot run (missing cache, hold-out peeking, validation already scored)."""


# ---------------------------------------------------------------------- data


@dataclass
class ExperimentData:
    df: pd.DataFrame  # indexed by match_id, oldest first
    dc_grids: dict[int, np.ndarray]  # stage-1 walk-forward grids
    coverage: dict[str, float]  # group -> share of selection+validation matches with its data
    euro_seasons: list[str] = field(default_factory=list)
    news_report: dict = field(default_factory=dict)  # per-season coverage and text-leak drops for the news signals

    @property
    def available(self) -> list[str]:
        return [g for g in fm.GROUPS if g not in fm.CANARY_GROUPS
                and self.coverage.get(g, 0.0) >= MIN_COVERAGE_BY_GROUP.get(g, MIN_COVERAGE)]

    def window_coverage(self, seasons: tuple[str, ...]) -> dict[str, float]:
        """Coverage of each group over the given seasons (from the per-match `cov_*` columns)."""
        window = self.df[self.df["season"].isin(seasons)]
        return {g: float(window[f"cov_{g}"].mean()) if f"cov_{g}" in window else self.coverage.get(g, 0.0)
                for g in fm.GROUPS}


def _day_number(dates: pd.Series) -> np.ndarray:
    return ((dates - pd.Timestamp("2000-01-01")).dt.days).to_numpy(float)


def load_data(
    db: Session, xi: float | None = None, *, extra_sources: bool = True,
    appearances: pd.DataFrame | None = None, articles: pd.DataFrame | None = None,
) -> ExperimentData:
    """Everything the experiments need, for matches before HOLDOUT_START only.

    `extra_sources`: also load the vaastav player histories and cached Guardian articles for the
    availability and news groups (pass `appearances` / `articles` to supply them directly).
    """
    xi = settings.DC_TIME_DECAY_XI if xi is None else xi
    home, away = aliased(Team), aliased(Team)
    rows = db.execute(
        select(Match.id, Match.season, Match.date, Match.home_team_id, Match.away_team_id,
               Match.home_goals, Match.away_goals, Match.home_shots_on_target, Match.away_shots_on_target,
               Match.kickoff_utc)
        .where(Match.status == "finished", Match.home_goals.is_not(None), Match.date < HOLDOUT_START)
        .order_by(Match.date, Match.id)
    ).all()
    df = pd.DataFrame(rows, columns=["match_id", "season", "date", "home_team_id", "away_team_id",
                                     "home_goals", "away_goals", "home_sot", "away_sot", "kickoff"])
    df["date"] = pd.to_datetime(df["date"])
    df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True).dt.tz_localize(None)  # naive UTC, NaT when unknown
    if df["date"].max() >= pd.Timestamp(HOLDOUT_START):  # belt and braces
        raise ExperimentError("hold-out matches were loaded")

    # stage 1: the cached walk-forward Dixon-Coles predictions
    params = bt.cache_params(xi, None, bt.BLOCK_DAYS, 10, bt.MIN_TRAIN_MATCHES)
    run = db.scalar(select(ModelRun).where(ModelRun.model_name == bt.CACHE_MODEL_NAME, ModelRun.params_json == params))
    if run is None:
        raise ExperimentError(
            f"no cached walk-forward predictions for xi={xi}; run scripts.run_backtest --mode tune first"
        )
    dc = {}
    ids = set(df["match_id"])
    for mid, eh, ea, grid in db.execute(
        select(Prediction.match_id, Prediction.exp_home_goals, Prediction.exp_away_goals, Prediction.score_grid)
        .where(Prediction.model_run_id == run.id)
    ):
        if mid in ids:
            dc[int(mid)] = (float(eh), float(ea), np.asarray(grid, dtype=float))
    df["has_dc"] = df["match_id"].isin(dc)
    df["lam_h"] = df["match_id"].map(lambda m: dc[m][0] if m in dc else np.nan)
    df["lam_a"] = df["match_id"].map(lambda m: dc[m][1] if m in dc else np.nan)
    df["rho"] = [fm.recover_rho(dc[m][2], dc[m][0], dc[m][1]) if m in dc else np.nan for m in df["match_id"]]

    # xG (Understat) and shots on target
    xg = {m: (h, a) for m, h, a in db.execute(select(MatchXG.match_id, MatchXG.home_xg, MatchXG.away_xg))}
    df["home_xg"] = df["match_id"].map(lambda m: xg[m][0] if m in xg else np.nan)
    df["away_xg"] = df["match_id"].map(lambda m: xg[m][1] if m in xg else np.nan)
    day, hid, aid = _day_number(df["date"]), df["home_team_id"].to_numpy(), df["away_team_id"].to_numpy()
    for prefix, h_col, a_col in (("xg", "home_xg", "away_xg"), ("sot", "home_sot", "away_sot")):
        form = fm.rolling_form(day, hid, aid, df[h_col].to_numpy(float), df[a_col].to_numpy(float))
        for key, values in form.items():
            df[f"{prefix}_{key}"] = values

    # rest days: Premier League plus any European fixtures we hold
    euro = pd.DataFrame(db.execute(
        select(EuroFixture.utc_date, EuroFixture.home_team_id, EuroFixture.away_team_id, EuroFixture.season)
        .where(EuroFixture.utc_date < pd.Timestamp(HOLDOUT_START, tz="UTC").to_pydatetime())
    ).all(), columns=["date", "home_team_id", "away_team_id", "season"])
    euro_seasons = sorted(euro["season"].unique().tolist()) if len(euro) else []
    rest = rest_table(df[["match_id", "date", "home_team_id", "away_team_id"]], euro.drop(columns="season"))
    df = df.join(rest, on="match_id")
    df["rest_h"], df["rest_a"] = df["home_rest"], df["away_rest"]
    df["euro_h"] = df["home_euro"].astype(float)
    df["euro_a"] = df["away_euro"].astype(float)

    df = df.join(head_to_head(df[["match_id", "date", "home_team_id", "away_team_id", "home_goals", "away_goals"]]),
                 on="match_id")

    weather = {m: (t, r, w) for m, t, r, w in db.execute(
        select(MatchWeather.match_id, MatchWeather.temperature_c, MatchWeather.rain_mm, MatchWeather.wind_kmh))}
    for k, col in enumerate(("temperature_c", "rain_mm", "wind_kmh")):
        df[col] = df["match_id"].map(lambda m: weather[m][k] if m in weather else np.nan)

    df, news_report = _add_availability_and_news(db, df, extra_sources, appearances, articles)

    df.index = pd.Index(df["match_id"].to_numpy())  # keep `match_id` as a column and index the rows by it

    window = df[df["season"].isin(SELECTION_SEASONS + VALIDATION_SEASONS)]
    coverage = {
        "xg": float(window["home_xg"].notna().mean()),
        "sot": float(window["home_sot"].notna().mean()),
        "rest": 1.0,
        "euro": float(window["season"].isin(euro_seasons).mean()),
        "home_adv": 1.0,
        "h2h": 1.0,
        "weather": float(window["temperature_c"].notna().mean()),
        "avail": float(window["cov_avail"].mean()),
        "avail_flags": float(window["cov_avail_flags"].mean()),
        "news": float(window["cov_news"].mean()),
        "news_canary": float(window["cov_news_canary"].mean()),
    }
    for g in ("xg", "sot", "weather"):
        df[f"cov_{g}"] = df[{"xg": "home_xg", "sot": "home_sot", "weather": "temperature_c"}[g]].notna()
    for g in ("rest", "home_adv", "h2h"):
        df[f"cov_{g}"] = True
    df["cov_euro"] = df["season"].isin(euro_seasons)
    return ExperimentData(df, {m: v[2] for m, v in dc.items()}, coverage, euro_seasons, news_report)


def _add_availability_and_news(
    db: Session, df: pd.DataFrame, extra_sources: bool, appearances: pd.DataFrame | None, articles: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict]:
    """Join the vaastav availability features and the Guardian news signals (NaN / 0 when there is no data).

    Also returns a report: news coverage per season (share of matches with at least
    NEWS_MIN_ARTICLES usable articles per team in the window) and the text-leak drops per season.
    """
    team_rows = db.execute(select(Team.id, Team.name, Team.short_name, Team.aliases)).all()
    names = {t[0]: t[1] for t in team_rows}
    variants = {t[1]: ns.name_variants(t[1], t[2], list(t[3] or [])) for t in team_rows}
    m = pd.DataFrame({
        "match_id": df["match_id"], "season": df["season"], "date": df["date"],
        "home_team": df["home_team_id"].map(names), "away_team": df["away_team_id"].map(names),
        "kickoff": df["kickoff"], "home_goals": df["home_goals"], "away_goals": df["away_goals"],
    })
    if appearances is None:
        if extra_sources:
            seasons = [x for x in sorted(df["season"].unique()) if x >= vaastav.FIRST_SEASON]
            appearances, _notes = vaastav.load_seasons(seasons, m)
        else:
            appearances = pd.DataFrame(columns=vaastav.COLUMNS)
    if articles is None:
        articles = guardian_api.load_articles() if extra_sources else pd.DataFrame()

    if len(appearances):
        table = availability_table(m, appearances)
        have = set(zip(appearances["club"], appearances["date"]))
        covered = [(h, d) in have and (a, d) in have for h, a, d in zip(m["home_team"], m["away_team"], m["date"])]
    else:
        table = pd.DataFrame(index=df["match_id"])
        for side in "ha":
            for col in ("miss_att", "miss_def", "gk_changed", "scorer_missing", "avail_n"):
                table[f"{col}_{side}"] = np.nan
        covered = [False] * len(m)
    df = df.join(table, on="match_id")
    df["cov_avail"] = covered
    df["cov_avail_flags"] = covered

    tags = dict(guardian_api.TAGS)
    news = ns.signals_table(m, articles, tags, names=variants)
    canary = ns.signals_table(m, articles, tags, names=variants, window_days=(8, 14))
    canary = canary.rename(columns={c: c.replace("news_", "newsc_", 1) for c in canary.columns})
    df = df.join(news, on="match_id").join(canary, on="match_id")
    enough = NEWS_MIN_ARTICLES
    df["cov_news"] = (df["news_n_h"] >= enough) & (df["news_n_a"] >= enough) if len(articles) else False
    df["cov_news_canary"] = (df["newsc_n_h"] >= enough) & (df["newsc_n_a"] >= enough) if len(articles) else False
    report = {
        "coverage_by_season": {s_: float(v) for s_, v in df.groupby("season")["cov_news"].mean().items()},
        "text_leak_dropped": news.attrs.get("text_leak_dropped", {}),
        "min_articles": enough,
    }
    return df, report


# ---------------------------------------------------------------------- running a variant


def run_variant(
    data: ExperimentData, groups: tuple[str, ...], seasons: tuple[str, ...], alpha: float = fm.ALPHA,
) -> tuple[dict[int, np.ndarray], int]:
    """Walk-forward stage-2 predictions for `seasons`: match id -> grid, and blocks that fell back to DC.

    Each 7-day block is predicted by a model fitted ONLY on matches dated before the block
    (and from TRAIN_START on). If there is too little to fit on, the block keeps its
    Dixon-Coles grid and is counted.
    """
    df = data.df
    usable = df[df["has_dc"]]
    grids: dict[int, np.ndarray] = {}
    fallback = 0
    for season in seasons:
        season_df = usable[usable["season"] == season]
        for block in bt.make_blocks(season_df[["match_id", "date"]], season):
            start = pd.Timestamp(block.start)
            train = usable[(usable["date"] >= pd.Timestamp(TRAIN_START)) & (usable["date"] < start)]
            rows = season_df.loc[list(block.match_ids)]
            if len(train) < MIN_STAGE2_TRAIN:
                fallback += 1
                grids.update({m: data.dc_grids[m] for m in block.match_ids})
                continue
            model = fm.FeatureModel(groups, alpha, settings.MAX_GOALS).fit(train)
            grids.update(model.predict_grids(rows))
    return grids, fallback


# ---------------------------------------------------------------------- scoring


def _ece(bins: list[dict]) -> float:
    total = sum(b["n"] for b in bins)
    return float(sum(b["n"] * abs(b["observed"] - b["mean_forecast"]) for b in bins) / total) if total else float("nan")


def score_grids(db: Session, grids: dict[int, np.ndarray]) -> tuple[dict, dict[int, float]]:
    """Metrics for a set of grids, and per-match RPS (for paired comparisons)."""
    records = bc.records_from_grids(db, grids, BENCHMARKS)
    probs, y = ev.forecasts_1x2(records)
    s = ev.score_1x2(probs, y)
    per_match = dict(zip((r.match_id for r in records), ev.rps_each(probs, y).tolist()))
    bins = ev.calibration_bins(probs.ravel(), np.eye(3)[y].ravel())
    metrics: dict = {
        "n": s["n"], "rps": s["rps"], "rps_se": s["rps_se"], "log_loss": s["log_loss"], "brier": s["brier"],
        "accuracy": s["accuracy"], "ece": _ece(bins), "calibration": bins,
        "first_date": records[0].date.isoformat(), "last_date": records[-1].date.isoformat(),
    }
    for book in BENCHMARKS:
        v = ev.score_1x2_vs_market(records, book)
        metrics[f"vs_{book}"] = None if v is None else {
            "n": v["model"]["n"], "model_rps": v["model"]["rps"], "market_rps": v["market"]["rps"],
            "gap": v["rps_diff"], "gap_se": v["rps_diff_se"], "closing_share": v["closing_share"],
        }
    return metrics, per_match


def paired(a: dict[int, float], b: dict[int, float]) -> tuple[float, float, int]:
    """(mean(a - b), standard error, n) over the matches both have."""
    ids = sorted(set(a) & set(b))
    diff, se = ev.paired_difference(np.array([a[i] for i in ids]), np.array([b[i] for i in ids]))
    return diff, se, len(ids)


@dataclass
class Variant:
    name: str
    groups: tuple[str, ...] | None  # None: plain Dixon-Coles, no stage 2
    metrics: dict
    per_match: dict[int, float]
    fallback_blocks: int = 0
    vs_base: dict | None = None  # paired RPS difference to base DC: {"diff", "se", "n"}


def variant_name(groups: tuple[str, ...] | None) -> str:
    if groups is None:
        return "base DC"
    return "DC + calibration only" if not groups else "DC + " + " + ".join(groups)


def evaluate(db: Session, data: ExperimentData, groups: tuple[str, ...] | None, seasons: tuple[str, ...],
             alpha: float = fm.ALPHA) -> Variant:
    if groups is None:
        wanted = set(data.df.index[data.df["season"].isin(seasons) & data.df["has_dc"]])
        grids, fallback = {m: g for m, g in data.dc_grids.items() if m in wanted}, 0
    else:
        grids, fallback = run_variant(data, groups, seasons, alpha)
    metrics, per_match = score_grids(db, grids)
    return Variant(variant_name(groups), groups, metrics, per_match, fallback)


# ---------------------------------------------------------------------- selection


@dataclass
class SelectionResult:
    variants: list[Variant]  # base, calibration-only, each group alone, then every selection step tried
    chosen: tuple[str, ...] | None  # None: plain Dixon-Coles won
    path: list[dict]  # one entry per forward-selection round
    unavailable: dict[str, float]  # group -> coverage, for groups that could not be tested


def run_selection(
    db: Session, data: ExperimentData, *, alpha: float = fm.ALPHA, groups: list[str] | None = None,
    progress: Callable[[str], None] | None = None, seasons: tuple[str, ...] = SELECTION_SEASONS,
) -> SelectionResult:
    """Ablation and forward selection on the selection window (no validation data touched)."""
    say = progress or (lambda _m: None)
    if set(seasons) & set(VALIDATION_SEASONS):
        raise ExperimentError("selection may not use the validation seasons")
    testable = [g for g in (groups or data.available) if g in data.available]
    unavailable = {g: data.coverage.get(g, 0.0) for g in fm.GROUPS if g not in data.available}

    cache: dict[tuple[str, ...] | None, Variant] = {}

    def get(gs: tuple[str, ...] | None) -> Variant:
        key = None if gs is None else tuple(sorted(gs, key=list(fm.GROUPS).index))
        if key not in cache:
            say(f"  evaluating {variant_name(key)}")
            v = evaluate(db, data, key, seasons, alpha)
            base = cache.get(None)
            if base is not None and key is not None:
                d, se, n = paired(base.per_match, v.per_match)  # base - variant: positive = variant better
                v.vs_base = {"diff": d, "se": se, "n": n}
            cache[key] = v
        return cache[key]

    base = get(None)
    get(())
    for g in testable:
        get((g,))

    current: tuple[str, ...] | None = None
    path = []
    remaining = list(testable)
    while remaining:
        cur = get(current)
        scored = []
        for g in remaining:
            cand = get(tuple(sorted(set(current or ()) | {g}, key=list(fm.GROUPS).index)))
            d, se, _ = paired(cur.per_match, cand.per_match)  # positive: candidate beats current
            scored.append((cand.metrics["rps"], g, cand, d, se))
        rps, g, cand, d, se = min(scored, key=lambda s: s[0])
        accepted = d > se
        path.append({
            "from": cur.name, "tried": {s[1]: {"rps": s[0], "gain": s[3], "se": s[4]} for s in scored},
            "best": g, "gain": d, "se": se, "accepted": accepted,
        })
        if not accepted:
            break
        current = cand.groups
        remaining.remove(g)

    return SelectionResult(list(cache.values()), current, path, unavailable)


# ---------------------------------------------------------------------- leak canary


def run_canary(db: Session, data: ExperimentData, sel: SelectionResult, seasons: tuple[str, ...],
               alpha: float = fm.ALPHA) -> dict:
    """Control for look-ahead in the news signals, and the stop rules that go with it.

    The canary is the news group computed from 8-14 days before kick-off: it cannot know about
    the match, so a real effect should be weaker there. A leak shows as (a) any variant that
    contains the news group beating base DC by more than LEAK_MAX_GAIN RPS (about the size of the
    whole gap to the market), (b) the canary itself doing so, or (c) the 0-7 day window beating
    the canary by more than LEAK_CANARY_MARGIN and by more than 2 standard errors.
    Returns a report dict with `suspected_leak` and the reasons; `variant` is the canary Variant
    (None when the news data is missing).
    """
    base = next(v for v in sel.variants if v.groups is None)
    news = next((v for v in sel.variants if v.groups == ("news",)), None)
    if "news" not in {g for v in sel.variants for g in (v.groups or ())} or news is None:
        return {"tested": False, "suspected_leak": False, "reasons": [], "variant": None}
    canary = evaluate(db, data, ("news_canary",), seasons, alpha)
    d, se, n = paired(base.per_match, canary.per_match)
    canary.vs_base = {"diff": d, "se": se, "n": n}
    near_vs_far, near_se, _ = paired(canary.per_match, news.per_match)  # positive: 0-7 days beats 8-14 days
    gains = {v.name: v.vs_base["diff"] for v in sel.variants if v.groups and "news" in v.groups and v.vs_base}
    reasons = []
    for name, gain in gains.items():
        if gain > LEAK_MAX_GAIN:
            reasons.append(f"{name} beats base DC by {gain:+.4f} RPS (more than {LEAK_MAX_GAIN})")
    if d > LEAK_MAX_GAIN:
        reasons.append(f"the 8-14 day canary beats base DC by {d:+.4f} RPS (more than {LEAK_MAX_GAIN})")
    if near_vs_far > LEAK_CANARY_MARGIN and near_vs_far > 2 * near_se:
        reasons.append(f"the 0-7 day window beats the 8-14 day canary by {near_vs_far:+.4f} RPS "
                       f"(+/-{near_se:.4f}; margin {LEAK_CANARY_MARGIN} and 2 SE)")
    return {"tested": True, "suspected_leak": bool(reasons), "reasons": reasons, "variant": canary,
            "news_gain": gains.get("DC + news"), "canary_gain": d, "canary_gain_se": se,
            "near_beats_far": near_vs_far, "near_beats_far_se": near_se, "max_news_gain": max(gains.values(), default=None)}


# ---------------------------------------------------------------------- validation (scored once)


def validation_scored(db: Session, stage: str = "validation") -> ModelRun | None:
    """The ModelRun of an earlier validation scoring of this experiment `stage`, if any."""
    return db.scalar(select(ModelRun).where(
        ModelRun.model_name == MODEL_NAME, ModelRun.params_json["stage"].astext == stage
    ).order_by(ModelRun.id.desc()))


def run_validation(
    db: Session, data: ExperimentData, chosen: tuple[str, ...] | None, *, alpha: float = fm.ALPHA,
    force: bool = False, seasons: tuple[str, ...] = VALIDATION_SEASONS, stage: str = "validation",
) -> dict:
    """Score the chosen variant (and base DC) once on the validation window.

    Refuses a second scoring: re-running validation with other choices would turn it into
    another selection set. Returns both variants, the paired difference and the promotion call.
    """
    used = validation_scored(db, stage)
    if used is not None and not force:
        raise ExperimentError(
            f"the validation window was already scored (run {used.id}). Scoring it again with other "
            "choices would be peeking; pass force to override."
        )
    base = evaluate(db, data, None, seasons, alpha)
    if chosen is None:
        return {"base": base, "chosen": None, "gain": None, "promote": False,
                "reason": "forward selection kept plain Dixon-Coles, so there is nothing to promote"}
    cand = evaluate(db, data, chosen, seasons, alpha)
    d, se, n = paired(base.per_match, cand.per_match)  # positive: candidate beats base
    cand.vs_base = {"diff": d, "se": se, "n": n}
    beats = d > se
    return {
        "base": base, "chosen": cand, "gain": {"diff": d, "se": se, "n": n}, "promote": beats,
        "reason": ("beats base DC on validation by more than 1 standard error" if beats
                   else "does not beat base DC on validation by more than 1 standard error"),
    }


# ---------------------------------------------------------------------- storing


def store_variant(db: Session, v: Variant, *, stage: str, seasons: tuple[str, ...], alpha: float,
                  extra: dict | None = None) -> ModelRun:
    """Save one variant as a ModelRun (caller commits)."""
    run = ModelRun(
        model_name=MODEL_NAME,
        params_json={"variant": v.name, "groups": None if v.groups is None else list(v.groups), "stage": stage,
                     "seasons": list(seasons), "alpha": alpha, "dc_xi": settings.DC_TIME_DECAY_XI,
                     "train_start": TRAIN_START.isoformat(), **(extra or {})},
        trained_up_to=date.fromisoformat(v.metrics["last_date"]),
        metrics_json={**v.metrics, "vs_base": v.vs_base, "fallback_blocks": v.fallback_blocks},
    )
    db.add(run)
    db.flush()
    return run


def store_promotion(db: Session, chosen: Variant, alpha: float, validation_run_id: int) -> ModelRun:
    """Record that a variant earned promotion. It starts its own live record from this date.

    This does not change the live prediction model; wiring it in is a separate, explicit step.
    """
    run = ModelRun(
        model_name=PROMOTION_MODEL_NAME,
        params_json={"groups": list(chosen.groups or ()), "alpha": alpha, "dc_xi": settings.DC_TIME_DECAY_XI,
                     "validation_run_id": validation_run_id, "promoted_on": date.today().isoformat()},
        trained_up_to=None,
        metrics_json={"validation": chosen.metrics, "vs_base": chosen.vs_base},
    )
    db.add(run)
    db.flush()
    return run
