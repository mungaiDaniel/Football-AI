"""Ablation, forward selection, the one-shot validation guard and the hold-out cut-off.

A synthetic league stands in for the real data. Its goals follow a "true" lambda, and a
rest-day advantage can be planted that lambda knows nothing about, so we know what the
framework should find: the rest group when the effect is there, nothing when it is not.
(The planted effect favours one side. An effect that scaled both teams' goals alike would
barely move the 1X2 probabilities, and the 1X2 RPS used for selection could not see it.)
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.ml import experiments as ex
from app.ml import feature_model as fm
from app.models import Match, ModelRun, Team

SEASONS = ("2014-2015", "2015-2016", "2016-2017", "2017-2018", "2018-2019", "2019-2020", "2020-2021", "2021-2022")
TEAMS = [f"XP Club {k:02d}" for k in range(20)]


def forget_real_validation(db: Session) -> None:
    """The real database already holds the one validation scoring; hide it inside this rolled-back test."""
    db.execute(delete(ModelRun).where(ModelRun.model_name == ex.MODEL_NAME, ModelRun.params_json["stage"].astext == "validation"))


def build_world(db: Session, rest_effect: float, seed: int = 11) -> ex.ExperimentData:
    """Eight seasons of a 20-team league with Dixon-Coles-like lambdas and an optional rest-day effect."""
    forget_real_validation(db)
    rng = np.random.default_rng(seed)
    teams = [Team(name=n) for n in TEAMS]
    db.add_all(teams)
    db.flush()
    strength = rng.normal(0, 0.25, 20)
    rows = []
    for si, season in enumerate(SEASONS):
        start = date(2014 + si, 8, 8)
        pairs = [(h, a) for h in range(20) for a in range(20) if h != a]
        rng.shuffle(pairs)
        for k, (h, a) in enumerate(pairs):
            day = start + timedelta(days=7 * (k // 10))
            lam_h = float(np.exp(0.3 + strength[h] - 0.5 * strength[a]))
            lam_a = float(np.exp(strength[a] - 0.5 * strength[h]))
            rest_h, rest_a = float(rng.integers(2, 9)), float(rng.integers(2, 9))
            tilt = float(np.exp(rest_effect * (rest_h - rest_a) / 2.8))  # more rest: more home goals, fewer away
            hg, ag = int(rng.poisson(lam_h * tilt)), int(rng.poisson(lam_a / tilt))
            rows.append((season, day, h, a, hg, ag, lam_h, lam_a, rest_h, rest_a))
    matches = [Match(season=s, date=d, status="finished", home_team_id=teams[h].id, away_team_id=teams[a].id,
                     home_goals=hg, away_goals=ag) for s, d, h, a, hg, ag, *_ in rows]
    db.add_all(matches)
    db.flush()
    df = pd.DataFrame({
        "match_id": [m.id for m in matches], "season": [r[0] for r in rows], "date": pd.to_datetime([r[1] for r in rows]),
        "home_team_id": [teams[r[2]].id for r in rows], "away_team_id": [teams[r[3]].id for r in rows],
        "home_goals": [r[4] for r in rows], "away_goals": [r[5] for r in rows],
        "lam_h": [r[6] for r in rows], "lam_a": [r[7] for r in rows], "rho": -0.05, "has_dc": True,
        "rest_h": [r[8] for r in rows], "rest_a": [r[9] for r in rows],
    })
    rng2 = np.random.default_rng(seed + 1)  # weather is pure noise here
    df["wind_kmh"] = rng2.normal(15, 6, len(df))
    df["temperature_c"] = rng2.normal(10, 5, len(df))
    df["rain_mm"] = rng2.exponential(0.3, len(df))
    df.index = df["match_id"].to_numpy()
    grids = {int(m): fm.build_grid(h, a, -0.05, 10) for m, h, a in zip(df["match_id"], df["lam_h"], df["lam_a"])}
    coverage = {g: 0.0 for g in fm.GROUPS} | {"weather": 1.0, "rest": 1.0}
    return ex.ExperimentData(df, grids, coverage)


SEL = ("2015-2016", "2016-2017")  # shorter than the real window so the tests stay quick
VAL = ("2020-2021", "2021-2022")


def test_a_planted_effect_is_selected_and_noise_is_not(db: Session) -> None:
    data = build_world(db, rest_effect=0.3)
    res = ex.run_selection(db, data, groups=["weather", "rest"], seasons=SEL)
    names = [v.name for v in res.variants]
    assert names[:2] == ["base DC", "DC + calibration only"] and "DC + weather" in names and "DC + rest" in names
    assert res.chosen == ("rest",)  # the real effect, and not the noise group on top of it
    first = res.path[0]
    assert first["best"] == "rest" and first["accepted"] and first["gain"] > first["se"] > 0
    assert res.path[-1]["accepted"] is False  # weather was tried on top of rest and refused
    rest = next(v for v in res.variants if v.name == "DC + rest")
    assert rest.vs_base["diff"] > rest.vs_base["se"]
    base = res.variants[0]
    assert rest.metrics["rps"] < base.metrics["rps"] and rest.metrics["n"] == base.metrics["n"] == 760


def test_with_no_real_effect_plain_dixon_coles_is_kept(db: Session) -> None:
    # A "more than 1 standard error" rule lets pure noise through about one time in six (seed 5
    # does exactly that), so the seed is fixed here; the point is that a gain of at most 1 SE is refused.
    data = build_world(db, rest_effect=0.0, seed=6)
    res = ex.run_selection(db, data, groups=["weather"], seasons=SEL)
    assert res.chosen is None
    assert len(res.path) == 1 and not res.path[0]["accepted"] and res.path[0]["gain"] <= res.path[0]["se"]


def test_groups_without_data_are_not_tested_and_are_listed(db: Session) -> None:
    data = build_world(db, rest_effect=0.0)
    res = ex.run_selection(db, data, groups=["weather", "xg", "euro"], seasons=SEL)  # xg, euro have no data
    tested = {v.name for v in res.variants}
    assert "DC + xg" not in tested and "DC + euro" not in tested
    assert set(res.unavailable) == set(fm.GROUPS) - {"weather", "rest"}
    assert res.unavailable["xg"] == 0.0 and data.available == ["rest", "weather"]


def test_selection_refuses_validation_seasons(db: Session) -> None:
    data = build_world(db, rest_effect=0.0)
    with pytest.raises(ex.ExperimentError, match="validation"):
        ex.run_selection(db, data, groups=["weather"], seasons=("2019-2020", "2020-2021"))


def test_validation_is_scored_once_and_promotion_needs_a_clear_win(db: Session) -> None:
    data = build_world(db, rest_effect=0.3)
    res = ex.run_validation(db, data, ("rest",), seasons=VAL)
    assert res["promote"] is True and res["gain"]["diff"] > res["gain"]["se"]
    assert res["chosen"].metrics["rps"] < res["base"].metrics["rps"]

    run = ex.store_variant(db, res["base"], stage="validation", seasons=VAL, alpha=fm.ALPHA)
    assert ex.validation_scored(db).id == run.id
    with pytest.raises(ex.ExperimentError, match="already scored"):
        ex.run_validation(db, data, ("rest",), seasons=VAL)  # a second look is refused
    assert ex.run_validation(db, data, ("rest",), seasons=VAL, force=True)["promote"]


def test_a_variant_that_does_not_beat_base_is_not_promoted(db: Session) -> None:
    data = build_world(db, rest_effect=0.0, seed=6)
    res = ex.run_validation(db, data, ("weather",), seasons=VAL)  # noise group
    assert res["promote"] is False and "does not beat" in res["reason"]
    assert ex.run_validation(db, data, None, seasons=VAL, force=True)["reason"].startswith("forward selection kept")


def test_every_variant_is_stored_as_a_model_run_and_promotion_is_recorded(db: Session) -> None:
    data = build_world(db, rest_effect=0.3)
    res = ex.run_selection(db, data, groups=["rest"], seasons=SEL)
    runs = [ex.store_variant(db, v, stage="selection", seasons=SEL, alpha=fm.ALPHA) for v in res.variants]
    stored = list(db.scalars(select(ModelRun).where(ModelRun.id.in_([r.id for r in runs]))))
    assert {r.model_name for r in stored} == {ex.MODEL_NAME}
    assert {r.params_json["variant"] for r in stored} == {v.name for v in res.variants}
    assert all(r.params_json["stage"] == "selection" and r.metrics_json["rps"] > 0 for r in stored)
    rest = next(r for r in stored if r.params_json["groups"] == ["rest"])
    assert rest.metrics_json["vs_base"]["diff"] > 0 and rest.trained_up_to is not None

    promo = ex.store_promotion(db, res.variants[2], fm.ALPHA, runs[0].id)
    assert promo.model_name == ex.PROMOTION_MODEL_NAME and promo.params_json["promoted_on"] == date.today().isoformat()
    assert promo.params_json["groups"] == ["rest"]


def test_paired_difference_and_names() -> None:
    d, se, n = ex.paired({1: 0.30, 2: 0.20, 3: 0.40}, {1: 0.25, 2: 0.20, 3: 0.30, 4: 9.0})
    assert n == 3 and d == pytest.approx(0.05) and se > 0
    assert ex.variant_name(None) == "base DC" and ex.variant_name(()) == "DC + calibration only"
    assert ex.variant_name(("rest", "weather")) == "DC + rest + weather"


def test_the_holdout_is_never_loaded_from_the_real_database(db: Session) -> None:
    from app.ml import backtest as bt

    params = bt.cache_params(ex.settings.DC_TIME_DECAY_XI, None, bt.BLOCK_DAYS, 10, bt.MIN_TRAIN_MATCHES)
    if db.scalar(select(ModelRun).where(ModelRun.model_name == bt.CACHE_MODEL_NAME, ModelRun.params_json == params)) is None:
        pytest.skip("no cached walk-forward predictions in this database")
    data = ex.load_data(db, extra_sources=False)
    assert data.df["date"].max() < pd.Timestamp(ex.HOLDOUT_START)
    assert data.df["season"].max() == "2021-2022"
    assert not set(data.df["season"]) & {"2022-2023", "2023-2024", "2024-2025", "2025-2026", "2026-2027"}
    assert not set(data.dc_grids) - set(data.df.index)
    window = data.df[data.df["season"].isin(ex.SELECTION_SEASONS + ex.VALIDATION_SEASONS)]
    assert window["has_dc"].all()  # stage-1 predictions cover every selection and validation match
    # features look only backwards: the first match of a team's history has no head-to-head yet
    assert data.df["h2h_n"].min() == 0 and data.df["h2h_n"].max() == 6


# ------------------------------------------------------------------ leak canary


def _variant(name, groups, per_match, base=None):
    v = ex.Variant(name, groups, {"rps": float(np.mean(list(per_match.values())))}, per_match)
    if base is not None:
        d, se, n = ex.paired(base.per_match, v.per_match)
        v.vs_base = {"diff": d, "se": se, "n": n}
    return v


def _canary_report(monkeypatch, news_shift: float, canary_shift: float) -> dict:
    rng = np.random.default_rng(3)
    base_scores = {i: 0.20 + float(x) for i, x in enumerate(rng.normal(0, 0.05, 600))}
    base = _variant("base DC", None, base_scores)
    news = _variant("DC + news", ("news",), {i: s - news_shift for i, s in base_scores.items()}, base)
    canary = _variant("DC + news_canary", ("news_canary",), {i: s - canary_shift for i, s in base_scores.items()})
    monkeypatch.setattr(ex, "evaluate", lambda *a, **k: canary)
    sel = ex.SelectionResult([base, news], None, [], {})
    return ex.run_canary(None, None, sel, ex.SELECTION_SEASONS_13B)


def test_canary_stays_quiet_for_a_small_effect_that_is_not_stronger_near_the_match(monkeypatch) -> None:
    report = _canary_report(monkeypatch, news_shift=0.001, canary_shift=0.001)
    assert report["tested"] and not report["suspected_leak"]


def test_canary_flags_an_implausibly_large_gain(monkeypatch) -> None:
    report = _canary_report(monkeypatch, news_shift=0.006, canary_shift=0.006)
    assert report["suspected_leak"] and any("more than 0.005" in r for r in report["reasons"])


def test_canary_flags_a_signal_far_stronger_near_the_match_than_in_the_control_window(monkeypatch) -> None:
    report = _canary_report(monkeypatch, news_shift=0.004, canary_shift=0.0)
    assert report["suspected_leak"] and any("beats the 8-14 day canary" in r for r in report["reasons"])
    assert not any("more than 0.005" in r for r in report["reasons"])


def test_canary_is_not_run_when_the_news_group_was_not_testable(monkeypatch) -> None:
    base = _variant("base DC", None, {i: 0.2 for i in range(50)})
    assert ex.run_canary(None, None, ex.SelectionResult([base], None, [], {}), ex.SELECTION_SEASONS_13B)["tested"] is False


def test_the_canary_group_is_never_offered_to_forward_selection() -> None:
    data = ex.ExperimentData(pd.DataFrame(), {}, {g: 1.0 for g in fm.GROUPS}, [])
    assert "news_canary" not in data.available and "news" in data.available
    data.coverage["news"] = 0.89  # below the 90% bar for news
    assert "news" not in data.available
