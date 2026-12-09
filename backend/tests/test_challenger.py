"""The live challenger: leak-free form features, separate per-model records, duplicate marking."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from penaltyblog.models import create_dixon_coles_grid
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.controllers import challenger_controller as cc
from app.controllers import prediction_controller as pc
from app.ml import challenger as ch
from app.models import ModelRun, Prediction
from tests.test_prediction_controller import NOW, League, add_closing_odds, league  # noqa: F401


def _frame(n: int, sot_last: float) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="7D"),
        "home_team_id": [1] * n, "away_team_id": [2] * n,
        "home_sot": [4.0] * (n - 1) + [sot_last], "away_sot": [3.0] * n,
    })


def test_form_ignores_the_match_itself_and_fixtures() -> None:
    fix = pd.DataFrame({"date": [pd.Timestamp("2021-01-01")], "home_team_id": [1], "away_team_id": [2]})
    low, _ = ch.with_sot_form(_frame(8, 1.0), fix)
    high, fixture_form = ch.with_sot_form(_frame(8, 20.0), fix)
    # the last match's own shots never enter its own form
    assert low["sot_att_h"].iloc[-1] == pytest.approx(high["sot_att_h"].iloc[-1])
    # but they do enter the later fixture's form
    _, fixture_low = ch.with_sot_form(_frame(8, 1.0), fix)
    assert fixture_form["sot_att_h"].iloc[0] > fixture_low["sot_att_h"].iloc[0]


def test_unsupported_groups_and_small_training_sets_are_refused() -> None:
    with pytest.raises(ch.ChallengerError):
        ch.check_groups(("sot", "weather"))
    with pytest.raises(ch.ChallengerError):
        ch.fit(pd.DataFrame(), ("sot",), 0.1, 10)


def _store(db: Session, name: str, match, probs_shift: float, when) -> None:
    run = ModelRun(model_name=name, params_json={"t": name}, trained_up_to=None, metrics_json={})
    db.add(run)
    db.flush()
    grid = np.asarray(create_dixon_coles_grid(1.4 + probs_shift, 1.1, -0.05, max_goals=10).grid, dtype=float)
    db.add(Prediction(match_id=match.id, model_run_id=run.id, created_at=when, exp_home_goals=1.4,
                      exp_away_goals=1.1, score_grid=grid.tolist()))
    db.flush()


def test_each_model_is_scored_from_its_own_start_and_compared_head_to_head(db: Session, league: League) -> None:
    db.execute(delete(ModelRun).where(ModelRun.model_name == pc.CHALLENGER_MODEL_NAME))
    early, late = NOW - timedelta(days=1), NOW
    # the live model predicted both fixtures; the challenger only the second (it started later)
    _store(db, pc.LIVE_MODEL_NAME, league.in1, 0.0, early)
    _store(db, pc.LIVE_MODEL_NAME, league.in2, 0.0, early)
    _store(db, pc.CHALLENGER_MODEL_NAME, league.in2, 0.3, late)
    league.finish(league.in1, 2, 1)
    league.finish(league.in2, 2, 0)
    add_closing_odds(db, league.in1)
    add_closing_odds(db, league.in2)

    rec = pc.live_record(db)
    assert rec.matches_scored == 2 and rec.challenger.matches_scored == 1
    assert rec.started == early.date() and rec.challenger.started == late.date()  # own start dates
    assert rec.versus.matches == 1  # only the match both models predicted
    assert rec.versus.rps_diff == pytest.approx(rec.versus.challenger_rps - rec.versus.live_rps)


def test_no_challenger_predictions_gives_an_empty_record(db: Session, league: League) -> None:
    db.execute(delete(ModelRun).where(ModelRun.model_name == pc.CHALLENGER_MODEL_NAME))
    rec = pc.live_record(db)
    assert rec.challenger.predictions_made == 0 and rec.challenger.matches_scored == 0
    assert rec.versus.matches == 0 and rec.versus.rps_diff is None


def test_challenger_is_not_what_the_app_shows(db: Session, league: League) -> None:
    db.execute(delete(ModelRun).where(ModelRun.model_name == pc.CHALLENGER_MODEL_NAME))
    _store(db, pc.CHALLENGER_MODEL_NAME, league.in1, 0.3, NOW)
    shown = {u.fixture.id: u.prediction for u in pc.upcoming_predictions(db, 14, NOW)}
    assert shown[league.in1.id] is None  # only dc_live predictions are shown


def test_refresh_without_a_promotion_is_unavailable(db: Session, league: League, monkeypatch) -> None:
    db.execute(delete(ModelRun).where(ModelRun.model_name.in_(["feature_model_promotion"])))
    with pytest.raises(cc.ChallengerUnavailable):
        cc.refresh_challenger(db, now=NOW)


def test_duplicates_are_marked_not_deleted_and_marking_is_idempotent(db: Session) -> None:
    runs = [ModelRun(model_name="feature_experiment", params_json={}, metrics_json={"rps": 0.2}) for _ in range(2)]
    db.add_all(runs)
    db.flush()
    ids = tuple(r.id for r in runs)
    assert cc.mark_duplicate_runs(db, ids) == list(ids)
    assert cc.mark_duplicate_runs(db, ids) == []
    for r in db.scalars(select(ModelRun).where(ModelRun.id.in_(ids))):
        assert r.metrics_json["duplicate"] is True and r.metrics_json["rps"] == 0.2


def test_a_superseded_promotion_is_ignored_by_the_challenger(db: Session) -> None:
    db.execute(delete(ModelRun).where(ModelRun.model_name == "feature_model_promotion"))
    good = ModelRun(model_name="feature_model_promotion", params_json={"groups": ["sot"], "alpha": 0.1}, metrics_json={})
    bad = ModelRun(model_name="feature_model_promotion", params_json={"groups": ["sot"], "alpha": 0.1}, metrics_json={})
    db.add_all([good, bad])
    db.flush()
    assert cc.promoted_run(db).id == bad.id  # the latest wins...
    assert cc.mark_superseded(db, (bad.id,), "test") == [bad.id] and cc.mark_superseded(db, (bad.id,), "test") == []
    assert cc.promoted_run(db).id == good.id  # ...until it is superseded
    assert bad.metrics_json["superseded"] is True and bad.metrics_json["superseded_reason"] == "test"
