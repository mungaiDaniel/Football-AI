"""Live predictions from the promoted feature model, stored as a challenger ("dc_sot_live").

The app keeps showing "dc_live". The challenger is built on the live Dixon-Coles prediction
of each fixture (so it must run after prediction_controller.refresh_predictions), is stored
append-only in its own ModelRuns, and is scored by prediction_controller's live record from
its own first prediction. Stage 2 is fitted only on matches already played, using the cached
walk-forward Dixon-Coles predictions (each made before its match).
"""

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session

from app.controllers import fixture_controller
from app.controllers import prediction_controller as pc
from app.core.config import settings
from app.ml import backtest as bt
from app.ml import challenger as ch
from app.ml import experiments as ex
from app.ml import markets
from app.models import MarketPrice, Match, ModelRun, Prediction
from app.schemas.prediction import RefreshReportOut


class ChallengerUnavailable(RuntimeError):
    """No promoted model, or nothing to build it from."""


def promoted_run(db: Session) -> ModelRun:
    """The latest promotion record that has not been marked superseded (written by the experiments)."""
    run = db.scalar(select(ModelRun).where(ModelRun.model_name == ex.PROMOTION_MODEL_NAME,
                                           ModelRun.metrics_json["superseded"].astext.is_(None))
                    .order_by(ModelRun.id.desc()))
    if run is None:
        raise ChallengerUnavailable("no promoted feature model on record")
    return run


def _training_history(db: Session, cutoff: date) -> pd.DataFrame:
    """Finished matches before `cutoff` with shots on target, and their cached walk-forward DC predictions."""
    rows = db.execute(
        select(Match.id, Match.date, Match.home_team_id, Match.away_team_id, Match.home_goals, Match.away_goals,
               Match.home_shots_on_target, Match.away_shots_on_target)
        .where(Match.status == "finished", Match.home_goals.is_not(None), Match.date < cutoff)
        .order_by(Match.date, Match.id)).all()
    df = pd.DataFrame(rows, columns=["match_id", "date", "home_team_id", "away_team_id", "home_goals",
                                     "away_goals", "home_sot", "away_sot"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def _cached_dc(db: Session) -> pd.DataFrame:
    params = bt.cache_params(settings.DC_TIME_DECAY_XI, None, bt.BLOCK_DAYS, 10, bt.MIN_TRAIN_MATCHES)
    run = db.scalar(select(ModelRun).where(ModelRun.model_name == bt.CACHE_MODEL_NAME, ModelRun.params_json == params))
    if run is None:
        raise ChallengerUnavailable("no cached walk-forward Dixon-Coles predictions (run scripts.run_backtest --mode tune)")
    rows = db.execute(select(Prediction.match_id, Prediction.exp_home_goals, Prediction.exp_away_goals,
                             Prediction.score_grid).where(Prediction.model_run_id == run.id)).all()
    return ch.lambda_frame([(int(m), float(h), float(a), g) for m, h, a, g in rows])


def _latest_live_dc(db: Session, fixture_ids: list[int]) -> dict[int, Prediction]:
    return {mid: preds[-1] for mid, preds in pc._live_predictions(db, fixture_ids).items()}


def refresh_challenger(db: Session, days: int | None = None, now: datetime | None = None,
                       force: bool = False) -> RefreshReportOut:
    """Store a dc_sot_live prediction for each upcoming fixture that has a live dc_live prediction. Commits."""
    now = pc._utc(now or datetime.now(timezone.utc))
    days = days or settings.PREDICTION_DAYS_AHEAD
    promo = promoted_run(db)
    groups, alpha = tuple(promo.params_json["groups"]), float(promo.params_json["alpha"])
    ch.check_groups(groups)

    fixtures = fixture_controller.upcoming_fixtures(db, days, now)
    base = _latest_live_dc(db, [f.id for f in fixtures])
    fixtures = [f for f in fixtures if f.id in base]
    if not fixtures:
        return RefreshReportOut(created=False, model_run_id=0, fixtures_predicted=0, market_rows=0, n_matches=0,
                                trained_up_to=None, xi=settings.DC_TIME_DECAY_XI,
                                message="challenger: no fixtures with a live prediction")

    history = _training_history(db, now.date() + pd.Timedelta(days=1))
    if history.empty:
        raise ChallengerUnavailable("no finished matches")
    last_date = history["date"].max().date()
    dc_run_ids = sorted({base[f.id].model_run_id for f in fixtures})
    params = {"kind": "live", "groups": list(groups), "alpha": alpha, "promotion_run_id": promo.id,
              "dc_live_run_ids": dc_run_ids, "n_matches": len(history), "last_match_date": last_date.isoformat()}
    ids = [f.id for f in fixtures]
    if not force:
        previous = db.scalar(select(ModelRun).where(ModelRun.model_name == pc.CHALLENGER_MODEL_NAME,
                                                    ModelRun.params_json == params).order_by(ModelRun.id.desc()))
        if previous is not None and pc._covered(db, previous.id, ids):
            return RefreshReportOut(created=False, model_run_id=previous.id, fixtures_predicted=0, market_rows=0,
                                    n_matches=len(history), trained_up_to=last_date, xi=settings.DC_TIME_DECAY_XI,
                                    message="challenger up to date: nothing new since the last run")

    fx = _fixture_frame(db, ids)
    hist, fx = ch.with_sot_form(history, fx)
    dc = _cached_dc(db)
    train = hist.merge(dc, on="match_id")
    train = train[train["date"] >= pd.Timestamp(ex.TRAIN_START)].set_index("match_id", drop=False)
    model = ch.fit(train, groups, alpha, settings.MAX_GOALS)

    live = ch.lambda_frame([(f_id, base[f_id].exp_home_goals, base[f_id].exp_away_goals, base[f_id].score_grid)
                            for f_id in ids])
    fx = fx.merge(live, on="match_id").set_index("match_id", drop=False)
    grids = ch.predict(model, fx)

    run = ModelRun(model_name=pc.CHALLENGER_MODEL_NAME, params_json=params, trained_up_to=last_date,
                   metrics_json={"fixtures": len(ids), "train_matches": len(train),
                                 "coefficients": model.coefficients()})
    db.add(run)
    db.flush()
    market_rows = 0
    for mid in ids:
        grid = grids[mid]
        mu_h, mu_a = (float(np.dot(np.arange(grid.shape[0]), grid.sum(axis=1))),
                      float(np.dot(np.arange(grid.shape[1]), grid.sum(axis=0))))
        pred = Prediction(match_id=mid, model_run_id=run.id, created_at=now, exp_home_goals=mu_h,
                          exp_away_goals=mu_a, score_grid=grid.tolist())
        db.add(pred)
        db.flush()
        rows = markets.all_markets(grid)
        db.execute(insert(MarketPrice), [{"prediction_id": pred.id, "market": r.market, "selection": r.selection,
                                          "line": r.line, "probability": r.probability, "fair_odds": r.fair_odds}
                                         for r in rows])
        market_rows += len(rows)
    db.commit()
    return RefreshReportOut(created=True, model_run_id=run.id, fixtures_predicted=len(ids), market_rows=market_rows,
                            n_matches=len(train), trained_up_to=last_date, xi=settings.DC_TIME_DECAY_XI,
                            message=f"challenger predicted {len(ids)} fixtures (groups: {', '.join(groups)})")


def _fixture_frame(db: Session, ids: list[int]) -> pd.DataFrame:
    rows = db.execute(select(Match.id, Match.date, Match.home_team_id, Match.away_team_id)
                      .where(Match.id.in_(ids)).order_by(Match.id)).all()
    df = pd.DataFrame(rows, columns=["match_id", "date", "home_team_id", "away_team_id"])
    df["date"] = pd.to_datetime(df["date"])
    return df


DUPLICATE_RUN_IDS = tuple(range(334, 345))


def mark_duplicate_runs(db: Session, run_ids: tuple[int, ...] = DUPLICATE_RUN_IDS) -> list[int]:
    """Flag runs as duplicates in metrics_json (nothing is deleted). Returns the ids marked. Commits."""
    marked = []
    for run in db.scalars(select(ModelRun).where(ModelRun.id.in_(run_ids)).order_by(ModelRun.id)):
        metrics = dict(run.metrics_json or {})
        if metrics.get("duplicate"):
            continue
        metrics["duplicate"] = True
        metrics["duplicate_note"] = "duplicate of an identical experiment run; kept for the record, ignore"
        run.metrics_json = metrics  # reassign so the JSONB change is detected
        marked.append(run.id)
    db.commit()
    return marked


def mark_superseded(db: Session, run_ids: tuple[int, ...], reason: str) -> list[int]:
    """Flag runs as superseded in metrics_json (nothing is deleted). Returns the ids marked. Commits."""
    marked = []
    for run in db.scalars(select(ModelRun).where(ModelRun.id.in_(run_ids)).order_by(ModelRun.id)):
        metrics = dict(run.metrics_json or {})
        if metrics.get("superseded"):
            continue
        metrics["superseded"] = True
        metrics["superseded_reason"] = reason
        run.metrics_json = metrics
        marked.append(run.id)
    db.commit()
    return marked
