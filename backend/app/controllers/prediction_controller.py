"""Live predictions for upcoming fixtures, and the out-of-sample record they build up.

Rules
-----
* Predictions are append-only. A refresh fits the models on every finished match, creates
  a new ModelRun (model_name "dc_live") and stores a new Prediction (+ MarketPrice rows) for
  each scheduled fixture in the window. Nothing already stored is ever updated or deleted,
  so a prediction made before kickoff stays exactly as it was.
* Only fixtures that have not kicked off are predicted, so no prediction is made after
  kickoff by construction.
* The live record scores, for each finished match, the LAST live prediction made before
  kickoff against the result and against the margin-free closing odds (average price).
  The backtest cache (model_name "dc_walkforward") is never used here: those are not live.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session, aliased

from app.controllers import backtest_controller, fixture_controller, market_controller
from app.core.config import settings
from app.core.errors import NotFoundError
from app.ml import evaluation as ev
from app.ml import markets
from app.ml.dixon_coles import ConvergenceError, DixonColesModel, HalfTimeModels
from app.ml.features import load_finished_matches
from app.models import Match, MarketPrice, ModelRun, Odds, Prediction, Team
from app.schemas.prediction import (
    BookOddsOut,
    BttsOut,
    HistoryRowOut,
    LiveRecordOut,
    LiveSeriesPoint,
    MarketLineOut,
    MatchBriefOut,
    OverUnderOut,
    PredictionDetailOut,
    PredictionSummaryOut,
    PriceOut,
    RefreshReportOut,
    Result1x2Out,
    ScoreProbOut,
    UpcomingPredictionOut,
    VersusOut,
)

LIVE_MODEL_NAME = "dc_live"
CHALLENGER_MODEL_NAME = "dc_sot_live"  # stored and scored, never shown as the app's prediction
BENCHMARK_BOOK = "avg"  # same benchmark as the backtest
MARGIN_METHOD = "power"
OUTCOMES = ("home", "draw", "away")


class PredictionError(RuntimeError):
    """The models could not be fitted (no data, or the optimiser failed)."""


# ---------------------------------------------------------------------- small helpers


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def kickoff_cutoff(match: Match) -> datetime:
    """The moment a prediction must precede to count as pre-kickoff.

    The kick-off time when known, else the start of the match's date (strict).
    """
    if match.kickoff_utc is not None:
        return _utc(match.kickoff_utc)
    return datetime.combine(match.date, time.min, tzinfo=timezone.utc)


def _price(probability: float) -> PriceOut:
    return PriceOut(probability=float(probability), fair_odds=markets.fair_odds(float(probability)))


def _brief(m: Match, home: Team, away: Team) -> MatchBriefOut:
    return MatchBriefOut(
        id=m.id, season=m.season, date=m.date, kickoff_utc=m.kickoff_utc, status=m.status,
        home_team=home.name, home_short_name=home.short_name, home_crest_url=home.crest_url,
        away_team=away.name, away_short_name=away.short_name, away_crest_url=away.crest_url,
        home_goals=m.home_goals, away_goals=m.away_goals,
    )


def _result_out(grid: np.ndarray) -> Result1x2Out:
    h, d, a = markets.result_probs(grid)
    return Result1x2Out(home=_price(h), draw=_price(d), away=_price(a))


# ---------------------------------------------------------------------- refresh


def _fit_params(history_n: int, last_date: date, goals_total: int, xi: float) -> dict:
    return {"kind": "live", "xi": xi, "max_goals": settings.MAX_GOALS, "window": "all",
            "n_matches": history_n, "last_match_date": last_date.isoformat(), "goals_total": goals_total}


def _covered(db: Session, run_id: int, match_ids: list[int]) -> bool:
    have = set(db.scalars(select(Prediction.match_id).where(
        Prediction.model_run_id == run_id, Prediction.match_id.in_(match_ids))))
    return have >= set(match_ids)


def refresh_predictions(
    db: Session, days: int | None = None, now: datetime | None = None,
    xi: float | None = None, force: bool = False,
) -> RefreshReportOut:
    """Fit the FT and HT models on all finished matches and store predictions for fixtures.

    Fixtures are the scheduled matches kicking off in the next `days` days. If nothing has
    changed since the last live run (same matches, same xi) and it already covers every
    fixture, no new run is made (unless force). Commits.
    """
    now = _utc(now or datetime.now(timezone.utc))
    days = days or settings.PREDICTION_DAYS_AHEAD
    xi = settings.DC_TIME_DECAY_XI if xi is None else xi

    fixtures = fixture_controller.upcoming_fixtures(db, days, now)
    if not fixtures:
        return RefreshReportOut(created=False, model_run_id=0, fixtures_predicted=0, market_rows=0,
                                n_matches=0, trained_up_to=None, xi=xi,
                                message=f"no scheduled fixtures in the next {days} days")

    cutoff = now.date() + timedelta(days=1)  # every finished match up to and including today
    history = load_finished_matches(db, cutoff)
    if history.empty:
        raise PredictionError("no finished matches to fit on")
    last_date = history["date"].max().date()
    goals_total = int(history["home_goals"].sum() + history["away_goals"].sum())
    params = _fit_params(len(history), last_date, goals_total, xi)

    ids = [f.id for f in fixtures]
    if not force:
        previous = db.scalar(select(ModelRun).where(ModelRun.model_name == LIVE_MODEL_NAME,
                                                    ModelRun.params_json == params)
                             .order_by(ModelRun.id.desc()))
        if previous is not None and _covered(db, previous.id, ids):
            return RefreshReportOut(created=False, model_run_id=previous.id, fixtures_predicted=0,
                                    market_rows=0, n_matches=len(history), trained_up_to=last_date, xi=xi,
                                    message="up to date: no new results since the last run")

    try:
        ft = DixonColesModel(xi=xi).fit(history, cutoff)
        half = HalfTimeModels(xi=xi).fit(history, cutoff)
    except (ConvergenceError, ValueError) as exc:
        raise PredictionError(f"model fit failed: {exc}") from exc

    run = ModelRun(
        model_name=LIVE_MODEL_NAME, params_json=params, trained_up_to=last_date,
        metrics_json={"full_time": _fit_summary(ft), "first_half": _fit_summary(half.first_half),
                      "second_half": _fit_summary(half.second_half), "fixtures": len(fixtures)},
    )
    db.add(run)
    db.flush()

    market_rows = 0
    for fx in fixtures:
        pred_ft = ft.predict(fx.home_team, fx.away_team)
        pred_half = half.predict(fx.home_team, fx.away_team)
        prediction = Prediction(
            match_id=fx.id, model_run_id=run.id, created_at=now,
            exp_home_goals=pred_ft.exp_home_goals, exp_away_goals=pred_ft.exp_away_goals,
            ht_exp_home_goals=pred_half.first_half.exp_home_goals,
            ht_exp_away_goals=pred_half.first_half.exp_away_goals,
            score_grid=pred_ft.grid.tolist(),
        )
        db.add(prediction)
        db.flush()
        rows = (markets.all_markets(pred_ft.grid)
                + markets.half_time_markets(pred_half.first_half.grid)
                + markets.half_time_full_time(pred_half.first_half.grid, pred_half.second_half.grid))
        db.execute(insert(MarketPrice), [
            {"prediction_id": prediction.id, "market": r.market, "selection": r.selection,
             "line": r.line, "probability": r.probability, "fair_odds": r.fair_odds} for r in rows])
        market_rows += len(rows)
    db.commit()
    return RefreshReportOut(created=True, model_run_id=run.id, fixtures_predicted=len(fixtures),
                            market_rows=market_rows, n_matches=len(history), trained_up_to=last_date,
                            xi=xi, message=f"predicted {len(fixtures)} fixtures")


def _fit_summary(model: DixonColesModel) -> dict:
    info = model.fit_info
    return {k: info[k] for k in ("n_matches", "n_teams", "home_advantage", "rho", "xi", "window_start")}


# ---------------------------------------------------------------------- reading predictions


def _live_predictions(db: Session, match_ids: list[int], model_name: str = LIVE_MODEL_NAME) -> dict[int, list[Prediction]]:
    """Live predictions of one model per match, oldest first."""
    out: dict[int, list[Prediction]] = {}
    if not match_ids:
        return out
    stmt = (select(Prediction).join(ModelRun, ModelRun.id == Prediction.model_run_id)
            .where(ModelRun.model_name == model_name, Prediction.match_id.in_(match_ids))
            .order_by(Prediction.created_at, Prediction.id))
    for p in db.scalars(stmt):
        out.setdefault(p.match_id, []).append(p)
    return out


def _last_before_kickoff(preds: list[Prediction], match: Match) -> Prediction | None:
    cutoff = kickoff_cutoff(match)
    valid = [p for p in preds if _utc(p.created_at) < cutoff]
    return valid[-1] if valid else None


def _top_scores(grid: np.ndarray, n: int = 3) -> list[ScoreProbOut]:
    flat = np.argsort(grid, axis=None)[::-1][:n]
    return [ScoreProbOut(score=f"{i}-{j}", probability=float(grid[i, j]))
            for i, j in (np.unravel_index(k, grid.shape) for k in flat)]


def _summary(p: Prediction) -> PredictionSummaryOut:
    grid = np.asarray(p.score_grid, dtype=float)
    over = float(markets.total_pmf(grid)[3:].sum())
    btts = float(grid[1:, 1:].sum())
    return PredictionSummaryOut(
        prediction_id=p.id, model_run_id=p.model_run_id, predicted_at=p.created_at,
        exp_home_goals=p.exp_home_goals, exp_away_goals=p.exp_away_goals,
        result_1x2=_result_out(grid),
        over_under_25=OverUnderOut(line=2.5, over=_price(over), under=_price(1 - over)),
        btts=BttsOut(yes=_price(btts), no=_price(1 - btts)),
        top_scores=_top_scores(grid),
    )


def upcoming_predictions(db: Session, days: int | None = None, now: datetime | None = None) -> list[UpcomingPredictionOut]:
    """Fixtures in the next `days` days with their latest live prediction (null if none yet)."""
    fixtures = fixture_controller.upcoming_fixtures(db, days or settings.PREDICTION_DAYS_AHEAD, now)
    preds = _live_predictions(db, [f.id for f in fixtures])
    prices = market_controller.pre_prices(db, [f.id for f in fixtures])
    return [UpcomingPredictionOut(
        fixture=f, prediction=_summary(preds[f.id][-1]) if f.id in preds else None,
        market=market_controller.compare(np.asarray(preds[f.id][-1].score_grid, dtype=float), prices.get(f.id))
        if f.id in preds else None) for f in fixtures]


def prediction_detail(db: Session, match_id: int) -> PredictionDetailOut:
    """The full grid and every market for a match's last pre-kickoff prediction."""
    home, away = aliased(Team), aliased(Team)
    row = db.execute(select(Match, home, away).join(home, Match.home_team_id == home.id)
                     .join(away, Match.away_team_id == away.id).where(Match.id == match_id)).first()
    if row is None:
        raise NotFoundError(f"match {match_id} not found")
    match, h, a = row
    pred = _last_before_kickoff(_live_predictions(db, [match_id]).get(match_id, []), match)
    if pred is None:
        raise NotFoundError(f"no prediction was made for match {match_id} before kickoff")
    run = db.get(ModelRun, pred.model_run_id)
    grouped: dict[str, list[MarketLineOut]] = {}
    for mp in db.scalars(select(MarketPrice).where(MarketPrice.prediction_id == pred.id).order_by(MarketPrice.id)):
        grouped.setdefault(mp.market, []).append(MarketLineOut(
            selection=mp.selection, line=float(mp.line) if mp.line is not None else None,
            probability=mp.probability, fair_odds=mp.fair_odds))
    def _num(value: Any) -> float | None:
        return float(value) if value is not None else None

    book = [BookOddsOut(bookmaker=o.bookmaker, market=o.market, timing=o.timing, line=_num(o.line),
                        price_1=_num(o.price_1), price_x=_num(o.price_x), price_2=_num(o.price_2))
            for o in db.scalars(select(Odds).where(Odds.match_id == match_id).order_by(Odds.id))]
    return PredictionDetailOut(
        match=_brief(match, h, a), prediction_id=pred.id, model_run_id=pred.model_run_id,
        predicted_at=pred.created_at, trained_up_to=run.trained_up_to, xi=run.params_json.get("xi"),
        exp_home_goals=pred.exp_home_goals, exp_away_goals=pred.exp_away_goals,
        ht_exp_home_goals=pred.ht_exp_home_goals, ht_exp_away_goals=pred.ht_exp_away_goals,
        score_grid=pred.score_grid, markets=grouped, odds=book,
        comparison=market_controller.compare(np.asarray(pred.score_grid, dtype=float),
                                             market_controller.pre_prices(db, [match_id]).get(match_id)),
    )


# ---------------------------------------------------------------------- scoring finished matches


@dataclass
class Scored:
    match: Match
    home: Team
    away: Team
    prediction: Prediction
    probs: np.ndarray  # model (home, draw, away)
    outcome: int
    rps_model: float
    rps_market: float | None  # None until closing odds exist


def _closing_probs(db: Session, match_ids: list[int]) -> dict[int, np.ndarray]:
    """Margin-free closing 1X2 probabilities (average price) for the matches that have them."""
    if not match_ids:
        return {}
    rows = db.execute(select(Odds.match_id, Odds.price_1, Odds.price_x, Odds.price_2).where(
        Odds.match_id.in_(match_ids), Odds.bookmaker == BENCHMARK_BOOK, Odds.market == "1x2",
        Odds.timing == "closing"))
    out = {}
    for mid, p1, px, p2 in rows:
        if None in (p1, px, p2):
            continue
        probs = ev.market_probs((float(p1), float(px), float(p2)), MARGIN_METHOD)
        if probs is not None:
            out[mid] = np.array(probs)
    return out


def scored_matches(db: Session, season: str | None = None, model_name: str = LIVE_MODEL_NAME) -> list[Scored]:
    """Finished matches with a pre-kickoff live prediction of `model_name`, scored (oldest match first)."""
    home, away = aliased(Team), aliased(Team)
    stmt = (select(Match, home, away).join(home, Match.home_team_id == home.id)
            .join(away, Match.away_team_id == away.id)
            .where(Match.status == "finished", Match.home_goals.is_not(None), Match.away_goals.is_not(None),
                   Match.id.in_(select(Prediction.match_id).join(ModelRun, ModelRun.id == Prediction.model_run_id)
                                .where(ModelRun.model_name == model_name)))
            .order_by(Match.date, Match.id))
    if season:
        stmt = stmt.where(Match.season == season)
    rows = db.execute(stmt).all()
    preds = _live_predictions(db, [m.id for m, _, _ in rows], model_name)
    chosen = [(m, h, a, _last_before_kickoff(preds.get(m.id, []), m)) for m, h, a in rows]
    chosen = [c for c in chosen if c[3] is not None]
    market = _closing_probs(db, [c[0].id for c in chosen])
    out = []
    for m, h, a, p in chosen:
        probs = np.array(markets.result_probs(np.asarray(p.score_grid, dtype=float)))
        y = ev.outcome_index(m.home_goals, m.away_goals)
        mk = market.get(m.id)
        out.append(Scored(m, h, a, p, probs, y, float(ev.rps_each(probs[None], np.array([y]))[0]),
                          float(ev.rps_each(mk[None], np.array([y]))[0]) if mk is not None else None))
    return out


def prediction_history(db: Session, season: str | None = None) -> list[HistoryRowOut]:
    """Past live predictions with the result and RPS (model, and market once odds exist)."""
    return [
        HistoryRowOut(
            match=_brief(s.match, s.home, s.away), prediction_id=s.prediction.id,
            predicted_at=s.prediction.created_at, exp_home_goals=s.prediction.exp_home_goals,
            exp_away_goals=s.prediction.exp_away_goals,
            result_1x2=_result_out(np.asarray(s.prediction.score_grid, dtype=float)),
            outcome=OUTCOMES[s.outcome], rps_model=s.rps_model, rps_market=s.rps_market)
        for s in scored_matches(db, season)
    ]


def _holdout_summary(db: Session) -> dict[str, Any] | None:
    run = backtest_controller.holdout_used(db)
    if run is None or not run.metrics_json:
        return None
    versus = run.metrics_json.get("vs_market_1x2") or {}
    return {"run_id": run.id, "label": (run.metrics_json.get("verdict") or {}).get("label"),
            "xi": run.params_json.get("xi"),
            "seasons": run.params_json.get("seasons"),
            "model_rps": (versus.get("model") or {}).get("rps"),
            "market_rps": (versus.get("market") or {}).get("rps")}


def live_record(db: Session) -> LiveRecordOut:
    """The live record of the app's model, with the challenger's own record and the head-to-head.

    Each model is scored from its own first prediction; the head-to-head uses only matches
    both models predicted before kickoff.
    """
    record = _model_record(db, LIVE_MODEL_NAME)
    record.backtest_verdict = _holdout_summary(db)
    record.challenger = _model_record(db, CHALLENGER_MODEL_NAME)
    record.versus = _versus(db)
    return record


def _versus(db: Session) -> VersusOut:
    """Challenger against the live model on the matches both predicted before kickoff."""
    base = {s.match.id: s for s in scored_matches(db, model_name=LIVE_MODEL_NAME)}
    both = [(base[s.match.id], s) for s in scored_matches(db, model_name=CHALLENGER_MODEL_NAME) if s.match.id in base]
    if not both:
        return VersusOut(matches=0, live_rps=None, challenger_rps=None, rps_diff=None, rps_diff_se=None,
                         note="No match has been predicted by both models and played yet.")
    live = np.array([a.rps_model for a, _ in both])
    chal = np.array([b.rps_model for _, b in both])
    diff, se = ev.paired_difference(chal, live)
    return VersusOut(matches=len(both), live_rps=float(live.mean()), challenger_rps=float(chal.mean()),
                     rps_diff=diff, rps_diff_se=se,
                     note="challenger minus live on the same matches; negative means the challenger is better.")


def _model_record(db: Session, model_name: str) -> LiveRecordOut:
    """Running out-of-sample RPS of one model's live predictions against the closing odds.

    model_rps and market_rps are compared on the same matches only (those that have
    closing odds); model_rps_all covers every scored match.
    """
    scored = scored_matches(db, model_name=model_name)
    matched = [s for s in scored if s.rps_market is not None]
    started = db.scalar(select(func.min(Prediction.created_at)).join(ModelRun, ModelRun.id == Prediction.model_run_id)
                        .where(ModelRun.model_name == model_name))
    made = db.scalar(select(func.count(func.distinct(Prediction.match_id))).join(
        ModelRun, ModelRun.id == Prediction.model_run_id).where(ModelRun.model_name == model_name)) or 0
    pending = db.scalar(select(func.count(func.distinct(Prediction.match_id)))
                        .join(ModelRun, ModelRun.id == Prediction.model_run_id)
                        .join(Match, Match.id == Prediction.match_id)
                        .where(ModelRun.model_name == model_name, Match.status == "scheduled")) or 0

    model_m = np.array([s.rps_model for s in matched])
    market_m = np.array([s.rps_market for s in matched])
    diff = se = None
    if matched:
        diff, se = ev.paired_difference(model_m, market_m)

    series, run_model, run_market, n = [], 0.0, 0.0, 0
    for i, s in enumerate(matched):
        run_model, run_market, n = run_model + s.rps_model, run_market + s.rps_market, n + 1
        if i + 1 == len(matched) or matched[i + 1].match.date != s.match.date:  # one point per match day
            series.append(LiveSeriesPoint(date=s.match.date, matches=n,
                                          model_rps=run_model / n, market_rps=run_market / n))
    note = (f"{len(matched)} matches with closing odds so far (a season is 380). "
            "This is out-of-sample: every prediction was stored before kickoff.")
    if not scored:
        note = ("No finished match has a pre-kickoff live prediction yet. "
                "Predictions are never back-filled, so this record only starts from the first refresh.")
    return LiveRecordOut(
        started=_utc(started).date() if started else None,
        first_match_scored=scored[0].match.date if scored else None,
        predictions_made=made, pending=pending, matches_scored=len(scored), matches_with_market=len(matched),
        model_rps_all=float(np.mean([s.rps_model for s in scored])) if scored else None,
        model_rps=float(model_m.mean()) if matched else None,
        market_rps=float(market_m.mean()) if matched else None,
        rps_diff=diff, rps_diff_se=se, series=series,
        backtest_verdict=None, note=note,
    )
