"""Live predictions: refresh, never-overwrite, pre-kickoff scoring, live record, API.

Everything uses a tiny synthetic league in the early 1990s with `now` set in 1992, so the
real 2005+ data is never fitted on and the real fixtures are never predicted. Any real
live predictions are deleted inside each test's transaction (rolled back afterwards), so
the record under test contains only what the test created.
"""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.controllers import ingest_controller
from app.controllers import prediction_controller as pc
from app.core.config import settings
from app.core.database import get_db
from app.core.errors import NotFoundError
from app.main import app
from app.ml import evaluation as ev
from app.ml import markets
from app.models import MarketPrice, Match, ModelRun, Odds, Prediction, Team

NOW = datetime(1992, 8, 20, 12, 0, tzinfo=timezone.utc)
TEAMS = ["PC Alpha", "PC Bravo", "PC Charlie", "PC Delta", "PC Echo", "PC Foxtrot"]
STRENGTH = dict(zip(TEAMS, (0.4, 0.2, 0.0, 0.0, -0.2, -0.4)))
FIXTURES_SEASON = "1992-1993"
MARKET_ROWS = 212 + 7 + 9  # full-time markets + half-time markets + HT/FT


class League:
    """The synthetic league: finished history plus scheduled fixtures."""

    def __init__(self, db: Session) -> None:
        rng = np.random.default_rng(5)
        self.db = db
        self.teams = {n: Team(name=n, short_name=n[3:6].upper()) for n in TEAMS}
        db.add_all(self.teams.values())
        db.flush()
        pairs = [(h, a) for h in TEAMS for a in TEAMS if h != a]
        for season, start in (("1990-1991", date(1990, 8, 18)), ("1991-1992", date(1991, 8, 17))):
            for k, (h, a) in enumerate(pairs):
                hg = int(rng.poisson(np.exp(0.25 + STRENGTH[h] - STRENGTH[a] / 2)))
                ag = int(rng.poisson(np.exp(STRENGTH[a] - STRENGTH[h] / 2)))
                db.add(Match(season=season, date=start + timedelta(days=7 * (k // 3)), status="finished",
                             home_team_id=self.teams[h].id, away_team_id=self.teams[a].id,
                             home_goals=hg, away_goals=ag,
                             ht_home_goals=int(rng.binomial(hg, 0.45)), ht_away_goals=int(rng.binomial(ag, 0.45))))
        # scheduled: two inside the 14-day window, one outside, one that has already kicked off
        self.in1 = self.fixture("PC Alpha", "PC Bravo", NOW + timedelta(days=2))
        self.in2 = self.fixture("PC Charlie", "PC Delta", NOW + timedelta(days=5))
        self.far = self.fixture("PC Echo", "PC Foxtrot", NOW + timedelta(days=20))
        self.started = self.fixture("PC Bravo", "PC Alpha", NOW - timedelta(hours=1))
        db.flush()

    def fixture(self, home: str, away: str, kickoff: datetime) -> Match:
        m = Match(season=FIXTURES_SEASON, date=kickoff.date(), kickoff_utc=kickoff, status="scheduled",
                  home_team_id=self.teams[home].id, away_team_id=self.teams[away].id)
        self.db.add(m)
        return m

    def finish(self, match: Match, home_goals: int, away_goals: int) -> None:
        match.status, match.home_goals, match.away_goals = "finished", home_goals, away_goals
        match.ht_home_goals, match.ht_away_goals = min(home_goals, 1), 0
        self.db.flush()


@pytest.fixture
def league(db: Session) -> League:
    db.execute(delete(ModelRun).where(ModelRun.model_name == pc.LIVE_MODEL_NAME))  # cascades to predictions
    return League(db)


def predictions_for(db: Session, match: Match) -> list[Prediction]:
    return list(db.scalars(select(Prediction).join(ModelRun, ModelRun.id == Prediction.model_run_id)
                           .where(Prediction.match_id == match.id, ModelRun.model_name == pc.LIVE_MODEL_NAME)
                           .order_by(Prediction.id)))


def add_closing_odds(db: Session, match: Match, prices=(2.0, 3.4, 4.0)) -> None:
    db.add(Odds(match_id=match.id, bookmaker="avg", market="1x2", timing="closing",
                price_1=prices[0], price_x=prices[1], price_2=prices[2]))
    db.flush()


# ------------------------------------------------------------------ config


def test_tuned_xi_is_in_config() -> None:
    assert settings.DC_TIME_DECAY_XI == 0.002 and settings.PREDICTION_DAYS_AHEAD == 14


# ------------------------------------------------------------------ refresh


def test_refresh_stores_a_run_predictions_and_every_market(db: Session, league: League) -> None:
    report = pc.refresh_predictions(db, now=NOW)
    assert report.created and report.fixtures_predicted == 2 and report.xi == 0.002
    assert report.market_rows == 2 * MARKET_ROWS and report.n_matches == 60

    run = db.get(ModelRun, report.model_run_id)
    assert run.model_name == "dc_live" and run.params_json["xi"] == 0.002 and run.params_json["kind"] == "live"
    assert run.trained_up_to == date(1991, 8, 17) + timedelta(days=7 * 9)  # the last finished match day
    assert run.metrics_json["fixtures"] == 2 and "rho" in run.metrics_json["first_half"]

    for fx in (league.in1, league.in2):
        (pred,) = predictions_for(db, fx)
        assert pred.created_at == NOW and pred.model_run_id == run.id
        grid = np.array(pred.score_grid)
        assert grid.shape == (11, 11) and grid.sum() == pytest.approx(1.0)
        assert pred.exp_home_goals > 0 and pred.ht_exp_home_goals < pred.exp_home_goals
        rows = list(db.scalars(select(MarketPrice).where(MarketPrice.prediction_id == pred.id)))
        assert len(rows) == MARKET_ROWS
        by = {(r.market, r.selection, r.line and float(r.line)): r.probability for r in rows}
        assert sum(by[("1x2", s, None)] for s in ("home", "draw", "away")) == pytest.approx(1)
        assert sum(r.probability for r in rows if r.market == "htft") == pytest.approx(1)
        assert sum(r.probability for r in rows if r.market == "ht_1x2") == pytest.approx(1)
        assert by[("1x2", "home", None)] == pytest.approx(markets.result_probs(grid)[0])  # same numbers as the grid
    for skipped in (league.far, league.started):  # outside the window / already kicked off
        assert predictions_for(db, skipped) == []


def test_refresh_without_changes_makes_no_new_run_unless_forced(db: Session, league: League) -> None:
    first = pc.refresh_predictions(db, now=NOW)
    again = pc.refresh_predictions(db, now=NOW + timedelta(hours=3))
    assert not again.created and again.model_run_id == first.model_run_id and "up to date" in again.message
    assert len(predictions_for(db, league.in1)) == 1

    forced = pc.refresh_predictions(db, now=NOW + timedelta(hours=3), force=True)
    assert forced.created and forced.model_run_id != first.model_run_id
    assert len(predictions_for(db, league.in1)) == 2


def test_a_new_result_makes_a_new_run_and_the_old_prediction_is_untouched(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    (old,) = predictions_for(db, league.in1)
    snapshot = (old.id, old.model_run_id, old.created_at, old.exp_home_goals, list(map(list, old.score_grid)))
    old_prices = sorted((r.id, r.market, r.selection, r.probability)
                        for r in db.scalars(select(MarketPrice).where(MarketPrice.prediction_id == old.id)))

    league.finish(league.started, 3, 0)  # a result arrives, so the data changes
    later = NOW + timedelta(days=1)
    report = pc.refresh_predictions(db, now=later)
    assert report.created and report.n_matches == 61

    first, second = predictions_for(db, league.in1)
    assert first.id == old.id and second.id != old.id and second.model_run_id != old.model_run_id
    assert second.created_at == later
    db.refresh(first)
    assert (first.id, first.model_run_id, first.created_at, first.exp_home_goals,
            list(map(list, first.score_grid))) == snapshot  # not overwritten
    assert sorted((r.id, r.market, r.selection, r.probability) for r in
                  db.scalars(select(MarketPrice).where(MarketPrice.prediction_id == old.id))) == old_prices
    assert second.exp_home_goals != first.exp_home_goals  # the new result moved the forecast

    shown = pc.upcoming_predictions(db, now=later)  # the app shows the latest one
    assert next(u for u in shown if u.fixture.id == league.in1.id).prediction.prediction_id == second.id


def test_no_prediction_is_ever_made_after_kickoff(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    (before,) = predictions_for(db, league.in1)
    after_kickoff = league.in1.kickoff_utc + timedelta(minutes=1)
    league.in2.status = "finished"; league.in2.home_goals = league.in2.away_goals = 1  # data changes
    db.flush()
    pc.refresh_predictions(db, now=after_kickoff)
    assert predictions_for(db, league.in1) == [before]  # kicked off: left exactly as it was
    assert predictions_for(db, league.started) == []


def test_refresh_with_no_fixtures_or_no_history(db: Session, league: League) -> None:
    quiet = pc.refresh_predictions(db, now=datetime(1995, 1, 1, tzinfo=timezone.utc))
    assert not quiet.created and "no scheduled fixtures" in quiet.message

    db.add(Match(season="1979-1980", date=date(1980, 1, 5), kickoff_utc=datetime(1980, 1, 5, 15, tzinfo=timezone.utc),
                 status="scheduled", home_team_id=league.teams["PC Alpha"].id, away_team_id=league.teams["PC Bravo"].id))
    db.flush()
    with pytest.raises(pc.PredictionError, match="no finished matches"):
        pc.refresh_predictions(db, now=datetime(1980, 1, 1, tzinfo=timezone.utc))


# ------------------------------------------------------------------ reading


def test_upcoming_has_1x2_ou_btts_and_top_three_scores(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    items = pc.upcoming_predictions(db, now=NOW)
    assert [u.fixture.id for u in items] == [league.in1.id, league.in2.id]
    p = items[0].prediction
    r = p.result_1x2
    assert r.home.probability + r.draw.probability + r.away.probability == pytest.approx(1)
    assert r.home.fair_odds == pytest.approx(1 / r.home.probability)
    assert p.over_under_25.over.probability + p.over_under_25.under.probability == pytest.approx(1)
    assert p.btts.yes.probability + p.btts.no.probability == pytest.approx(1)
    assert len(p.top_scores) == 3
    assert [s.probability for s in p.top_scores] == sorted((s.probability for s in p.top_scores), reverse=True)

    stored = {(m.market, m.selection, m.line and float(m.line)): m.probability for m in db.scalars(
        select(MarketPrice).where(MarketPrice.prediction_id == p.prediction_id))}
    assert p.over_under_25.over.probability == pytest.approx(stored[("total_goals_ou", "over", 2.5)])
    assert p.btts.yes.probability == pytest.approx(stored[("btts", "yes", None)])
    assert p.top_scores[0].probability == pytest.approx(stored[("correct_score", p.top_scores[0].score, None)])


def test_upcoming_before_any_refresh_has_null_predictions(db: Session, league: League) -> None:
    items = pc.upcoming_predictions(db, now=NOW)
    assert len(items) == 2 and all(u.prediction is None for u in items)


def test_detail_has_the_grid_and_every_market_grouped(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    d = pc.prediction_detail(db, league.in1.id)
    assert d.match.home_team == "PC Alpha" and d.match.status == "scheduled" and d.xi == 0.002
    assert len(d.score_grid) == 11 and len(d.score_grid[0]) == 11
    assert np.array(d.score_grid).sum() == pytest.approx(1)
    assert {"1x2", "double_chance", "dnb", "total_goals_ou", "btts", "ah", "eh", "correct_score",
            "ht_1x2", "ht_goals_ou", "htft"} <= set(d.markets)
    assert len(d.markets["htft"]) == 9 and len(d.markets["correct_score"]) == 37
    assert sum(m.probability for m in d.markets["1x2"]) == pytest.approx(1)
    assert d.ht_exp_home_goals is not None
    assert d.odds == []  # no bookmaker prices stored for this fixture

    with pytest.raises(NotFoundError, match="not found"):
        pc.prediction_detail(db, 0)
    with pytest.raises(NotFoundError, match="before kickoff"):
        pc.prediction_detail(db, league.far.id)  # never predicted


def test_detail_carries_the_stored_bookmaker_prices(db: Session, league: League) -> None:
    add_closing_odds(db, league.in1, prices=(2.0, 3.4, 4.0))
    db.add(Odds(match_id=league.in1.id, bookmaker="avg", market="ah", timing="closing", line=-0.5,
                price_1=1.95, price_2=1.9))
    db.flush()
    pc.refresh_predictions(db, now=NOW)
    odds = {(o.market, o.timing): o for o in pc.prediction_detail(db, league.in1.id).odds}
    assert odds[("1x2", "closing")].price_x == pytest.approx(3.4)
    assert odds[("ah", "closing")].line == -0.5 and odds[("ah", "closing")].price_x is None


# ------------------------------------------------------------------ scoring and the live record


def test_the_last_prediction_before_kickoff_is_the_one_scored(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    league.finish(league.started, 3, 0)  # unrelated new result -> new data
    pc.refresh_predictions(db, now=NOW + timedelta(hours=6))
    first, second = predictions_for(db, league.in1)

    # a (hypothetical) prediction stored AFTER kickoff must never be scored
    run = db.get(ModelRun, second.model_run_id)
    late = Prediction(match_id=league.in1.id, model_run_id=run.id, created_at=league.in1.kickoff_utc + timedelta(minutes=5),
                      exp_home_goals=9.0, exp_away_goals=0.1, score_grid=np.eye(11).tolist())
    db.add(late)
    league.finish(league.in1, 2, 1)

    (row,) = [h for h in pc.prediction_history(db) if h.match.id == league.in1.id]
    assert row.prediction_id == second.id  # not the first, and not the late one
    assert row.outcome == "home" and row.match.home_goals == 2
    probs = markets.result_probs(np.array(second.score_grid))
    assert row.rps_model == pytest.approx(ev.rps_each(np.array([probs]), np.array([0]))[0])
    assert row.rps_market is None  # no closing odds yet


def test_closing_odds_give_the_market_score_and_the_live_record(db: Session, league: League) -> None:
    empty = pc.live_record(db)
    assert empty.matches_scored == 0 and empty.model_rps is None and empty.started is None
    assert "never back-filled" in empty.note

    pc.refresh_predictions(db, now=NOW)
    mid = pc.live_record(db)
    assert mid.started == NOW.date() and mid.predictions_made == 2 and mid.pending == 2 and mid.matches_scored == 0

    league.finish(league.in1, 2, 1)   # home win
    league.finish(league.in2, 0, 0)   # draw
    add_closing_odds(db, league.in1, (2.0, 3.4, 4.0))
    rec = pc.live_record(db)
    assert (rec.matches_scored, rec.matches_with_market, rec.pending) == (2, 1, 0)
    assert rec.first_match_scored == league.in1.date  # earliest scored match

    hist = {h.match.id: h for h in pc.prediction_history(db)}
    a, b = hist[league.in1.id], hist[league.in2.id]
    market = np.array(ev.market_probs((2.0, 3.4, 4.0), pc.MARGIN_METHOD))
    assert a.rps_market == pytest.approx(ev.rps_each(market[None], np.array([0]))[0])
    assert b.rps_market is None
    # like for like: model and market are compared on the one match that has odds
    assert rec.model_rps == pytest.approx(a.rps_model) and rec.market_rps == pytest.approx(a.rps_market)
    assert rec.model_rps_all == pytest.approx((a.rps_model + b.rps_model) / 2)
    assert rec.rps_diff == pytest.approx(a.rps_model - a.rps_market)
    assert [(p.matches, p.model_rps) for p in rec.series] == [(1, pytest.approx(a.rps_model))]
    assert rec.series[0].date == league.in1.date
    assert "1 matches with closing odds" in rec.note


def test_running_series_is_cumulative_by_match_day(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    league.finish(league.in1, 1, 0)
    league.finish(league.in2, 2, 2)
    add_closing_odds(db, league.in1, (2.1, 3.3, 3.9))
    add_closing_odds(db, league.in2, (2.4, 3.2, 3.2))
    rec = pc.live_record(db)
    hist = {h.match.id: h for h in pc.prediction_history(db)}
    first, second = hist[league.in1.id], hist[league.in2.id]
    assert [p.matches for p in rec.series] == [1, 2]
    assert rec.series[1].model_rps == pytest.approx((first.rps_model + second.rps_model) / 2)
    assert rec.series[1].market_rps == pytest.approx((first.rps_market + second.rps_market) / 2)
    assert rec.rps_diff_se is not None


def test_backtest_predictions_never_count_as_live(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    cache = ModelRun(model_name="dc_walkforward", params_json={"xi": 0.002})
    db.add(cache)
    db.flush()
    finished = db.scalars(select(Match).where(Match.season == "1991-1992")).first()
    db.add(Prediction(match_id=finished.id, model_run_id=cache.id, exp_home_goals=1.0, exp_away_goals=1.0,
                      score_grid=(np.ones((11, 11)) / 121).tolist(), created_at=datetime(1991, 1, 1, tzinfo=timezone.utc)))
    db.flush()
    rec = pc.live_record(db)
    assert rec.matches_scored == 0 and rec.predictions_made == 2 and pc.prediction_history(db, "1991-1992") == []


def test_history_can_be_limited_to_a_season(db: Session, league: League) -> None:
    pc.refresh_predictions(db, now=NOW)
    league.finish(league.in1, 1, 1)
    assert [h.match.id for h in pc.prediction_history(db, FIXTURES_SEASON)] == [league.in1.id]
    assert pc.prediction_history(db, "1990-1991") == []
    assert [h.outcome for h in pc.prediction_history(db)] == ["draw"]


def test_kickoff_cutoff_without_a_kickoff_time_is_start_of_day() -> None:
    m = Match(date=date(1992, 9, 1), kickoff_utc=None)
    assert pc.kickoff_cutoff(m) == datetime(1992, 9, 1, tzinfo=timezone.utc)


# ------------------------------------------------------------------ API


@pytest.fixture
def client(db: Session, monkeypatch: pytest.MonkeyPatch):
    """TestClient on the test session, with the clock moved to 1992."""
    real_refresh, real_upcoming = pc.refresh_predictions, pc.upcoming_predictions
    monkeypatch.setattr(pc, "refresh_predictions", lambda d, **kw: real_refresh(d, now=NOW, **kw))
    monkeypatch.setattr(pc, "upcoming_predictions", lambda d, days=None: real_upcoming(d, days, now=NOW))
    app.dependency_overrides[get_db] = lambda: db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_api_refresh_upcoming_detail(client: TestClient, league: League) -> None:
    r = client.post("/api/predictions/refresh")
    assert r.status_code == 200 and r.json()["created"] and r.json()["fixtures_predicted"] == 2
    assert client.post("/api/predictions/refresh").json()["created"] is False  # nothing changed

    up = client.get("/api/predictions/upcoming").json()
    assert len(up) == 2 and set(up[0]) == {"fixture", "prediction", "market"} and up[0]["market"] is None  # no odds held
    p = up[0]["prediction"]
    assert set(p) >= {"result_1x2", "over_under_25", "btts", "top_scores", "exp_home_goals"} and len(p["top_scores"]) == 3

    d = client.get(f"/api/predictions/{league.in1.id}")
    assert d.status_code == 200 and len(d.json()["score_grid"]) == 11 and "htft" in d.json()["markets"]
    assert client.get("/api/predictions/0").status_code == 404
    assert client.get(f"/api/predictions/{league.far.id}").status_code == 404
    assert client.get("/api/predictions/not-a-number").status_code == 422


def test_api_history_and_live_record(client: TestClient, db: Session, league: League) -> None:
    client.post("/api/predictions/refresh")
    league.finish(league.in1, 2, 0)
    add_closing_odds(db, league.in1)
    hist = client.get(f"/api/predictions/history?season={FIXTURES_SEASON}").json()
    assert len(hist) == 1 and hist[0]["outcome"] == "home" and hist[0]["rps_market"] is not None
    assert client.get("/api/predictions/history?season=garbage").status_code == 422

    rec = client.get("/api/predictions/live-record")  # fixed path, not read as a match id
    assert rec.status_code == 200
    body = rec.json()
    assert body["matches_scored"] == 1 and body["matches_with_market"] == 1 and body["started"] == "1992-08-20"
    assert set(body) >= {"model_rps", "market_rps", "rps_diff", "series", "note", "backtest_verdict"}


def test_backtest_verdict_is_unchanged_by_live_runs(client: TestClient, db: Session, league: League) -> None:
    stored = {"n_matches": 1660, "verdict": {"label": "FAIL"}, "vs_market_1x2": {"model": {"rps": 0.2035}, "market": {"rps": 0.1959}}}
    db.add(ModelRun(model_name="dc_backtest", params_json={"kind": "holdout", "xi": 0.002, "seasons": ["2022-2023"]},
                    metrics_json=stored))
    db.flush()
    before = client.get("/api/backtests/latest").json()
    client.post("/api/predictions/refresh")  # adds a newer dc_live ModelRun
    after = client.get("/api/backtests/latest").json()
    assert after == before and after["run"]["kind"] == "holdout"
    assert after["run"]["metrics"] == stored and after["run"]["metrics"]["verdict"]["label"] == "FAIL"
    record = client.get("/api/predictions/live-record").json()["backtest_verdict"]
    assert record["label"] == "FAIL" and record["model_rps"] == 0.2035 and record["market_rps"] == 0.1959


def test_real_stored_holdout_is_still_fail_if_present(db: Session) -> None:
    """The real hold-out run (if this database has one) keeps its verdict and numbers."""
    run = db.scalar(select(ModelRun).where(ModelRun.model_name == "dc_backtest")
                    .where(ModelRun.params_json["kind"].astext == "holdout").order_by(ModelRun.id))
    if run is None:
        pytest.skip("no stored hold-out in this database")
    assert run.metrics_json["verdict"]["label"] == "FAIL"
    assert run.metrics_json["vs_market_1x2"]["model"]["rps"] == pytest.approx(0.20353, abs=1e-5)
    assert run.metrics_json["vs_market_1x2"]["market"]["rps"] == pytest.approx(0.19589, abs=1e-5)


# ------------------------------------------------------------------ CSV re-ingest helper


def test_ingest_current_season(db: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = Path(__file__).parent / "fixtures" / "E0_new_format.csv"
    seen = {}

    def fake_fetch(year, data_dir, **kw):
        seen.update(year=year, data_dir=data_dir)
        return sample

    monkeypatch.setattr(ingest_controller.fd_csv, "fetch_season", fake_fetch)
    report = ingest_controller.ingest_current_season(db, Path("data"), today=date(2024, 12, 1))
    assert seen["year"] == 2024 and report.season == "2024-2025" and report.matches > 0
    assert sum(report.odds_by_key.values()) > 0

    monkeypatch.setattr(ingest_controller.fd_csv, "fetch_season", lambda *a, **k: None)
    assert ingest_controller.ingest_current_season(db, Path("data"), today=date(2024, 12, 1)) is None
