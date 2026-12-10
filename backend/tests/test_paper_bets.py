"""Market comparison and paper bets: recording, settling, closing line value, the page's numbers.

A tiny synthetic setup in 1992 with hand-made score grids (no model is fitted). Every bet is
hypothetical; nothing is ever placed anywhere.
"""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.stats import poisson
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.controllers import ingest_controller
from app.controllers import market_controller as mc
from app.controllers import paper_bet_controller as pb
from app.controllers import prediction_controller as pc
from app.core.database import get_db
from app.main import app
from app.ml import evaluation as ev
from app.ml import paper_betting as pbt
from app.models import Match, ModelRun, Odds, PaperBet, Prediction, Team
from app.services import footballdata_csv as fd_csv

MODELS = pb.MODELS
NOW = datetime(1992, 8, 20, 12, 0, tzinfo=timezone.utc)
SEASON = "1992-1993"


def grid(lh: float, la: float, n: int = 11) -> np.ndarray:
    g = np.outer(poisson.pmf(np.arange(n), lh), poisson.pmf(np.arange(n), la))
    return g / g.sum()


GRID = grid(2.0, 0.8)  # a strong home side
PROBS = mc.model_probs(GRID)


@pytest.fixture
def world(db: Session):
    """Two teams, one upcoming fixture with an old and a new dc_live prediction, no paper bets."""
    db.execute(delete(PaperBet))
    db.execute(delete(ModelRun).where(ModelRun.model_name.in_(pb.MODELS)))
    home, away = Team(name="PB Home"), Team(name="PB Away")
    db.add_all([home, away])
    db.flush()
    match = Match(season=SEASON, date=(NOW + timedelta(days=2)).date(), kickoff_utc=NOW + timedelta(days=2),
                  status="scheduled", home_team_id=home.id, away_team_id=away.id)
    db.add(match)
    db.flush()

    def predict(model: str, g: np.ndarray, created: datetime) -> Prediction:
        run = ModelRun(model_name=model, params_json={})
        db.add(run)
        db.flush()
        p = Prediction(match_id=match.id, model_run_id=run.id, created_at=created, exp_home_goals=1.0,
                       exp_away_goals=1.0, score_grid=g.tolist())
        db.add(p)
        db.flush()
        return p

    class W:
        pass

    w = W()
    w.db, w.match, w.predict, w.home, w.away = db, match, predict, home, away
    return w


def add_odds(db: Session, match: Match, timing: str, book: str, market: str, prices: tuple) -> None:
    p1, px, p2 = (Decimal(str(p)) if p is not None else None for p in prices)
    db.add(Odds(match_id=match.id, bookmaker=book, market=market, timing=timing,
                line=Decimal("2.5") if market == "ou25" else None, price_1=p1, price_x=px, price_2=p2))
    db.flush()


def bets(db: Session) -> list[PaperBet]:
    return list(db.scalars(select(PaperBet).order_by(PaperBet.id)))


# ------------------------------------------------------------------ market comparison


def test_comparison_shows_model_and_margin_free_market_probabilities_and_the_difference(world) -> None:
    db = world.db
    add_odds(db, world.match, "pre", "avg", "1x2", (1.50, 4.20, 7.00))
    add_odds(db, world.match, "pre", "avg", "ou25", (1.80, None, 2.05))
    out = mc.compare(GRID, mc.pre_prices(db, [world.match.id])[world.match.id])
    assert out["margin_1x2"] == pytest.approx(1 / 1.5 + 1 / 4.2 + 1 / 7.0 - 1)
    by = {(r["market"], r["selection"]): r for r in out["rows"]}
    assert set(by) == {("1x2", "home"), ("1x2", "draw"), ("1x2", "away"), ("ou25", "over"), ("ou25", "under")}
    assert sum(by[("1x2", s)]["market_prob"] for s in ("home", "draw", "away")) == pytest.approx(1.0)
    expect = ev.market_probs((1.50, 4.20, 7.00), "power")[0]
    assert by[("1x2", "home")]["market_prob"] == pytest.approx(expect)
    for r in out["rows"]:
        assert r["difference"] == pytest.approx(r["model_prob"] - r["market_prob"])
    assert by[("1x2", "home")]["model_prob"] == pytest.approx(PROBS["1x2"]["home"])
    assert mc.compare(GRID, None) is None and mc.compare(GRID, {"1x2": {"b365": (2.0, 3.0, 4.0)}}) is None  # no avg price


def test_upcoming_predictions_carry_the_comparison_when_odds_exist(world) -> None:
    db = world.db
    world.predict(pc.LIVE_MODEL_NAME, GRID, NOW - timedelta(hours=1))
    ups = pc.upcoming_predictions(db, 14, NOW)
    mine = next(u for u in ups if u.fixture.id == world.match.id)
    assert mine.prediction is not None and mine.market is None  # no odds held yet
    add_odds(db, world.match, "pre", "avg", "1x2", (1.50, 4.20, 7.00))
    mine = next(u for u in pc.upcoming_predictions(db, 14, NOW) if u.fixture.id == world.match.id)
    assert [r.selection for r in mine.market.rows] == ["home", "draw", "away"]
    detail = pc.prediction_detail(db, world.match.id)
    assert detail.comparison is not None and len(detail.comparison.rows) == 3


# ------------------------------------------------------------------ recording bets


def test_bets_are_recorded_only_where_model_prob_times_best_odds_exceeds_1_02(world) -> None:
    db = world.db
    pred = world.predict(pc.LIVE_MODEL_NAME, GRID, NOW - timedelta(hours=1))
    add_odds(db, world.match, "pre", "avg", "1x2", (1.60, 4.00, 6.00))
    add_odds(db, world.match, "pre", "b365", "1x2", (1.70, 3.80, 5.50))
    add_odds(db, world.match, "pre", "max", "1x2", (2.00, 4.40, 7.50))  # the best price is what we take
    add_odds(db, world.match, "pre", "avg", "ou25", (1.70, None, 2.10))
    r = pb.record_bets(db, 14, NOW)
    got = {(b.market, b.selection): b for b in bets(db)}
    best = {("1x2", "home"): 2.00, ("1x2", "draw"): 4.40, ("1x2", "away"): 7.50, ("ou25", "over"): 1.70, ("ou25", "under"): 2.10}
    expected = {k for k, odds in best.items() if PROBS[k[0]][k[1]] * odds > 1.02}
    assert set(got) == expected and ("1x2", "home") in expected and r.bets_new == len(expected)
    home = got[("1x2", "home")]
    assert float(home.odds_taken) == 2.0 and home.odds_bookmaker == "max" and home.status == "open"
    assert home.model_prob == pytest.approx(PROBS["1x2"]["home"]) and home.placed_at == NOW and home.prediction_id == pred.id
    assert home.model_name == pc.LIVE_MODEL_NAME
    # a second refresh adds nothing and changes nothing, even if the price has moved
    again = pb.record_bets(db, 14, NOW + timedelta(hours=3))
    assert again.bets_new == 0 and again.bets_existing == len(expected) and len(bets(db)) == len(expected)
    assert all(b.placed_at == NOW for b in bets(db))


def test_both_models_bet_separately_and_no_odds_means_no_bets(world) -> None:
    db = world.db
    world.predict(pc.LIVE_MODEL_NAME, GRID, NOW - timedelta(hours=2))
    world.predict(pc.CHALLENGER_MODEL_NAME, grid(2.4, 0.6), NOW - timedelta(hours=1))
    r = pb.record_bets(db, 14, NOW)
    assert bets(db) == [] and r.no_odds == 2
    add_odds(db, world.match, "pre", "max", "1x2", (2.00, 3.50, 5.00))
    pb.record_bets(db, 14, NOW)
    assert {b.model_name for b in bets(db)} == {pc.LIVE_MODEL_NAME, pc.CHALLENGER_MODEL_NAME}


def test_a_match_that_has_kicked_off_gets_no_bet(world) -> None:
    db = world.db
    world.predict(pc.LIVE_MODEL_NAME, GRID, NOW - timedelta(hours=1))
    add_odds(db, world.match, "pre", "max", "1x2", (2.00, 3.50, 5.00))
    pb.record_bets(db, 14, NOW + timedelta(days=3))  # kick-off was a day ago
    assert bets(db) == []


# ------------------------------------------------------------------ settling


def finish(world, home_goals: int, away_goals: int) -> None:
    m = world.match
    m.status, m.home_goals, m.away_goals = "finished", home_goals, away_goals
    world.db.flush()


def test_settling_records_result_profit_and_closing_line_value(world) -> None:
    db = world.db
    world.predict(pc.LIVE_MODEL_NAME, GRID, NOW - timedelta(hours=1))
    add_odds(db, world.match, "pre", "max", "1x2", (2.00, 4.40, 40.0))
    add_odds(db, world.match, "pre", "max", "ou25", (2.30, None, 2.30))
    pb.record_bets(db, 14, NOW)
    keys = {(b.market, b.selection) for b in bets(db)}
    assert {("1x2", "home"), ("1x2", "away"), ("ou25", "over")} <= keys
    assert pb.settle_bets(db, NOW)["settled"] == 0  # not finished yet

    add_odds(db, world.match, "closing", "avg", "1x2", (1.70, 4.00, 6.00))  # the average is not the basis
    add_odds(db, world.match, "closing", "max", "1x2", (1.80, 4.20, 30.0))
    add_odds(db, world.match, "closing", "max", "ou25", (2.30, None, 2.30))
    finish(world, 2, 1)
    out = pb.settle_bets(db, NOW + timedelta(days=3))
    assert out["settled"] == len(keys) and out["clv_filled"] == len(keys)
    got = {(b.market, b.selection): b for b in bets(db)}
    home, away, over = got[("1x2", "home")], got[("1x2", "away")], got[("ou25", "over")]
    assert home.status == "settled" and home.won is True and home.profit == pytest.approx(1.0)
    assert float(home.closing_odds) == 1.8 and home.clv == pytest.approx(2.0 / 1.8 - 1)
    assert away.won is False and away.profit == -1.0 and away.clv == pytest.approx(40.0 / 30.0 - 1)
    assert over.won is True and over.profit == pytest.approx(1.3) and over.clv == pytest.approx(0.0)
    assert pb.settle_bets(db)["settled"] == 0  # settling twice changes nothing


def test_clv_is_filled_later_when_the_closing_price_arrives_after_the_result(world) -> None:
    db = world.db
    world.predict(pc.LIVE_MODEL_NAME, GRID, NOW - timedelta(hours=1))
    add_odds(db, world.match, "pre", "max", "1x2", (2.00, 4.40, 7.50))
    pb.record_bets(db, 14, NOW)
    finish(world, 0, 0)
    pb.settle_bets(db, NOW)
    assert all(b.status == "settled" and b.clv is None for b in bets(db))
    add_odds(db, world.match, "closing", "max", "1x2", (2.20, 4.40, 7.00))
    assert pb.settle_bets(db, NOW)["clv_filled"] >= 1
    home = next(b for b in bets(db) if b.selection == "home")
    assert home.won is False and home.clv == pytest.approx(2.0 / 2.2 - 1)


# ------------------------------------------------------------------ the page


def settled_bet(db: Session, world, i: int, clv: float, profit: float, model: str = pc.LIVE_MODEL_NAME) -> None:
    pred = world.predict(model, GRID, NOW - timedelta(days=1))
    m = Match(season=f"{i:04d}-{MODELS.index(model)}", date=date(1992, 9, 1) + timedelta(days=i % 28), status="finished", home_goals=1, away_goals=0,
              home_team_id=world.home.id, away_team_id=world.away.id)
    db.add(m)
    db.flush()
    db.add(PaperBet(match_id=m.id, prediction_id=pred.id, model_name=model, market="1x2", selection="home",
                    model_prob=0.6, odds_taken=Decimal("2.0"), odds_bookmaker="max", placed_at=NOW,
                    status="settled", won=profit > 0, profit=profit, clv=clv, closing_odds=Decimal("1.9")))
    db.flush()


def test_overview_has_profit_roi_clv_with_se_counts_and_a_verdict_per_model(world) -> None:
    db = world.db
    for i in range(4):
        settled_bet(db, world, i, clv=[0.02, 0.04, 0.06, 0.04][i], profit=[1.0, -1.0, -1.0, 1.0][i])
    settled_bet(db, world, 10, clv=-0.01, profit=-1.0, model=pc.CHALLENGER_MODEL_NAME)
    out = pb.overview(db)
    live, ch = out["summaries"]
    assert (live["model"], ch["model"]) == (pc.LIVE_MODEL_NAME, pc.CHALLENGER_MODEL_NAME)
    assert (live["settled"], live["open"], live["bets"], live["clv_bets"]) == (4, 0, 4, 4)
    assert live["profit"] == 0.0 and live["roi"] == 0.0 and live["profit_series"] == [1.0, 0.0, -1.0, 0.0]
    assert live["avg_clv"] == pytest.approx(0.04) and live["clv_se"] == pytest.approx(np.std([0.02, 0.04, 0.06, 0.04], ddof=1) / 2)
    assert live["verdict"] == pbt.TOO_EARLY  # far fewer than 200 bets
    assert (ch["settled"], ch["profit"]) == (1, -1.0) and ch["clv_se"] is None
    assert len(out["bets"]) == 5 and "1.02" in out["rule"]


def test_page_api_and_verdict_with_enough_bets(world) -> None:
    db = world.db
    for i in range(200):  # steady positive CLV, tiny spread: beats the closing line by far more than 2 SE
        settled_bet(db, world, i, clv=0.03 + (0.005 if i % 2 else -0.005), profit=1.0 if i % 3 == 0 else -1.0)
    app.dependency_overrides[get_db] = lambda: db
    try:
        body = TestClient(app).get("/api/paper-bets").json()
    finally:
        app.dependency_overrides.pop(get_db, None)
    live = body["summaries"][0]
    assert live["settled"] == 200 and live["verdict"] == pbt.BEATING and live["avg_clv"] == pytest.approx(0.03)
    assert set(body) == {"rule", "summaries", "bets"} and len(body["bets"]) == 200
    assert {"model", "market", "selection", "odds_taken", "clv", "profit", "status"} <= set(body["bets"][0])


# ------------------------------------------------------------------ pre-match odds for fixtures


FIXTURES_CSV = (
    "Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A,MaxH,MaxD,MaxA,AvgH,AvgD,AvgA,Max>2.5,Max<2.5,Avg>2.5,Avg<2.5\n"
    "E0,22/08/1992,15:00,Arsenal,Chelsea,2.10,3.40,3.60,2.20,3.60,3.80,2.05,3.35,3.50,1.95,2.00,1.90,1.95\n"
    "E0,22/08/1992,15:00,Everton,Fulham,2.00,3.40,3.80,2.10,3.50,4.00,1.98,3.30,3.70,1.90,2.00,1.85,1.95\n"
)


def test_fixture_odds_are_stored_as_pre_odds_on_scheduled_matches_only(db: Session, tmp_path: Path) -> None:
    arsenal, chelsea, everton, fulham = (db.scalar(select(Team).where(Team.name == n)) for n in
                                         ("Arsenal", "Chelsea", "Everton", "Fulham"))
    if None in (arsenal, chelsea, everton, fulham):
        pytest.skip("real teams not loaded")
    a = Match(season=SEASON, date=date(1992, 8, 22), status="scheduled", home_team_id=arsenal.id, away_team_id=chelsea.id)
    b = Match(season=SEASON, date=date(1992, 8, 22), status="finished", home_goals=1, away_goals=0,
              home_team_id=everton.id, away_team_id=fulham.id)
    db.add_all([a, b])
    db.flush()
    path = tmp_path / "fixtures.csv"
    path.write_text(FIXTURES_CSV, encoding="utf-8")
    counts = ingest_controller.ingest_fixture_odds(db, path, SEASON)
    assert counts["rows"] == 2 and counts["matched"] == 1 and counts["unmatched"] == 1
    rows = list(db.scalars(select(Odds).where(Odds.match_id == a.id)))
    assert rows and {o.timing for o in rows} == {"pre"} and {"1x2", "ou25"} <= {o.market for o in rows}
    assert not list(db.scalars(select(Odds).where(Odds.match_id == b.id)))  # a finished match is left alone
    avg = next(o for o in rows if o.bookmaker == "avg" and o.market == "1x2")
    assert (float(avg.price_1), float(avg.price_x), float(avg.price_2)) == (2.05, 3.35, 3.50)
    ingest_controller.ingest_fixture_odds(db, path, SEASON)  # idempotent
    assert len(list(db.scalars(select(Odds).where(Odds.match_id == a.id)))) == len(rows)
    assert a.status == "scheduled" and a.kickoff_utc is None  # the match row itself is never changed


def test_rows_of_other_divisions_are_ignored_even_when_the_club_names_match(db: Session, tmp_path: Path) -> None:
    arsenal, chelsea = (db.scalar(select(Team).where(Team.name == n)) for n in ("Arsenal", "Chelsea"))
    if None in (arsenal, chelsea):
        pytest.skip("real teams not loaded")
    m = Match(season=SEASON, date=date(1992, 8, 22), status="scheduled", home_team_id=arsenal.id, away_team_id=chelsea.id)
    db.add(m)
    db.flush()
    header, e0 = FIXTURES_CSV.splitlines()[:2]
    other_division = e0.replace("E0,", "E1,", 1).replace("2.05,3.35,3.50", "9.90,9.90,9.90")  # AvgH/AvgD/AvgA
    path = tmp_path / "fixtures.csv"
    path.write_text("\n".join([header, other_division, e0]) + "\n", encoding="utf-8")  # the E1 row comes FIRST
    counts = ingest_controller.ingest_fixture_odds(db, path, SEASON)
    assert counts["rows"] == 1 and counts["matched"] == 1
    avg = db.scalar(select(Odds).where(Odds.match_id == m.id, Odds.bookmaker == "avg", Odds.market == "1x2"))
    assert (float(avg.price_1), float(avg.price_x), float(avg.price_2)) == (2.05, 3.35, 3.50)  # from the E0 row


def test_fixtures_download_uses_the_cache_when_the_download_fails(tmp_path: Path) -> None:
    import httpx

    path = fd_csv.fixtures_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(FIXTURES_CSV, encoding="utf-8")

    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(broken))
    assert fd_csv.fetch_fixtures(tmp_path, client=client) == path
    path.unlink()
    with pytest.raises(httpx.HTTPError):
        fd_csv.fetch_fixtures(tmp_path, client=client)

    def ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=FIXTURES_CSV.encode())

    assert fd_csv.fetch_fixtures(tmp_path, client=httpx.Client(transport=httpx.MockTransport(ok))).read_text(encoding="utf-8") == FIXTURES_CSV
