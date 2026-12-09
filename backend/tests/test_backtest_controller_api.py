"""Controller and API tests for the backtest, on the synthetic league from test_ml_backtest."""

from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.controllers import backtest_controller as bc
from app.core.database import get_db
from app.main import app
from app.models import Match, ModelRun, Odds
from tests.test_ml_backtest import TEST_SEASON, TRAIN_SEASON, make_matches

KW = dict(min_train=30, workers=1)


@pytest.fixture
def league(db: Session) -> dict[str, list[Match]]:
    return make_matches(db)


def add_odds(db: Session, matches: list[Match], *, closing: bool = True) -> None:
    """Margin-bearing odds for every match: 1x2, over/under 2.5 and an Asian handicap."""
    for m in matches:
        for timing in (("pre", "closing") if closing else ("pre",)):
            bump = 0.0 if timing == "pre" else 0.1  # closing prices differ so we can tell them apart
            db.add_all([
                Odds(match_id=m.id, bookmaker="avg", market="1x2", timing=timing,
                     price_1=2.2 + bump, price_x=3.4, price_2=3.3),
                Odds(match_id=m.id, bookmaker="avg", market="ou25", timing=timing, line=2.5,
                     price_1=1.9, price_2=1.95),
                Odds(match_id=m.id, bookmaker="avg", market="ah", timing=timing, line=-0.25,
                     price_1=1.95, price_2=1.95),
            ])
    db.flush()


# ------------------------------------------------------------------ records


def test_build_records_prefers_closing_prices(db: Session, league) -> None:
    add_odds(db, league[TEST_SEASON])
    run_id = bc.bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)["runs"][0.001]
    records = bc.build_records(db, run_id)
    assert len(records) == 30 and records == sorted(records, key=lambda r: (r.date, r.match_id))
    quote = records[0].odds[("avg", "1x2")]
    assert quote.timing == "closing" and quote.prices[0] == pytest.approx(2.3)
    assert records[0].odds[("avg", "ah")].line == -0.25
    assert records[0].grid.sum() == pytest.approx(1.0)


def test_build_records_falls_back_to_pre_match_and_handles_no_odds(db: Session, league) -> None:
    add_odds(db, league[TEST_SEASON][:5], closing=False)
    run_id = bc.bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)["runs"][0.001]
    records = bc.build_records(db, run_id)
    assert records[0].odds[("avg", "1x2")].timing == "pre"
    assert records[-1].odds == {}  # a match with no prices still gets scored on its own
    assert bc.build_records(db, -1) == []  # unknown cache run: nothing to score


# ------------------------------------------------------------------ running and storing


def test_run_backtest_scores_and_stores_a_run(db: Session, league) -> None:
    add_odds(db, league[TEST_SEASON])
    run, metrics = bc.run_backtest(db, 0.001, [TEST_SEASON], **KW)
    assert run.model_name == bc.MODEL_NAME and run.params_json["kind"] == "custom"
    assert run.params_json["xi"] == 0.001 and run.trained_up_to == max(m.date for m in league[TEST_SEASON])
    assert db.get(ModelRun, run.id).metrics_json == metrics
    assert metrics["n_matches"] == 30 and metrics["failed_blocks"] == []
    v = metrics["vs_market_1x2"]
    assert v["model"]["n"] == v["market"]["n"] == 30 and v["closing_share"] == 1.0
    assert metrics["ou25"]["n"] == 30 and metrics["ah_main_line"]["n"] <= 30
    assert set(metrics["bets"]) == {"avg", "max"} and metrics["bets"]["max"]["thresholds"]["0.0"]["bets"] == 0
    assert metrics["verdict"]["label"] in ("PASS", "FAIL")
    assert metrics["verdict"]["enough_bets"] is False  # a 30-match league can never reach 500 bets


def test_run_backtest_without_any_odds_still_reports_model_metrics(db: Session, league) -> None:
    _, metrics = bc.run_backtest(db, 0.001, [TEST_SEASON], **KW)
    assert metrics["vs_market_1x2"] is None and metrics["verdict"] is None
    assert metrics["model_1x2_all_matches"]["n"] == 30


def test_run_backtest_rejects_unknown_seasons_and_empty_runs(db: Session, league) -> None:
    with pytest.raises(bc.BacktestError, match="1066-1067"):
        bc.run_backtest(db, 0.001, ["1066-1067"], **KW)
    with pytest.raises(bc.BacktestError, match="no predictions"):
        bc.run_backtest(db, 0.001, [TRAIN_SEASON], **KW)  # the first season has no history to learn from


def test_tune_xi_picks_the_lowest_rps_on_a_common_match_set(db: Session, league) -> None:
    run, metrics = bc.tune_xi(db, [0.001, 0.003], [TEST_SEASON], **KW, kind="custom")
    assert [r["xi"] for r in metrics["table"]] == [0.001, 0.003] and metrics["n_matches"] == 30
    best = min(metrics["table"], key=lambda r: r["rps"])
    assert metrics["best_xi"] == best["xi"] and run.metrics_json["best_xi"] == best["xi"]
    assert all(0 < r["rps"] < 0.5 and 0 < r["accuracy"] <= 1 for r in metrics["table"])


# ------------------------------------------------------------------ the hold-out guard


def test_holdout_can_only_be_scored_once(db: Session, league, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bc, "holdout_seasons", lambda _db: [TEST_SEASON])  # pretend this is the hold-out
    monkeypatch.setattr(bc, "holdout_used", lambda _db: None)
    run, _ = bc.run_backtest(db, 0.001, [TEST_SEASON], **KW)
    assert run.params_json["kind"] == "holdout"

    class Used:
        id, params_json = 99, {"xi": 0.001}

    monkeypatch.setattr(bc, "holdout_used", lambda _db: Used)
    with pytest.raises(bc.BacktestError, match="already scored"):
        bc.run_backtest(db, 0.002, [TEST_SEASON], **KW)
    again, _ = bc.run_backtest(db, 0.002, [TEST_SEASON], force_holdout=True, **KW)  # explicit override
    assert again.id != run.id and again.params_json["xi"] == 0.002


def test_holdout_used_and_latest_helpers(db: Session) -> None:
    db.add(ModelRun(model_name=bc.MODEL_NAME, params_json={"kind": "tuning", "xis": [1]},
                    metrics_json={"best_xi": 0.0123}))
    db.add(ModelRun(model_name=bc.MODEL_NAME, params_json={"kind": "holdout", "xi": 0.5}, metrics_json={}))
    db.flush()
    assert bc.latest_tuned_xi(db) == 0.0123
    assert bc.holdout_used(db).params_json["xi"] == 0.5
    assert bc.latest_run(db).params_json["kind"] == "holdout"
    assert bc.latest_run(db, "tuning").metrics_json["best_xi"] == 0.0123
    assert bc.latest_run(db, "custom") is None or bc.latest_run(db, "custom").params_json["kind"] == "custom"


def test_season_helpers(db: Session, league) -> None:
    seasons = bc.all_seasons(db)
    assert seasons == sorted(seasons) and TRAIN_SEASON in seasons and "2022-2023" in seasons
    assert all(s <= bc.LAST_TUNING_SEASON for s in bc.tuning_seasons(db))
    assert TRAIN_SEASON in bc.tuning_seasons(db) and TEST_SEASON in bc.tuning_seasons(db)
    assert all(s >= bc.FIRST_HOLDOUT_SEASON for s in bc.holdout_seasons(db))
    assert TEST_SEASON not in bc.holdout_seasons(db)


# ------------------------------------------------------------------ API


@pytest.fixture
def client(db: Session):
    app.dependency_overrides[get_db] = lambda: db
    bc._job.update(running=False, progress=None, error=None)
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
        bc._job.update(running=False, progress=None, error=None)


def test_latest_returns_the_stored_run_and_job_state(client: TestClient, db: Session) -> None:
    db.add(ModelRun(model_name=bc.MODEL_NAME, trained_up_to=date(2026, 5, 1),
                    params_json={"kind": "holdout", "xi": 0.002, "seasons": ["2022-2023"]},
                    metrics_json={"n_matches": 380, "verdict": {"label": "FAIL"}}))
    db.flush()
    body = client.get("/api/backtests/latest").json()
    assert body["running"] is False and body["error"] is None
    assert body["run"]["kind"] == "holdout" and body["run"]["params"] == {"xi": 0.002, "seasons": ["2022-2023"]}
    assert body["run"]["metrics"]["verdict"]["label"] == "FAIL" and body["run"]["trained_up_to"] == "2026-05-01"
    assert client.get("/api/backtests/latest?kind=bogus").status_code == 422


def test_run_starts_a_background_job_and_rejects_a_second(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(bc, "run_job", lambda *a: calls.append(a))  # do not actually fit anything
    resp = client.post("/api/backtests/run", json={"mode": "tune", "xi": 0.001, "seasons": ["2024-2025"]})
    assert resp.status_code == 202 and resp.json()["status"] == "started"
    assert calls == [("tune", 0.001, ["2024-2025"], 4)]
    # the stub never cleared the running flag, so the next request is refused
    again = client.post("/api/backtests/run", json={"mode": "tune"})
    assert again.status_code == 409 and "already running" in again.json()["detail"]
    assert client.get("/api/backtests/latest").json()["running"] is True


def test_run_refuses_a_second_default_holdout(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class Used:
        id = 7

    monkeypatch.setattr(bc, "holdout_used", lambda _db: Used)
    resp = client.post("/api/backtests/run", json={"mode": "holdout"})
    assert resp.status_code == 422 and "already scored" in resp.json()["detail"]
    assert bc.job_status()["running"] is False  # a refused request must not leave the job marked as running


def test_run_validates_input(client: TestClient) -> None:
    assert client.post("/api/backtests/run", json={"mode": "everything"}).status_code == 422
    assert client.post("/api/backtests/run", json={"mode": "tune", "xi": -1}).status_code == 422


def test_job_records_failures_instead_of_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    bc._job.update(running=False, progress=None, error=None)
    bc.start_job()

    def boom(*_a, **_k):
        raise RuntimeError("database exploded")

    monkeypatch.setattr(bc, "tune_xi", boom)
    bc.run_job("tune", 0.001, ["2024-2025"], 1)
    status = bc.job_status()
    assert status["running"] is False and "database exploded" in status["error"] and status["progress"] == "failed"
    bc._job.update(running=False, progress=None, error=None)

