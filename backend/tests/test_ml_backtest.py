"""Walk-forward tests on a tiny synthetic league in 1990s seasons.

The real database holds 2005+ data, so these seasons never mix with it: a block's training
set is only matches dated before it. Everything is rolled back after each test.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.ml import backtest as bt
from app.models import Match, ModelRun, Prediction, Team

TEAMS = ["BT Alpha", "BT Bravo", "BT Charlie", "BT Delta", "BT Echo", "BT Foxtrot"]
TRAIN_SEASON, TEST_SEASON = "1990-1991", "1991-1992"
STARTS = {TRAIN_SEASON: date(1990, 8, 18), TEST_SEASON: date(1991, 8, 17)}
ATTACK = dict(zip(TEAMS, (0.4, 0.2, 0.0, 0.0, -0.2, -0.4)))
KW = dict(min_train=30, workers=1)  # tiny league: 30 matches of history are enough


def make_matches(db: Session) -> dict[str, list[Match]]:
    """Two seasons of a double round robin; three matches a week, so ten gameweeks each."""
    rng = np.random.default_rng(11)
    teams = {n: Team(name=n, short_name=n[3:6].upper()) for n in TEAMS}
    db.add_all(teams.values())
    db.flush()
    pairs = [(h, a) for h in TEAMS for a in TEAMS if h != a]
    out: dict[str, list[Match]] = {}
    for season, start in STARTS.items():
        out[season] = []
        for k, (h, a) in enumerate(pairs):
            m = Match(
                season=season, date=start + timedelta(days=7 * (k // 3)), status="finished",
                home_team_id=teams[h].id, away_team_id=teams[a].id,
                home_goals=int(rng.poisson(np.exp(0.25 + ATTACK[h] - ATTACK[a] / 2))),
                away_goals=int(rng.poisson(np.exp(ATTACK[a] - ATTACK[h] / 2))),
            )
            out[season].append(m)
        db.add_all(out[season])
    db.flush()
    return out


@pytest.fixture
def league(db: Session) -> dict[str, list[Match]]:
    return make_matches(db)


def predictions(db: Session, run_id: int) -> dict[int, np.ndarray]:
    return bt.load_predictions(db, run_id)


# ------------------------------------------------------------------ blocks


def frame(*dates: date) -> pd.DataFrame:
    return pd.DataFrame({"match_id": range(1, len(dates) + 1), "date": pd.to_datetime(list(dates))})


def test_make_blocks_groups_dates_hand_checked() -> None:
    d = date(2024, 8, 1)
    # Aug 1, 3, 7 are within 7 days of Aug 1; Aug 8 starts the next block; Aug 15 the one after
    blocks = bt.make_blocks(frame(d, d, d + timedelta(2), d + timedelta(6), d + timedelta(7),
                                  d + timedelta(14)), "2024-2025")
    assert [b.match_ids for b in blocks] == [(1, 2, 3, 4), (5,), (6,)]
    assert [b.start for b in blocks] == [d, d + timedelta(7), d + timedelta(14)]
    assert [b.number for b in blocks] == [1, 2, 3] and all(b.n_blocks == 3 for b in blocks)


def test_make_blocks_covers_every_match_once_and_handles_gaps() -> None:
    d = date(2024, 8, 1)
    gaps = frame(d, d + timedelta(30), d + timedelta(31), d + timedelta(100))
    blocks = bt.make_blocks(gaps, "x")
    assert sorted(i for b in blocks for i in b.match_ids) == [1, 2, 3, 4]
    assert [len(b.match_ids) for b in blocks] == [1, 2, 1]
    assert bt.make_blocks(frame(), "x") == []


def test_train_frame_is_strictly_before_the_block() -> None:
    d = date(2024, 8, 10)
    hist = frame(d - timedelta(1), d, d + timedelta(1))
    assert list(bt.train_frame(hist, d, None)["match_id"]) == [1]  # the match ON the start date is excluded


def test_train_frame_window() -> None:
    hist = frame(date(2019, 9, 1), date(2022, 9, 1), date(2024, 3, 1))
    # block in 2024-25 with 1 season back: window starts 2023-08-01
    assert list(bt.train_frame(hist, date(2024, 9, 1), 1)["match_id"]) == [3]
    assert list(bt.train_frame(hist, date(2024, 9, 1), None)["match_id"]) == [1, 2, 3]


def test_fit_block_reports_errors_instead_of_raising() -> None:
    task = {"key": ("k",), "xi": 0.001, "min_team_matches": 10, "start": date(2024, 1, 1),
            "train": pd.DataFrame(columns=["date", "home_team", "away_team", "home_goals", "away_goals"]),
            "fixtures": [(1, "A", "B")]}
    out = bt.fit_block(task)
    assert out["rows"] == [] and "no matches to fit" in out["error"] and out["key"] == ("k",)


# ------------------------------------------------------------------ walk-forward


def test_walkforward_predicts_every_match_once_per_block(db: Session, league) -> None:
    report = bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)
    run_id = report["runs"][0.001]
    preds = predictions(db, run_id)
    assert set(preds) == {m.id for m in league[TEST_SEASON]}
    assert report["fitted"] == 10 and report["blocks"] == 10  # one fit per gameweek, not per match
    assert report["failed"] == [] and report["cached"] == 0 and report["skipped"] == []
    for grid in preds.values():
        assert grid.shape == (11, 11) and grid.sum() == pytest.approx(1.0) and (grid >= 0).all()
    run = db.get(ModelRun, run_id)
    assert run.model_name == bt.CACHE_MODEL_NAME and run.params_json["xi"] == 0.001


def test_the_first_season_has_no_history_so_it_is_skipped(db: Session, league) -> None:
    report = bt.run_walkforward(db, [0.001], [TRAIN_SEASON, TEST_SEASON], **KW)
    preds = predictions(db, report["runs"][0.001])
    assert not any(m.id in preds for m in league[TRAIN_SEASON])  # nothing before it to learn from
    assert {m.id for m in league[TEST_SEASON]} <= set(preds)
    assert (TRAIN_SEASON, 1) in report["skipped"]


def test_each_block_uses_only_earlier_matches(db: Session, league) -> None:
    """Changing results in gameweek k must not move predictions for weeks 1..k, only later ones."""
    season = league[TEST_SEASON]
    base = predictions(db, bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)["runs"][0.001])

    changed_date = STARTS[TEST_SEASON] + timedelta(days=7 * 4)  # the fifth gameweek
    db.execute(update(Match).where(Match.season == TEST_SEASON, Match.date == changed_date)
               .values(home_goals=3, away_goals=3))
    db.flush()
    report = bt.run_walkforward(db, [0.001], [TEST_SEASON], fresh=True, **KW)
    assert report["failed"] == []
    after = predictions(db, report["runs"][0.001])

    for m in season:
        if m.date <= changed_date:
            np.testing.assert_array_equal(after[m.id], base[m.id], err_msg=f"leak into {m.date}")
        else:
            assert not np.allclose(after[m.id], base[m.id]), f"later match {m.date} ignored new results"


def test_interrupted_run_resumes_from_the_cache(db: Session, league) -> None:
    run_id = bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)["runs"][0.001]
    before = predictions(db, run_id)

    # simulate an interruption: the last two gameweeks never got saved
    cut = STARTS[TEST_SEASON] + timedelta(days=7 * 8)
    lost = [m.id for m in league[TEST_SEASON] if m.date >= cut]
    db.query(Prediction).filter(Prediction.model_run_id == run_id, Prediction.match_id.in_(lost)).delete()
    assert len(predictions(db, run_id)) == len(before) - len(lost)

    again = bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)
    assert again["runs"][0.001] == run_id  # same cache run
    assert again["fitted"] == 2 and again["cached"] == 8  # only the missing blocks were refitted
    after = predictions(db, run_id)
    assert set(after) == set(before)
    for i in before:
        np.testing.assert_allclose(after[i], before[i])  # resumed fits agree with the originals
    assert db.scalar(select(func.count()).select_from(Prediction)
                     .where(Prediction.model_run_id == run_id)) == len(before)  # no duplicates

    third = bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)
    assert third["fitted"] == 0 and third["cached"] == 10  # fully cached: nothing to do


def test_cache_is_per_xi_and_fresh_discards_it(db: Session, league) -> None:
    report = bt.run_walkforward(db, [0.001, 0.003], [TEST_SEASON], **KW)
    a, b = (predictions(db, report["runs"][xi]) for xi in (0.001, 0.003))
    assert report["runs"][0.001] != report["runs"][0.003] and report["fitted"] == 20
    some = league[TEST_SEASON][-1].id
    assert not np.allclose(a[some], b[some])  # different decay, different forecast

    fresh = bt.run_walkforward(db, [0.001], [TEST_SEASON], fresh=True, **KW)
    assert fresh["fitted"] == 10 and fresh["cached"] == 0
    assert len(predictions(db, fresh["runs"][0.001])) == len(a)


def test_progress_callback_reports_season_block_and_elapsed(db: Session, league) -> None:
    events: list[dict] = []
    bt.run_walkforward(db, [0.001], [TEST_SEASON], progress=events.append, **KW)
    assert len(events) == 10
    assert events[-1]["done"] == events[-1]["total"] == 10
    assert all(e["season"] == TEST_SEASON and e["n_blocks"] == 10 and e["elapsed"] >= 0 for e in events)
    assert {e["block"] for e in events} == set(range(1, 11))


def test_a_failed_block_is_reported_and_skipped(db: Session, league, monkeypatch: pytest.MonkeyPatch) -> None:
    real = bt.fit_block

    def flaky(task):
        return {"key": task["key"], "rows": [], "error": "ConvergenceError: boom"} if task["key"][2] == 3 else real(task)

    monkeypatch.setattr(bt, "fit_block", flaky)
    report = bt.run_walkforward(db, [0.001], [TEST_SEASON], **KW)
    assert [(f[1], f[2]) for f in report["failed"]] == [(TEST_SEASON, 3)]
    assert len(predictions(db, report["runs"][0.001])) == 30 - 3  # the other nine blocks are saved

