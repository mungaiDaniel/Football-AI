"""Run, score and store backtests.

Two kinds of stored result (ModelRun, model_name "dc_backtest"; the prediction cache itself
is model_name "dc_walkforward"):

* kind "tuning"  - xi chosen by 1X2 RPS on the tuning seasons (2005/06-2021/22).
* kind "holdout" - the single scored run on 2022/23 onwards with the chosen xi. The
  controller refuses a second holdout run unless forced, so the hold-out cannot be
  re-scored again and again until it looks good.
* kind "custom"  - any other seasons/xi, e.g. a quick test run. Never blocked.
"""

import threading
from datetime import date
from decimal import Decimal
from typing import Callable

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.ml import backtest as bt
from app.ml import evaluation as ev
from app.ml import markets
from app.models import Match, ModelRun, Odds

MODEL_NAME = "dc_backtest"
TUNING_XIS = (0.0005, 0.001, 0.0015, 0.002, 0.003)
LAST_TUNING_SEASON = "2021-2022"
FIRST_HOLDOUT_SEASON = "2022-2023"
BENCHMARK_BOOK = "avg"  # average of the market: covers every season; Pinnacle has gaps
BET_BOOKS = ("avg", "max")  # average price, and the best price on offer
MARGIN_METHOD = "power"


class BacktestError(ValueError):
    """A backtest request that cannot be run (bad input, hold-out already used, ...)."""


class BacktestBusyError(BacktestError):
    """A backtest is already running."""


# ---------------------------------------------------------------------- seasons


def all_seasons(db: Session) -> list[str]:
    return sorted(db.scalars(select(Match.season).where(Match.status == "finished").distinct()))


def tuning_seasons(db: Session) -> list[str]:
    return [s for s in all_seasons(db) if s <= LAST_TUNING_SEASON]


def holdout_seasons(db: Session) -> list[str]:
    return [s for s in all_seasons(db) if s >= FIRST_HOLDOUT_SEASON]


def _check_seasons(db: Session, seasons: list[str]) -> list[str]:
    known = set(all_seasons(db))
    unknown = [s for s in seasons if s not in known]
    if unknown:
        raise BacktestError(f"no finished matches for season(s): {', '.join(unknown)}")
    return sorted(seasons)


# ---------------------------------------------------------------------- records


def build_records(db: Session, run_id: int, books: tuple[str, ...] = BET_BOOKS) -> list[ev.MatchRecord]:
    """Predictions of a cache run joined with results and prices (closing preferred)."""
    return records_from_grids(db, bt.load_predictions(db, run_id), books)


def records_from_grids(
    db: Session, grids: dict[int, np.ndarray], books: tuple[str, ...] = BET_BOOKS
) -> list[ev.MatchRecord]:
    """Scoreline grids (match id -> grid) joined with results and prices (closing preferred)."""
    if not grids:
        return []
    ids = list(grids)
    matches = {
        m.id: m
        for m in db.scalars(select(Match).where(Match.id.in_(ids)))
    }
    records = {
        i: ev.MatchRecord(i, m.date, m.season, m.home_goals, m.away_goals, grids[i])
        for i, m in matches.items()
    }
    rows = db.scalars(select(Odds).where(Odds.match_id.in_(ids), Odds.bookmaker.in_(books)))
    for o in rows:
        prices = (
            (o.price_1, o.price_x, o.price_2) if o.market == "1x2" else (o.price_1, o.price_2)
        )
        if any(p is None for p in prices):
            continue
        if o.market == "ah" and o.line is None:
            continue
        key = (o.bookmaker, o.market)
        existing = records[o.match_id].odds.get(key)
        if existing is not None and existing.timing == "closing":
            continue  # closing prices win over pre-match ones
        if existing is not None and o.timing == "pre":
            continue
        records[o.match_id].odds[key] = ev.Quote(
            tuple(float(p) for p in prices), "closing" if o.timing == "closing" else "pre",
            float(o.line) if o.line is not None else None,
        )
    return sorted(records.values(), key=lambda r: (r.date, r.match_id))


# ---------------------------------------------------------------------- scoring


def evaluate_records(records: list[ev.MatchRecord]) -> dict:
    """All metrics for a set of scored matches (see module docstring of ml/evaluation)."""
    if not records:
        raise BacktestError("no predictions to evaluate")
    probs, y = ev.forecasts_1x2(records)
    versus = ev.score_1x2_vs_market(records, BENCHMARK_BOOK, MARGIN_METHOD)
    metrics: dict = {
        "n_matches": len(records),
        "first_date": records[0].date.isoformat(),
        "last_date": records[-1].date.isoformat(),
        "benchmark": f"{BENCHMARK_BOOK} {'closing' if versus and versus['closing_share'] > 0.5 else 'pre-match'} "
                     f"odds, margin removed ({MARGIN_METHOD})" if versus else None,
        "model_1x2_all_matches": ev.score_1x2(probs, y),
        "vs_market_1x2": versus,
        "ou25": ev.score_two_way(records, "ou25", BENCHMARK_BOOK, MARGIN_METHOD),
        "ah_main_line": ev.score_two_way(records, "ah", BENCHMARK_BOOK, MARGIN_METHOD),
        "by_season": ev.rps_by_season(records, BENCHMARK_BOOK, MARGIN_METHOD),
        "bets": {book: ev.betting_report(records, book) for book in BET_BOOKS},
    }
    if versus:
        primary = metrics["bets"][BENCHMARK_BOOK]["thresholds"]["0.0"]
        metrics["verdict"] = ev.verdict(versus["model"]["rps"], versus["market"]["rps"], primary)
        metrics["verdict"]["rule_bets_threshold"] = 0.0
        metrics["verdict"]["rule_bets_book"] = BENCHMARK_BOOK
    else:
        metrics["verdict"] = None
    return metrics


def _save_run(db: Session, kind: str, params: dict, metrics: dict, trained_up_to: date | None) -> ModelRun:
    run = ModelRun(model_name=MODEL_NAME, params_json={"kind": kind, **params},
                   trained_up_to=trained_up_to, metrics_json=metrics)
    db.add(run)
    db.commit()
    return run


# ---------------------------------------------------------------------- tuning


def tune_xi(
    db: Session,
    xis: list[float],
    seasons: list[str],
    *,
    seasons_back: int | None = None,
    min_train: int = bt.MIN_TRAIN_MATCHES,
    workers: int = 1,
    fresh: bool = False,
    progress: Callable[[dict], None] | None = None,
    kind: str = "tuning",
) -> tuple[ModelRun, dict]:
    """Walk forward over `seasons` for each xi and rank them by 1X2 RPS (model only).

    Every xi is scored on the same matches (those predicted for all of them).
    """
    seasons = _check_seasons(db, seasons)
    report = bt.run_walkforward(db, list(xis), seasons, seasons_back=seasons_back, min_train=min_train, workers=workers,
                                fresh=fresh, progress=progress)
    per_xi = {xi: bt.load_predictions(db, run_id) for xi, run_id in report["runs"].items()}
    wanted = {i for i, s in bt.season_map(db).items() if s in seasons}
    common = set.intersection(*(set(p) & wanted for p in per_xi.values())) if per_xi else set()
    if not common:
        raise BacktestError("no matches were predicted for every xi; nothing to tune on")

    rows = db.execute(select(Match.id, Match.home_goals, Match.away_goals).where(Match.id.in_(common))).all()
    outcome = {i: ev.outcome_index(h, a) for i, h, a in rows}
    ids = sorted(common)
    y = np.array([outcome[i] for i in ids])
    table = []
    for xi, preds in per_xi.items():
        probs = np.array([markets.result_probs(preds[i]) for i in ids])
        s = ev.score_1x2(probs, y)
        table.append({"xi": xi, "rps": s["rps"], "log_loss": s["log_loss"], "brier": s["brier"],
                      "accuracy": s["accuracy"]})
    best = min(table, key=lambda r: r["rps"])
    metrics = {
        "n_matches": len(ids),
        "table": table,
        "best_xi": best["xi"],
        "failed_blocks": [list(f) for f in report["failed"]],
        "skipped_blocks": len(report["skipped"]),
        "blocks_fitted": report["fitted"],
        "blocks_from_cache": report["cached"],
    }
    run = _save_run(db, kind, {"xis": list(xis), "seasons": seasons, "seasons_back": seasons_back},
                    metrics, None)
    return run, metrics


# ---------------------------------------------------------------------- hold-out


def holdout_used(db: Session) -> ModelRun | None:
    return db.scalar(
        select(ModelRun)
        .where(ModelRun.model_name == MODEL_NAME, ModelRun.params_json["kind"].astext == "holdout")
        .order_by(ModelRun.id.desc())
    )


def latest_tuned_xi(db: Session) -> float | None:
    run = db.scalar(
        select(ModelRun)
        .where(ModelRun.model_name == MODEL_NAME, ModelRun.params_json["kind"].astext == "tuning")
        .order_by(ModelRun.id.desc())
    )
    return run.metrics_json["best_xi"] if run and run.metrics_json else None


def run_backtest(
    db: Session,
    xi: float,
    seasons: list[str],
    *,
    seasons_back: int | None = None,
    min_train: int = bt.MIN_TRAIN_MATCHES,
    workers: int = 1,
    fresh: bool = False,
    force_holdout: bool = False,
    progress: Callable[[dict], None] | None = None,
) -> tuple[ModelRun, dict]:
    """Walk forward over `seasons` with one xi, score everything and store it.

    If `seasons` is exactly the hold-out (2022/23 onwards) the run is kind "holdout" and
    is refused when a hold-out run already exists (unless force_holdout).
    """
    seasons = _check_seasons(db, seasons)
    kind = "holdout" if seasons == holdout_seasons(db) else "custom"
    if kind == "holdout" and not force_holdout:
        used = holdout_used(db)
        if used is not None:
            raise BacktestError(
                f"the hold-out was already scored (run {used.id}, xi={used.params_json.get('xi')}). "
                "Scoring it again with other settings would be peeking; pass force to override."
            )
    report = bt.run_walkforward(db, [xi], seasons, seasons_back=seasons_back, min_train=min_train, workers=workers,
                                fresh=fresh, progress=progress)
    records = build_records(db, report["runs"][xi])
    records = [r for r in records if r.season in seasons]
    metrics = evaluate_records(records)
    metrics["failed_blocks"] = [list(f) for f in report["failed"]]
    metrics["blocks_fitted"] = report["fitted"]
    metrics["blocks_from_cache"] = report["cached"]
    run = _save_run(db, kind, {"xi": xi, "seasons": seasons, "seasons_back": seasons_back,
                               "benchmark": BENCHMARK_BOOK, "margin_method": MARGIN_METHOD},
                    metrics, records[-1].date)
    return run, metrics


# ---------------------------------------------------------------------- reading results


def latest_run(db: Session, kind: str | None = None) -> ModelRun | None:
    stmt = select(ModelRun).where(ModelRun.model_name == MODEL_NAME)
    if kind:
        stmt = stmt.where(ModelRun.params_json["kind"].astext == kind)
    return db.scalar(stmt.order_by(ModelRun.id.desc()))


# ---------------------------------------------------------------------- background job state

_lock = threading.Lock()
_job: dict = {"running": False, "progress": None, "error": None, "started": None}


def job_status() -> dict:
    with _lock:
        return dict(_job)


def _set_job(**changes) -> None:
    with _lock:
        _job.update(changes)


def start_job() -> None:
    """Mark a job as running, or raise BacktestBusyError if one already is."""
    with _lock:
        if _job["running"]:
            raise BacktestBusyError("a backtest is already running")
        _job.update(running=True, progress="starting", error=None)


def run_job(mode: str, xi: float | None, seasons: list[str] | None, workers: int) -> None:
    """Background entry point (own DB session). Call start_job() first."""
    def progress(e: dict) -> None:
        _set_job(progress=f"xi={e['xi']} {e['season']} block {e['block']}/{e['n_blocks']} "
                          f"({e['done']}/{e['total']} fits, {e['elapsed']:.0f}s)")

    try:
        with SessionLocal() as db:
            if mode == "tune":
                tune_xi(db, list(TUNING_XIS) if xi is None else [xi],
                        seasons or tuning_seasons(db), workers=workers, progress=progress)
            else:
                chosen = xi if xi is not None else latest_tuned_xi(db)
                if chosen is None:
                    raise BacktestError("no tuned xi yet: run mode 'tune' first or pass xi")
                run_backtest(db, chosen, seasons or holdout_seasons(db), workers=workers, progress=progress)
        _set_job(progress="finished")
    except Exception as exc:
        _set_job(error=f"{type(exc).__name__}: {exc}", progress="failed")
    finally:
        _set_job(running=False)


def decimal_free(value):
    """Plain-JSON copy of a metrics structure (Decimal -> float)."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: decimal_free(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [decimal_free(v) for v in value]
    return value

