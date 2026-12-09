"""Walk-forward backtest of the full-time Dixon-Coles model.

Each season is cut into blocks of about a week (one gameweek). For every block the model
is fitted ONLY on matches dated strictly before the block's first match, and then predicts
every match in the block: one fit per block, not per match.

Predictions are cached in the database, one ModelRun (model_name "dc_walkforward") per
(xi, window, block length), holding one Prediction row per match. A rerun skips blocks
that are already complete, so an interrupted run resumes where it stopped. Fits run in
a process pool; only the parent process touches the database.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

import numpy as np
import pandas as pd
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from app.ml.dixon_coles import DixonColesModel
from app.ml.features import load_finished_matches, window_start
from app.models import Match, ModelRun, Prediction

CACHE_MODEL_NAME = "dc_walkforward"
BLOCK_DAYS = 7
MIN_TRAIN_MATCHES = 380  # one full season of history before the first prediction
FAR_FUTURE = date(2100, 1, 1)


@dataclass(frozen=True)
class Block:
    """One gameweek-sized group of matches predicted by a single fit."""

    season: str
    number: int  # 1-based within the season
    n_blocks: int  # blocks in the season
    start: date  # first match date; the model sees matches strictly before this
    match_ids: tuple[int, ...]


# ---------------------------------------------------------------------- blocks


def make_blocks(season_matches: pd.DataFrame, season: str, days: int = BLOCK_DAYS) -> list[Block]:
    """Split one season's matches into blocks that each span fewer than `days` days.

    A block starts on the first date not yet assigned and takes every match up to
    start + days - 1. `season_matches` needs columns match_id and date.
    """
    df = season_matches.sort_values(["date", "match_id"])
    blocks: list[tuple[date, tuple[int, ...]]] = []
    i, n = 0, len(df)
    dates = df["date"].dt.date.to_numpy()
    ids = df["match_id"].to_numpy()
    while i < n:
        start = dates[i]
        end = start + timedelta(days=days)
        j = i
        while j < n and dates[j] < end:
            j += 1
        blocks.append((start, tuple(int(x) for x in ids[i:j])))
        i = j
    return [Block(season, k + 1, len(blocks), s, m) for k, (s, m) in enumerate(blocks)]


def train_frame(history: pd.DataFrame, start: date, seasons_back: int | None) -> pd.DataFrame:
    """Matches strictly before `start` (limited to the last `seasons_back` seasons if set)."""
    train = history[history["date"] < pd.Timestamp(start)]
    if seasons_back is not None:
        train = train[train["date"] >= pd.Timestamp(window_start(start, seasons_back))]
    return train


# ---------------------------------------------------------------------- one fit (runs in a worker)


def fit_block(task: dict) -> dict:
    """Fit on task["train"] and predict task["fixtures"]; never raises (errors are returned).

    Top-level so it can be sent to worker processes.
    """
    try:
        model = DixonColesModel(xi=task["xi"], min_team_matches=task["min_team_matches"])
        model.fit(task["train"], task["start"])
        rows = []
        for match_id, home, away in task["fixtures"]:
            p = model.predict(home, away)
            rows.append((match_id, p.exp_home_goals, p.exp_away_goals, p.grid))
        return {"key": task["key"], "rows": rows, "error": None}
    except Exception as exc:  # a failed block is reported, not fatal
        return {"key": task["key"], "rows": [], "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------- cache


def cache_params(
    xi: float, seasons_back: int | None, block_days: int, min_team_matches: int, min_train: int
) -> dict:
    return {"xi": xi, "seasons_back": seasons_back, "block_days": block_days,
            "min_team_matches": min_team_matches, "min_train": min_train}


def get_cache_run(db: Session, params: dict) -> ModelRun:
    """The ModelRun holding cached predictions for these parameters (created if missing)."""
    run = db.scalar(
        select(ModelRun).where(ModelRun.model_name == CACHE_MODEL_NAME, ModelRun.params_json == params)
    )
    if run is None:
        run = ModelRun(model_name=CACHE_MODEL_NAME, params_json=params)
        db.add(run)
        db.commit()
    return run


def cached_match_ids(db: Session, run_id: int) -> set[int]:
    return set(db.scalars(select(Prediction.match_id).where(Prediction.model_run_id == run_id)))


def clear_cache(db: Session, run_id: int) -> None:
    db.execute(delete(Prediction).where(Prediction.model_run_id == run_id))
    db.commit()


def load_predictions(db: Session, run_id: int, match_ids: set[int] | None = None) -> dict[int, np.ndarray]:
    """match_id -> scoreline grid for the cached predictions of a run."""
    stmt = select(Prediction.match_id, Prediction.score_grid).where(Prediction.model_run_id == run_id)
    out = {}
    for match_id, grid in db.execute(stmt):
        if match_ids is None or match_id in match_ids:
            out[match_id] = np.asarray(grid, dtype=float)
    return out


# ---------------------------------------------------------------------- the walk-forward


ProgressFn = Callable[[dict], None]


def season_map(db: Session) -> dict[int, str]:
    """match_id -> season label for every finished match."""
    rows = db.execute(select(Match.id, Match.season).where(Match.status == "finished"))
    return {int(i): s for i, s in rows}


def run_walkforward(
    db: Session,
    xis: list[float],
    seasons: list[str],
    *,
    seasons_back: int | None = None,
    block_days: int = BLOCK_DAYS,
    min_team_matches: int = 10,
    min_train: int = MIN_TRAIN_MATCHES,
    workers: int = 1,
    fresh: bool = False,
    progress: ProgressFn | None = None,
) -> dict:
    """Fit every block of `seasons` for every xi, caching predictions in the DB.

    Returns {"runs": {xi: ModelRun id}, "failed": [(xi, season, block, error)],
             "skipped": [(season, block)], "blocks": total blocks}.
    Blocks already cached are not refitted (pass fresh=True to discard the cache first).
    """
    started = time.time()
    history = load_finished_matches(db, FAR_FUTURE)
    seasons_of = season_map(db)
    history["season"] = history["match_id"].map(seasons_of)

    runs = {xi: get_cache_run(db, cache_params(xi, seasons_back, block_days, min_team_matches, min_train)) for xi in xis}
    if fresh:
        for run in runs.values():
            clear_cache(db, run.id)
    done_ids = {xi: cached_match_ids(db, runs[xi].id) for xi in xis}

    tasks, skipped, total_blocks = [], [], 0
    cached_blocks = 0
    by_block_total: dict[tuple, int] = {}
    for season in seasons:
        season_df = history[history["season"] == season]
        for block in make_blocks(season_df, season, block_days):
            fixtures_df = season_df[season_df["match_id"].isin(block.match_ids)]
            fixtures = [(int(r.match_id), r.home_team, r.away_team) for r in fixtures_df.itertuples()]
            train = train_frame(history, block.start, seasons_back)
            for xi in xis:
                total_blocks += 1
                if train.empty or len(train) < min_train:
                    skipped.append((season, block.number))
                    continue
                if all(m in done_ids[xi] for m in block.match_ids):
                    cached_blocks += 1
                    continue
                key = (xi, season, block.number, block.n_blocks)
                by_block_total[(xi, season)] = by_block_total.get((xi, season), 0) + 1
                tasks.append({"key": key, "xi": xi, "train": train, "start": block.start,
                              "fixtures": fixtures, "min_team_matches": min_team_matches})

    failed: list[tuple] = []
    n_tasks = len(tasks)

    def finish(result: dict, done: int) -> None:
        xi, season, number, n_blocks = result["key"]
        if result["error"]:
            failed.append((xi, season, number, result["error"]))
        elif result["rows"]:
            db.execute(insert(Prediction), [
                {"match_id": m, "model_run_id": runs[xi].id, "exp_home_goals": eh, "exp_away_goals": ea,
                 "score_grid": g.tolist()} for m, eh, ea, g in result["rows"]
            ])
            db.commit()
        if progress:
            progress({"xi": xi, "season": season, "block": number, "n_blocks": n_blocks,
                      "done": done, "total": n_tasks, "elapsed": time.time() - started,
                      "error": result["error"]})

    if tasks and workers > 1:
        # one BLAS thread per worker: N workers x N threads would fight over the cores
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fit_block, t) for t in tasks]
            for done, fut in enumerate(as_completed(futures), 1):
                finish(fut.result(), done)
    else:
        for done, task in enumerate(tasks, 1):
            finish(fit_block(task), done)

    return {"runs": {xi: run.id for xi, run in runs.items()}, "failed": failed, "skipped": sorted(set(skipped)),
            "blocks": total_blocks, "fitted": n_tasks, "cached": cached_blocks}

