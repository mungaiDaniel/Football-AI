from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from sqlalchemy.orm import Session

from app.controllers import backtest_controller as bc
from app.core.database import get_db
from app.schemas.backtest import (
    BacktestLatestOut,
    BacktestRunOut,
    BacktestRunRequest,
    BacktestStartedOut,
)

router = APIRouter(prefix="/backtests", tags=["backtests"])

WORKERS = 4


@router.post("/run", response_model=BacktestStartedOut, status_code=status.HTTP_202_ACCEPTED)
def run(body: BacktestRunRequest, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Start a backtest in the background; poll GET /backtests/latest for progress."""
    if body.mode == "holdout" and body.seasons is None and (used := bc.holdout_used(db)):
        raise bc.BacktestError(f"the hold-out was already scored (run {used.id})")
    bc.start_job()
    background.add_task(bc.run_job, body.mode, body.xi, body.seasons, WORKERS)
    return BacktestStartedOut(status="started", message=f"{body.mode} backtest started")


@router.get("/latest", response_model=BacktestLatestOut)
def latest(
    kind: str | None = Query(default=None, pattern="^(tuning|holdout|custom)$"),
    db: Session = Depends(get_db),
):
    """The most recent stored backtest result, plus the state of any running job."""
    job = bc.job_status()
    run = bc.latest_run(db, kind)
    return BacktestLatestOut(
        running=job["running"],
        progress=job["progress"],
        error=job["error"],
        run=None if run is None else BacktestRunOut(
            id=run.id,
            kind=run.params_json.get("kind", "custom"),
            created_at=run.created_at,
            trained_up_to=run.trained_up_to,
            params={k: v for k, v in run.params_json.items() if k != "kind"},
            metrics=run.metrics_json,
        ),
    )
