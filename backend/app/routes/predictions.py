from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.controllers import prediction_controller as pc
from app.core.database import get_db
from app.routes.teams import SEASON_PATTERN
from app.schemas.prediction import (
    HistoryRowOut,
    LiveRecordOut,
    PredictionDetailOut,
    RefreshReportOut,
    UpcomingPredictionOut,
)

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("/refresh", response_model=RefreshReportOut)
def refresh(
    force: bool = Query(default=False, description="make a new run even if nothing changed"),
    db: Session = Depends(get_db),
):
    """Fit on all finished matches and store predictions for the next 14 days of fixtures."""
    return pc.refresh_predictions(db, force=force)


@router.get("/upcoming", response_model=list[UpcomingPredictionOut])
def upcoming(days: int = Query(default=14, ge=1, le=120), db: Session = Depends(get_db)):
    return pc.upcoming_predictions(db, days)


@router.get("/history", response_model=list[HistoryRowOut])
def history(season: str | None = Query(default=None, pattern=SEASON_PATTERN), db: Session = Depends(get_db)):
    return pc.prediction_history(db, season)


@router.get("/live-record", response_model=LiveRecordOut)
def live_record(db: Session = Depends(get_db)):
    return pc.live_record(db)


# declared last so that the fixed paths above are never read as a match id
@router.get("/{match_id}", response_model=PredictionDetailOut)
def detail(match_id: int, db: Session = Depends(get_db)):
    return pc.prediction_detail(db, match_id)
