from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.controllers import news_controller
from app.core.database import get_db
from app.schemas.news import HeadlinesNewsOut, InjuriesNewsOut

router = APIRouter(prefix="/news", tags=["news"])


@router.get("/injuries", response_model=InjuriesNewsOut)
def injuries(db: Session = Depends(get_db)):
    """Injured, doubtful and suspended players of every current club (FPL snapshots). Context only."""
    return news_controller.injuries(db)


@router.get("/headlines", response_model=HeadlinesNewsOut)
def headlines(
    team_id: int | None = Query(default=None, description="only this club"),
    per_club: int = Query(default=news_controller.HEADLINES_PER_CLUB, ge=1, le=20),
    db: Session = Depends(get_db),
):
    """The latest Guardian articles per club, newest first (live blogs and match reports left out). Context only."""
    return news_controller.headlines(db, team_id, per_club)
