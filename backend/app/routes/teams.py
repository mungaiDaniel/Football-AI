from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.controllers import team_controller
from app.core.database import get_db
from app.schemas.team import TeamOut

router = APIRouter(tags=["teams"])

SEASON_PATTERN = r"^\d{4}-\d{4}$"


@router.get("/teams", response_model=list[TeamOut])
def teams(season: str = Query(pattern=SEASON_PATTERN), db: Session = Depends(get_db)):
    return team_controller.list_teams(db, season)
