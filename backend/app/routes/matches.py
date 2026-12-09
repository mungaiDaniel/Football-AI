from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.controllers import context_controller, match_controller
from app.core.database import get_db
from app.routes.teams import SEASON_PATTERN
from app.schemas.context import MatchContextOut
from app.schemas.match import MatchOut
from app.schemas.team import TableRow

router = APIRouter(tags=["matches"])


@router.get("/matches", response_model=list[MatchOut])
def matches(
    season: str | None = Query(default=None, pattern=SEASON_PATTERN),
    team: int | None = Query(default=None, description="team id"),
    limit: int = Query(default=500, ge=1, le=2000),
    db: Session = Depends(get_db),
):
    return match_controller.list_matches(db, season, team, limit)


@router.get("/table", response_model=list[TableRow])
def table(season: str = Query(pattern=SEASON_PATTERN), db: Session = Depends(get_db)):
    return match_controller.league_table(db, season)


@router.get("/matches/{match_id}/context", response_model=MatchContextOut)
def match_context(match_id: int, db: Session = Depends(get_db)):
    """Injured/doubtful/suspended players and latest headlines for both teams (context only)."""
    return context_controller.match_context(db, match_id)
