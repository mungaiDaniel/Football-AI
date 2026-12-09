from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.controllers import availability_controller, team_controller
from app.core.database import get_db
from app.schemas.availability import PlayerAvailabilityOut, TeamAvailabilityOut
from app.schemas.team import TeamOut

router = APIRouter(tags=["teams"])

SEASON_PATTERN = r"^\d{4}-\d{4}$"


def _utc(value: datetime | None) -> datetime | None:
    """The database returns times in its session zone; the API always speaks UTC."""
    return value.astimezone(timezone.utc) if value else None


@router.get("/teams", response_model=list[TeamOut])
def teams(season: str = Query(pattern=SEASON_PATTERN), db: Session = Depends(get_db)):
    return team_controller.list_teams(db, season)


@router.get("/teams/{team_id}/availability", response_model=TeamAvailabilityOut)
def team_availability(team_id: int, db: Session = Depends(get_db)):
    """Players currently listed as injured, doubtful or suspended (FPL data, snapshot-based)."""
    team, rows = availability_controller.team_availability(db, team_id)
    players = [
        PlayerAvailabilityOut(
            player_id=p.id, name=p.name, position=p.position, status=s.status,
            status_label=availability_controller.STATUS_LABELS[s.status],
            chance_this_round=s.chance_this_round, chance_next_round=s.chance_next_round,
            news=s.news, news_added=_utc(s.news_added), taken_at=_utc(s.taken_at),
        )
        for p, s in rows
    ]
    return TeamAvailabilityOut(
        team_id=team.id, team=team.name, as_of=_utc(max((s.taken_at for _, s in rows), default=None)), players=players
    )
