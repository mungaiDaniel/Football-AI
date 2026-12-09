"""Seasons and the teams that played in them."""

from sqlalchemy import select, union
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.models import Match, Team


def list_seasons(db: Session) -> list[str]:
    """All seasons that have matches, newest first."""
    return list(db.scalars(select(Match.season).distinct().order_by(Match.season.desc())))


def require_season(db: Session, season: str) -> None:
    """Raise NotFoundError unless the season has at least one match."""
    if db.scalar(select(Match.id).where(Match.season == season).limit(1)) is None:
        raise NotFoundError(f"season {season} not found")


def list_teams(db: Session, season: str) -> list[Team]:
    """Teams that played at least one match in the season, ordered by name."""
    require_season(db, season)
    team_ids = union(
        select(Match.home_team_id).where(Match.season == season),
        select(Match.away_team_id).where(Match.season == season),
    )
    return list(db.scalars(select(Team).where(Team.id.in_(team_ids)).order_by(Team.name)))
