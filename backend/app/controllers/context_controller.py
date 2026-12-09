"""Context for the match page: who is injured, doubtful or suspended, and the latest headlines.

Both are shown "for context" only. They come from the FPL snapshots (Step 13a) and the cached
Guardian articles (Step 13b), as of now, and no prediction depends on them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sqlalchemy.orm import Session

from app.controllers import availability_controller as ac
from app.core.errors import NotFoundError
from app.models import Match
from app.services import guardian_api

HEADLINES = 3


def _utc(value):
    from datetime import timezone

    return value.astimezone(timezone.utc) if value else None


def team_context(
    db: Session, team_id: int, latest: Callable[[str, int], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Unavailable players and the newest headlines for one team (plain dict for the schema)."""
    team, rows = ac.team_availability(db, team_id)
    tag = guardian_api.TAGS.get(team.name)
    headlines = latest(tag, HEADLINES) if tag else []
    players = [
        {
            "player_id": p.id, "name": p.name, "position": p.position, "status": s.status,
            "status_label": ac.STATUS_LABELS[s.status], "chance_this_round": s.chance_this_round,
            "chance_next_round": s.chance_next_round, "news": s.news, "news_added": _utc(s.news_added),
            "taken_at": _utc(s.taken_at),
        }
        for p, s in rows
    ]
    return {
        "team_id": team.id, "team": team.name, "unavailable": players,
        "availability_as_of": _utc(max((s.taken_at for _, s in rows), default=None)),
        "headlines": [{**h, "published": _utc(h["published"])} for h in headlines],
    }


def match_context(
    db: Session, match_id: int, latest: Callable[[str, int], list[dict[str, Any]]] = guardian_api.latest_articles,
) -> dict[str, Any]:
    """Context for both teams of a match. Raises NotFoundError for an unknown match."""
    match = db.get(Match, match_id)
    if match is None:
        raise NotFoundError(f"match {match_id} not found")
    home = team_context(db, match.home_team_id, latest)
    away = team_context(db, match.away_team_id, latest)
    return {"match_id": match.id, "home": home, "away": away,
            "headlines_available": bool(home["headlines"] or away["headlines"])}
