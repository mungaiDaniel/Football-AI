"""The News page: injuries and suspensions per club, and the latest headlines per club.

Both are shown "for context" only: the news feature group was tested in the backtest and is not
used by the model. Injuries come from the FPL snapshots (Step 13a), headlines from the cached
Guardian articles (live fetch in scripts/refresh.py).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.controllers import availability_controller as ac
from app.core.config import settings
from app.core.errors import NotFoundError
from app.models import AvailabilitySnapshot, Match, Player, Team
from app.services import guardian_api

HIGHLIGHT_HOURS = 48
HEADLINES_PER_CLUB = 6


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def current_clubs(db: Session) -> list[Team]:
    """The clubs that play in the newest season we hold, by name."""
    season = db.scalar(select(Match.season).order_by(Match.season.desc()).limit(1))
    if season is None:
        return []
    ids = set(db.scalars(select(Match.home_team_id).where(Match.season == season)))
    ids |= set(db.scalars(select(Match.away_team_id).where(Match.season == season)))
    return list(db.scalars(select(Team).where(Team.id.in_(ids)).order_by(Team.name)))


def current_club_names(db: Session) -> list[str]:
    return [t.name for t in current_clubs(db)]


def _histories(db: Session, player_ids: list[int]) -> dict[int, list[AvailabilitySnapshot]]:
    """Every snapshot of these players, oldest first."""
    out: dict[int, list[AvailabilitySnapshot]] = {}
    if not player_ids:
        return out
    stmt = (select(AvailabilitySnapshot).where(AvailabilitySnapshot.player_id.in_(player_ids))
            .order_by(AvailabilitySnapshot.player_id, AvailabilitySnapshot.taken_at, AvailabilitySnapshot.id))
    for row in db.scalars(stmt):
        out.setdefault(row.player_id, []).append(row)
    return out


def status_changed_at(history: list[AvailabilitySnapshot]) -> datetime | None:
    """When the player entered his current status, or None if he has had it since our first snapshot.

    The first snapshot of a player is the baseline of our tracking, not a change.
    """
    current = history[-1].status
    start = len(history) - 1
    while start > 0 and history[start - 1].status == current:
        start -= 1
    return None if start == 0 else _utc(history[start].taken_at)


def injuries(db: Session, now: datetime | None = None) -> dict[str, Any]:
    """Every current club with its injured, doubtful and suspended players (latest snapshot per player)."""
    now = _utc(now or datetime.now(timezone.utc))
    clubs = current_clubs(db)
    latest = ac._latest(db)
    players_by_team: dict[int, list[Player]] = {}
    for p in db.scalars(select(Player).where(Player.team_id.in_([c.id for c in clubs])).order_by(Player.name)):
        if p.id in latest and latest[p.id].status in ac.UNAVAILABLE_STATUSES:
            players_by_team.setdefault(p.team_id, []).append(p)
    histories = _histories(db, [p.id for ps in players_by_team.values() for p in ps])
    cutoff = now - timedelta(hours=HIGHLIGHT_HOURS)

    out_clubs, newest = [], None
    for club in clubs:
        rows = []
        for p in sorted(players_by_team.get(club.id, []), key=lambda p: (ac.UNAVAILABLE_STATUSES.index(latest[p.id].status), p.name)):
            s = latest[p.id]
            changed = status_changed_at(histories[p.id])
            rows.append({
                "player_id": p.id, "name": p.name, "position": p.position, "status": s.status,
                "status_label": ac.STATUS_LABELS[s.status], "chance_this_round": s.chance_this_round,
                "chance_next_round": s.chance_next_round, "news": s.news, "news_added": _utc(s.news_added),
                "last_change_at": _utc(s.taken_at), "status_changed_at": changed,
                "recently_changed": changed is not None and changed >= cutoff,
            })
            newest = max(newest, _utc(s.taken_at)) if newest else _utc(s.taken_at)
        out_clubs.append({"team_id": club.id, "team": club.name, "short_name": club.short_name,
                          "crest_url": club.crest_url, "players": rows})
    status = ac.snapshot_status(db)
    status = {**status, "last_success": _utc(status["last_success"]), "last_attempt": _utc(status["last_attempt"])}
    return {"as_of": newest, "highlight_hours": HIGHLIGHT_HOURS, "clubs": out_clubs, "snapshot": status}


def _latest_fetch(directory: Path | None = None) -> datetime | None:
    """When the live cache was last written (newest live page across clubs)."""
    root = directory or settings.DATA_DIR / "raw" / "guardian"
    times = [p.stat().st_mtime for p in root.glob(f"*/{guardian_api.LIVE_LABEL}/page-*.json")] if root.exists() else []
    return datetime.fromtimestamp(max(times), tz=timezone.utc) if times else None


def headlines(
    db: Session, team_id: int | None = None, per_club: int = HEADLINES_PER_CLUB,
    latest: Callable[[str, int], list[dict[str, Any]]] = guardian_api.latest_articles,
    fetched: Callable[[], datetime | None] = _latest_fetch,
) -> dict[str, Any]:
    """The newest cached articles of each current club (or just one), merged and sorted newest first."""
    clubs = current_clubs(db)
    if team_id is not None:
        clubs = [c for c in clubs if c.id == team_id]
        if not clubs:
            raise NotFoundError(f"team {team_id} is not a current club")
    articles = []
    for club in clubs:
        tag = guardian_api.TAGS.get(club.name)
        for a in (latest(tag, per_club) if tag else []):
            articles.append({"team_id": club.id, "team": club.name, "short_name": club.short_name,
                             "crest_url": club.crest_url, "title": a["title"], "url": a["url"],
                             "published": _utc(a["published"])})
    articles.sort(key=lambda a: a["published"], reverse=True)
    return {"latest_fetch": fetched(), "articles": articles}
