"""Daily injury/suspension snapshots from the FPL feed, and the current list per team."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.models import AppSetting, AvailabilitySnapshot, Player, Team
from app.services import fpl_api
from app.services.team_names import UnknownTeamError, canonical_name

UNAVAILABLE_STATUSES = ("i", "d", "s")  # injured, doubtful, suspended
STATUS_LABELS = {"i": "Injured", "d": "Doubtful", "s": "Suspended"}


@dataclass
class SnapshotReport:
    """What one snapshot run did."""

    players: int = 0
    new_players: int = 0
    moved_players: int = 0
    inserted: int = 0
    unchanged: int = 0
    aliases_added: list[str] = field(default_factory=list)
    unmapped_teams: list[str] = field(default_factory=list)


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def map_teams(db: Session, fpl_teams: list[dict[str, Any]], report: SnapshotReport) -> dict[int, int]:
    """FPL team id -> our Team.id. Records FPL's own spelling as an alias on the team."""
    mapping: dict[int, int] = {}
    for t in fpl_teams:
        try:
            team = db.scalar(select(Team).where(Team.name == canonical_name(t["name"])))
        except UnknownTeamError:
            team = None
        if team is None:
            report.unmapped_teams.append(t["name"])
            continue
        if t["name"] != team.name and t["name"] not in (team.aliases or []):
            team.aliases = [*(team.aliases or []), t["name"]]  # new list so the JSONB change is seen
            report.aliases_added.append(f"{t['name']} -> {team.name}")
        mapping[t["id"]] = team.id
    return mapping


def _latest(db: Session) -> dict[int, AvailabilitySnapshot]:
    """Each player's most recent snapshot."""
    rows = db.scalars(
        select(AvailabilitySnapshot)
        .distinct(AvailabilitySnapshot.player_id)
        .order_by(AvailabilitySnapshot.player_id, AvailabilitySnapshot.taken_at.desc(), AvailabilitySnapshot.id.desc())
    )
    return {r.player_id: r for r in rows}


def _key(status: str, this_round: int | None, next_round: int | None, news: str) -> tuple:
    return (status, this_round, next_round, news or "")


def take_snapshot(
    db: Session,
    bootstrap: dict[str, Any],
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> SnapshotReport:
    """Upsert players, then append a snapshot row for each whose availability changed.

    Players of a club we cannot map are skipped and reported. Flushes, never commits.
    """
    report = SnapshotReport()
    taken_at = now()
    teams = map_teams(db, bootstrap["teams"], report)
    players = {p.fpl_id: p for p in db.scalars(select(Player))}
    latest = _latest(db)

    for e in bootstrap["elements"]:
        team_id = teams.get(e["team"])
        if team_id is None:
            continue
        report.players += 1
        name = f"{e['first_name']} {e['second_name']}".strip()
        position = fpl_api.POSITIONS.get(e["element_type"], "UNK")
        player = players.get(e["id"])
        if player is None:
            player = Player(fpl_id=e["id"], name=name, team_id=team_id, position=position)
            db.add(player)
            db.flush()
            players[e["id"]] = player
            report.new_players += 1
        else:
            if player.team_id != team_id:
                report.moved_players += 1
            player.name, player.team_id, player.position = name, team_id, position

        key = _key(e["status"], e["chance_of_playing_this_round"], e["chance_of_playing_next_round"], e["news"])
        last = latest.get(player.id)
        if last is not None and _key(last.status, last.chance_this_round, last.chance_next_round, last.news) == key:
            report.unchanged += 1
            continue
        db.add(AvailabilitySnapshot(
            player_id=player.id, taken_at=taken_at, status=e["status"],
            chance_this_round=e["chance_of_playing_this_round"],
            chance_next_round=e["chance_of_playing_next_round"],
            news=e["news"] or "", news_added=_parse_time(e["news_added"]),
        ))
        report.inserted += 1
    db.flush()
    return report


SNAPSHOT_KEY = "fpl_snapshot_status"


def record_snapshot_result(db: Session, ok: bool, error: str | None = None, now: datetime | None = None) -> None:
    """Remember when the FPL feed was last read successfully and whether the latest attempt failed. Flushes."""
    now = (now or datetime.now(timezone.utc)).isoformat()
    row = db.get(AppSetting, SNAPSHOT_KEY)
    value = dict(row.value) if row else {}
    value.update({"last_attempt": now, "last_error": None if ok else error})
    if ok:
        value["last_success"] = now
    if row is None:
        db.add(AppSetting(key=SNAPSHOT_KEY, value=value))
    else:
        row.value = value
    db.flush()


def snapshot_status(db: Session) -> dict[str, Any]:
    """Did the latest FPL snapshot attempt work, and when did one last succeed (None if never recorded)."""
    row = db.get(AppSetting, SNAPSHOT_KEY)
    value = (row.value if row else {}) or {}
    error = value.get("last_error")
    return {"ok": error is None, "last_success": _parse_time(value.get("last_success")),
            "last_attempt": _parse_time(value.get("last_attempt")), "error": error}


def run_snapshot(db: Session, **fetch_kwargs: Any) -> SnapshotReport:
    """Fetch the feed (at most one request, cached an hour), take the snapshot and commit.

    The outcome is recorded either way: a failure is remembered (with the date of the last success) and re-raised.
    """
    try:
        report = take_snapshot(db, fpl_api.fetch_bootstrap(**fetch_kwargs))
    except fpl_api.FplApiError as exc:
        db.rollback()
        record_snapshot_result(db, False, str(exc))
        db.commit()
        raise
    record_snapshot_result(db, True)
    db.commit()
    return report


def team_availability(db: Session, team_id: int) -> tuple[Team, list[tuple[Player, AvailabilitySnapshot]]]:
    """Players of the team whose latest snapshot says injured, doubtful or suspended.

    Ordered by status (injured, doubtful, suspended) then name. Raises NotFoundError for an unknown team.
    """
    team = db.get(Team, team_id)
    if team is None:
        raise NotFoundError(f"team {team_id} not found")
    latest = _latest(db)
    players = db.scalars(select(Player).where(Player.team_id == team_id).order_by(Player.name))
    rows = [(p, latest[p.id]) for p in players if p.id in latest and latest[p.id].status in UNAVAILABLE_STATUSES]
    rows.sort(key=lambda r: (UNAVAILABLE_STATUSES.index(r[1].status), r[0].name))
    return team, rows
