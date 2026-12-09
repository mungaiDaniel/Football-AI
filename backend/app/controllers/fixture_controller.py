"""Sync the current season's fixtures and results from football-data.org.

The CSV history is the richer source (shots, odds, ...), so a match that is already
finished in the database is never overwritten by the API. The API's job is to add
scheduled fixtures, keep their kick-off times current, and fill in a final score when
it arrives before the CSV does.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, aliased

from app.controllers import competition_controller
from app.controllers.ingest_controller import upsert_teams
from app.models import Match, Team
from app.schemas.fixture import FixtureOut, SyncReportOut
from app.services import footballdata_csv as fd_csv
from app.services.footballdata_api import FootballDataClient
from app.services.team_names import UnknownTeamError, canonical_name

API_SOURCE = "football-data.org"
UK_TZ = ZoneInfo("Europe/London")
_FINISHED_STATUSES = {"FINISHED", "AWARDED"}
_SKIPPED_STATUSES = {"CANCELLED"}


class UnmatchedTeamsError(Exception):
    """One or more API team names have no canonical mapping; nothing was written."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__(
            "Unmatched team names from football-data.org (add them to "
            f"app/services/team_names.py): {', '.join(names)}"
        )


@dataclass
class ApiMatch:
    external_id: int
    kickoff_utc: datetime
    home_team: str
    away_team: str
    status: str  # "scheduled" | "finished"
    home_goals: int | None = None
    away_goals: int | None = None
    ht_home_goals: int | None = None
    ht_away_goals: int | None = None
    referee: str | None = None
    home_crest: str | None = None  # image URLs exactly as football-data.org gives them
    away_crest: str | None = None

    @property
    def uk_date(self) -> date:
        return self.kickoff_utc.astimezone(UK_TZ).date()


@dataclass
class SyncReport:
    season: str
    fetched: int = 0
    inserted: int = 0
    scores_filled: int = 0
    rescheduled: int = 0
    linked: int = 0
    unchanged: int = 0
    crests_updated: int = 0
    skipped: list[str] = field(default_factory=list)

    def to_schema(self) -> SyncReportOut:
        return SyncReportOut(**self.__dict__)


def _score(block: dict[str, Any] | None, side: str) -> int | None:
    value = (block or {}).get(side)
    return int(value) if value is not None else None


def parse_api_matches(api_matches: list[dict[str, Any]]) -> tuple[list[ApiMatch], list[str]]:
    """Convert API match objects to ApiMatch, mapping team names to canonical names.

    Raises UnmatchedTeamsError listing every unknown team name (before any DB write).
    Matches that cannot be used (cancelled, team not yet decided) are returned as
    skip messages.
    """
    unmatched: set[str] = set()
    parsed: list[ApiMatch] = []
    skipped: list[str] = []

    for raw in api_matches:
        home_raw = (raw.get("homeTeam") or {}).get("name")
        away_raw = (raw.get("awayTeam") or {}).get("name")
        label = f"match {raw.get('id')}"
        if not home_raw or not away_raw:
            skipped.append(f"{label}: team not decided")
            continue

        names: list[str] = []
        for name in (home_raw, away_raw):
            try:
                names.append(canonical_name(name))
            except UnknownTeamError:
                unmatched.add(name)
        if len(names) < 2:
            continue

        api_status = raw.get("status")
        if api_status in _SKIPPED_STATUSES:
            skipped.append(f"{label}: {names[0]} v {names[1]} is {api_status}")
            continue

        score = raw.get("score") or {}
        full, half = score.get("fullTime"), score.get("halfTime")
        finished = (
            api_status in _FINISHED_STATUSES
            and _score(full, "home") is not None
            and _score(full, "away") is not None
        )
        referees = raw.get("referees") or []
        referee = next((r.get("name") for r in referees if r.get("type") == "REFEREE"), None)

        parsed.append(
            ApiMatch(
                external_id=int(raw["id"]),
                kickoff_utc=datetime.fromisoformat(raw["utcDate"].replace("Z", "+00:00")),
                home_team=names[0],
                away_team=names[1],
                status="finished" if finished else "scheduled",
                home_goals=_score(full, "home") if finished else None,
                away_goals=_score(full, "away") if finished else None,
                ht_home_goals=_score(half, "home") if finished else None,
                ht_away_goals=_score(half, "away") if finished else None,
                referee=referee,
                home_crest=(raw["homeTeam"].get("crest") or None),
                away_crest=(raw["awayTeam"].get("crest") or None),
            )
        )

    if unmatched:
        raise UnmatchedTeamsError(sorted(unmatched))
    return parsed, skipped


def _save_crests(db: Session, parsed: list[ApiMatch]) -> int:
    """Store each team's crest URL from the API; returns how many teams changed.

    A match without a crest never clears a URL we already have.
    """
    crests: dict[str, str] = {}
    for p in parsed:
        if p.home_crest:
            crests[p.home_team] = p.home_crest
        if p.away_crest:
            crests[p.away_team] = p.away_crest
    changed = 0
    for team in db.scalars(select(Team).where(Team.name.in_(crests))):
        if team.crest_url != crests[team.name]:
            team.crest_url = crests[team.name]
            changed += 1
    return changed


def apply_matches(db: Session, season: str, parsed: list[ApiMatch]) -> SyncReport:
    """Upsert parsed API matches into one season. Flushes; the caller commits."""
    report = SyncReport(season=season, fetched=len(parsed))
    if not parsed:
        return report

    team_ids = upsert_teams(db, {m.home_team for m in parsed} | {m.away_team for m in parsed})
    report.crests_updated = _save_crests(db, parsed)
    existing = {
        (m.home_team_id, m.away_team_id): m
        for m in db.scalars(select(Match).where(Match.season == season))
    }

    for p in parsed:
        key = (team_ids[p.home_team], team_ids[p.away_team])
        match = existing.get(key)

        if match is None:
            db.add(
                Match(
                    season=season,
                    date=p.uk_date,
                    kickoff_utc=p.kickoff_utc,
                    home_team_id=key[0],
                    away_team_id=key[1],
                    status=p.status,
                    home_goals=p.home_goals,
                    away_goals=p.away_goals,
                    ht_home_goals=p.ht_home_goals,
                    ht_away_goals=p.ht_away_goals,
                    referee=p.referee,
                    external_id=p.external_id,
                    source=API_SOURCE,
                )
            )
            report.inserted += 1
            continue

        linked = match.external_id != p.external_id
        match.external_id = p.external_id

        if match.status == "finished":
            # CSV (or an earlier sync) already has the result; never overwrite it.
            if match.kickoff_utc is None:
                match.kickoff_utc = p.kickoff_utc
            report.linked += linked
            report.unchanged += not linked
        elif p.status == "finished":
            match.status = "finished"
            match.home_goals, match.away_goals = p.home_goals, p.away_goals
            match.ht_home_goals, match.ht_away_goals = p.ht_home_goals, p.ht_away_goals
            match.kickoff_utc, match.date = p.kickoff_utc, p.uk_date
            match.referee = match.referee or p.referee
            match.source = API_SOURCE
            report.scores_filled += 1
        elif match.kickoff_utc != p.kickoff_utc or match.date != p.uk_date:
            match.kickoff_utc, match.date = p.kickoff_utc, p.uk_date
            report.rescheduled += 1
        else:
            report.linked += linked
            report.unchanged += not linked

    db.flush()
    return report


def sync_current_season(
    db: Session,
    client: FootballDataClient,
    *,
    refresh: bool = False,
    today: date | None = None,
) -> SyncReport:
    """Fetch the current season from the API and upsert it; commits on success."""
    start_year = fd_csv.current_season_start(today)
    season = fd_csv.season_label(start_year)
    data = client.get_season(start_year, refresh=refresh)
    parsed, skipped = parse_api_matches(list(data.get("matches", [])))
    report = apply_matches(db, season, parsed)
    report.skipped = skipped
    competition_controller.save_competition(db, data.get("competition"))
    db.commit()
    return report


def backfill_crests(
    db: Session, client: FootballDataClient, start_years: list[int], *, refresh: bool = False
) -> dict[str, int]:
    """Fill in missing team crests from earlier seasons' API responses; commits.

    Only teams whose crest_url is still null are touched, so current crests are never
    replaced. Teams the API names but we cannot map are counted and skipped. Matches are
    not written. Returns counts: seasons, filled, unmapped_names.
    """
    filled = 0
    unmapped: set[str] = set()
    for year in sorted(start_years, reverse=True):  # newest season's crest wins
        data = client.get_season(year, refresh=refresh)
        crests: dict[str, str] = {}
        for raw in data.get("matches", []):
            for side in ("homeTeam", "awayTeam"):
                team = raw.get(side) or {}
                if not team.get("name") or not team.get("crest"):
                    continue
                try:
                    crests.setdefault(canonical_name(team["name"]), team["crest"])
                except UnknownTeamError:
                    unmapped.add(team["name"])
        for team in db.scalars(select(Team).where(Team.name.in_(crests), Team.crest_url.is_(None))):
            team.crest_url = crests[team.name]
            filled += 1
        db.flush()
    db.commit()
    return {"seasons": len(start_years), "filled": filled, "unmapped_names": len(unmapped)}


def upcoming_fixtures(
    db: Session, days: int = 14, now: datetime | None = None
) -> list[FixtureOut]:
    """Scheduled matches kicking off from now until `days` days ahead, soonest first."""
    now = now or datetime.now(timezone.utc)
    end = now + timedelta(days=days)
    home, away = aliased(Team), aliased(Team)
    stmt = (
        select(Match, home, away)
        .join(home, Match.home_team_id == home.id)
        .join(away, Match.away_team_id == away.id)
        .where(
            Match.status == "scheduled",
            or_(
                Match.kickoff_utc.between(now, end),
                # no kick-off time known: fall back to the (UK) calendar date
                and_(
                    Match.kickoff_utc.is_(None),
                    Match.date.between(now.astimezone(UK_TZ).date(), end.astimezone(UK_TZ).date()),
                ),
            ),
        )
        .order_by(Match.kickoff_utc.asc().nulls_last(), Match.date.asc(), Match.id.asc())
    )
    return [
        FixtureOut(
            id=m.id,
            season=m.season,
            date=m.date,
            kickoff_utc=m.kickoff_utc,
            home_team_id=m.home_team_id,
            home_team=h.name,
            home_short_name=h.short_name,
            home_crest_url=h.crest_url,
            away_team_id=m.away_team_id,
            away_team=a.name,
            away_short_name=a.short_name,
            away_crest_url=a.crest_url,
        )
        for m, h, a in db.execute(stmt)
    ]
