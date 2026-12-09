"""Load the extra feature data (xG, European fixtures, weather) into the database.

Each loader is idempotent (upserts on the natural key) and flushes but never commits; the
caller owns the transaction. A source that cannot be reached is reported, not hidden: the
returned report says what is missing so the experiments can leave that feature out.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta

import httpx
import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, aliased

from app.models import EuroFixture, Match, MatchWeather, MatchXG, Team
from app.services import european_matches as euro
from app.services import understat_xg as ux
from app.services import weather as wx
from app.services.footballdata_api import FootballDataClient
from app.services.stadiums import stadium

log = logging.getLogger(__name__)

FIRST_FEATURE_SEASON = "2014-2015"  # xG and weather are loaded from this season on


def _seasons(db: Session, first: str = FIRST_FEATURE_SEASON) -> list[str]:
    return sorted(db.scalars(select(Match.season).where(Match.season >= first).distinct()))


def _match_names(db: Session) -> pd.DataFrame:
    home, away = aliased(Team), aliased(Team)
    rows = db.execute(
        select(Match.id, Match.season, home.name, away.name)
        .join(home, Match.home_team_id == home.id).join(away, Match.away_team_id == away.id)
    ).all()
    return pd.DataFrame(rows, columns=["match_id", "season", "home_team", "away_team"])


# ---------------------------------------------------------------------- Understat xG


@dataclass
class XGReport:
    loaded: dict[str, int] = field(default_factory=dict)  # season -> rows stored
    failed: dict[str, str] = field(default_factory=dict)  # season -> reason
    unmapped_teams: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)


def ingest_xg(
    db: Session, *, fetch: ux.Fetcher = ux.default_fetch, directory=None, seasons: list[str] | None = None
) -> XGReport:
    """Store Understat xG for every season from 2014/15 (or just `seasons`), linked to our matches."""
    report = XGReport()
    names = _match_names(db)
    all_seasons = _seasons(db)
    current = all_seasons[-1] if all_seasons else None
    seasons = seasons or all_seasons
    for season in seasons:
        try:
            frame = ux.load_season(season, fetch=fetch, directory=directory, current_season=current)
        except ux.UnderstatUnavailableError as exc:
            report.failed[season] = str(exc)
            continue
        link = ux.link_to_matches(frame, names, season)
        report.unmapped_teams += link.unmapped_teams
        report.unmatched += link.unmatched
        if link.rows:
            stmt = insert(MatchXG).values([{**r, "source": "understat"} for r in link.rows])
            stmt = stmt.on_conflict_do_update(
                index_elements=[MatchXG.match_id],
                set_={"home_xg": stmt.excluded.home_xg, "away_xg": stmt.excluded.away_xg,
                      "understat_id": stmt.excluded.understat_id},
            )
            db.execute(stmt)
        report.loaded[season] = len(link.rows)
    db.flush()
    return report


# ---------------------------------------------------------------------- European fixtures


@dataclass
class EuroReport:
    loaded: dict[tuple[str, str], int] = field(default_factory=dict)  # (competition, season) -> fixtures
    restricted: list[tuple[str, str]] = field(default_factory=list)  # not in the API plan
    failed: dict[tuple[str, str], str] = field(default_factory=dict)


def ingest_european(db: Session, client: FootballDataClient | None = None) -> EuroReport:
    """Store CL/EL matches of PL clubs for every season from 2014/15 the API plan allows."""
    client = client or FootballDataClient()
    report = EuroReport()
    team_ids = {name: tid for name, tid in db.execute(select(Team.name, Team.id))}
    last_start = int(_seasons(db)[-1][:4]) if _seasons(db) else 2014
    for competition in euro.COMPETITIONS:
        for start in range(2014, last_start + 1):
            label = euro.season_label(start)
            try:
                result = euro.fetch_season(client, competition, start)
            except Exception as exc:  # network, rate limit, bad key: report and carry on
                report.failed[(competition, label)] = f"{type(exc).__name__}: {exc}"
                continue
            if result.status == "restricted":
                report.restricted.append((competition, label))
                continue
            rows = [{
                "competition": f["competition"], "external_id": f["external_id"], "season": f["season"],
                "utc_date": f["utc_date"], "home_name": f["home_name"], "away_name": f["away_name"],
                "home_team_id": team_ids.get(f["home_canonical"]) if f["home_canonical"] else None,
                "away_team_id": team_ids.get(f["away_canonical"]) if f["away_canonical"] else None,
                "status": f["status"],
            } for f in result.fixtures]
            if rows:
                stmt = insert(EuroFixture).values(rows)
                stmt = stmt.on_conflict_do_update(
                    constraint="uq_euro_competition_external",
                    set_={"utc_date": stmt.excluded.utc_date, "status": stmt.excluded.status,
                          "home_team_id": stmt.excluded.home_team_id, "away_team_id": stmt.excluded.away_team_id},
                )
                db.execute(stmt)
            report.loaded[(competition, label)] = len(rows)
    db.flush()
    return report


# ---------------------------------------------------------------------- weather


@dataclass
class WeatherReport:
    stored: int = 0
    already: int = 0
    kickoff_assumed: int = 0
    no_stadium: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    missing_hours: int = 0


def ingest_weather(
    db: Session,
    *,
    fetch: Callable[..., dict] = wx.fetch_hourly,
    client: httpx.Client | None = None,
    directory=None,
    seasons: list[str] | None = None,
) -> WeatherReport:
    """Store kick-off weather for finished matches from 2014/15 (or just `seasons`) that have none yet."""
    report = WeatherReport()
    have = set(db.scalars(select(MatchWeather.match_id)))
    home = aliased(Team)
    rows = db.execute(
        select(Match.id, Match.season, Match.date, Match.kickoff_utc, home.name)
        .join(home, Match.home_team_id == home.id)
        .where(Match.status == "finished", Match.season >= FIRST_FEATURE_SEASON)
        .order_by(Match.date)
    ).all()
    if seasons is not None:
        rows = [r for r in rows if r[1] in seasons]
    groups: dict[tuple[str, str], list] = {}
    for match_id, season, day, kickoff, club in rows:
        if match_id in have:
            report.already += 1
            continue
        groups.setdefault((club, season), []).append((match_id, day, kickoff))

    for (club, season), items in groups.items():
        spot = stadium(club)
        if spot is None:
            if club not in report.no_stadium:
                report.no_stadium.append(club)
            continue
        start = min(d for _, d, _ in items) - timedelta(days=1)
        end = max(d for _, d, _ in items) + timedelta(days=1)
        try:
            hourly = fetch(spot[0], spot[1], start, end, client=client, directory=directory)
        except wx.WeatherError as exc:
            report.failed.append(f"{club} {season}: {exc}")
            continue
        out = []
        for match_id, day, kickoff in items:
            instant, assumed = wx.kickoff_instant(day, kickoff)
            w = wx.weather_at(hourly, instant)
            if w is None:
                report.missing_hours += 1
                continue
            out.append({"match_id": match_id, "temperature_c": w.temperature_c, "rain_mm": w.rain_mm,
                        "wind_kmh": w.wind_kmh, "kickoff_assumed": assumed, "source": "open-meteo"})
            report.kickoff_assumed += assumed
        if out:
            stmt = insert(MatchWeather).values(out)
            stmt = stmt.on_conflict_do_nothing(index_elements=[MatchWeather.match_id])
            db.execute(stmt)
            report.stored += len(out)
    db.flush()
    return report
