"""Expected goals per Premier League match from Understat, through penaltyblog's scraper.

Each season is fetched once and cached as data/raw/understat/<season>.csv (finished seasons
are never fetched again; the current season is refreshed after CACHE_HOURS). Understat team
names are mapped to our canonical names with services/team_names.py, and each row is linked
to our Match by (season, home team, away team), which is unique.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.core.config import settings
from app.services.team_names import UnknownTeamError, canonical_name

log = logging.getLogger(__name__)

COMPETITION = "ENG Premier League"
FIRST_SEASON_START = 2014  # Understat has xG from 2014/15
CACHE_HOURS = 12
COLUMNS = ["understat_id", "datetime", "team_home", "team_away", "goals_home", "goals_away", "xg_home", "xg_away"]

Fetcher = Callable[[str], pd.DataFrame]


class UnderstatUnavailableError(RuntimeError):
    """Understat could not be read (site down, blocked, or its format changed)."""


def cache_dir() -> Path:
    return settings.DATA_DIR / "raw" / "understat"


def default_fetch(season: str) -> pd.DataFrame:
    """One season's finished matches with xG, via penaltyblog.scrapers.Understat."""
    from penaltyblog.scrapers import Understat  # imported here so tests need not load the scraper

    try:
        return Understat(COMPETITION, season).get_fixtures()
    except Exception as exc:  # the scraper raises JSONDecodeError/HTTPError/ValueError for a bad page
        raise UnderstatUnavailableError(
            f"Understat did not return data for {season} ({type(exc).__name__}: {exc}). "
            "Its site may be down; try again later."
        ) from exc


def season_label(start_year: int) -> str:
    return f"{start_year}-{start_year + 1}"


def load_season(
    season: str,
    *,
    fetch: Fetcher = default_fetch,
    directory: Path | None = None,
    current_season: str | None = None,
    now: Callable[[], float] = time.time,
) -> pd.DataFrame:
    """The cached xG frame for a season, fetching and caching it when needed."""
    path = (directory or cache_dir()) / f"{season}.csv"
    if path.exists():
        fresh = season != current_season or (now() - path.stat().st_mtime) < CACHE_HOURS * 3600
        if fresh:
            return pd.read_csv(path, dtype={"understat_id": str}, parse_dates=["datetime"])
    frame = fetch(season)
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise UnderstatUnavailableError(f"Understat data for {season} lacks columns {missing}")
    frame = frame[COLUMNS].reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


@dataclass
class XGLinkReport:
    rows: list[dict] = field(default_factory=list)  # {match_id, home_xg, away_xg, understat_id}
    unmapped_teams: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)  # Understat rows with no Match of ours


def link_to_matches(frame: pd.DataFrame, matches: pd.DataFrame, season: str) -> XGLinkReport:
    """Attach our match ids to an Understat season frame.

    `matches` needs columns match_id, season, home_team, away_team (canonical names).
    """
    report = XGLinkReport()
    ours = matches[matches["season"] == season]
    index = {(r.home_team, r.away_team): int(r.match_id) for r in ours.itertuples()}
    for row in frame.itertuples():
        try:
            home, away = canonical_name(row.team_home), canonical_name(row.team_away)
        except UnknownTeamError as exc:
            report.unmapped_teams.append(str(exc))
            continue
        match_id = index.get((home, away))
        if match_id is None:
            report.unmatched.append(f"{season} {home} v {away}")
            continue
        report.rows.append({
            "match_id": match_id,
            "home_xg": float(row.xg_home),
            "away_xg": float(row.xg_away),
            "understat_id": str(row.understat_id),
        })
    return report
