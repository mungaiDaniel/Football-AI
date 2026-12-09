"""Champions League / Europa League matches from football-data.org, for rest-day features.

The free plan covers the Champions League only for recent seasons and not the Europa League
at all; a season or competition the plan refuses is reported as a gap, never guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.services.footballdata_api import FootballDataClient, PlanRestrictedError
from app.services.team_names import UnknownTeamError, canonical_name

COMPETITIONS = ("CL", "EL")


@dataclass
class EuroSeasonResult:
    competition: str
    season_start: int
    status: str  # "ok" | "restricted"
    fixtures: list[dict] = field(default_factory=list)


def season_label(start_year: int) -> str:
    return f"{start_year}-{start_year + 1}"


def parse_match(raw: dict[str, Any], competition: str, season_start: int) -> dict | None:
    """One football-data.org match as an EuroFixture row, or None unless a PL club plays in it."""
    names = (raw["homeTeam"].get("name") or "", raw["awayTeam"].get("name") or "")
    canon: list[str | None] = []
    for name in names:
        try:
            canon.append(canonical_name(name))
        except UnknownTeamError:
            canon.append(None)  # non-PL club
    if canon[0] is None and canon[1] is None:
        return None
    return {
        "competition": competition,
        "external_id": int(raw["id"]),
        "season": season_label(season_start),
        "utc_date": datetime.fromisoformat(raw["utcDate"].replace("Z", "+00:00")),
        "home_name": names[0],
        "away_name": names[1],
        "home_canonical": canon[0],
        "away_canonical": canon[1],
        "status": raw.get("status", ""),
    }


def fetch_season(client: FootballDataClient, competition: str, season_start: int) -> EuroSeasonResult:
    """All matches of a PL club in one competition-season, or a 'restricted' result."""
    try:
        raw = client.get_competition_matches(competition, season_start)
    except PlanRestrictedError:
        return EuroSeasonResult(competition, season_start, "restricted")
    parsed = (parse_match(m, competition, season_start) for m in raw)
    return EuroSeasonResult(competition, season_start, "ok", [p for p in parsed if p])
