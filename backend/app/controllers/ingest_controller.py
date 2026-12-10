"""Idempotent loading of parsed football-data matches and odds into the database.

Every write is an upsert keyed on the table's natural key, so re-running an ingest
updates rows in place and never creates duplicates. Functions flush but never commit;
the caller owns the transaction.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import Match, Odds, Team
from app.services import team_names
from app.services import footballdata_csv as fd_csv
from app.services.footballdata_csv import ParsedMatch, SkippedRow

_ODDS_CHUNK = 2000


@dataclass
class SeasonReport:
    """What one season's load did."""

    season: str
    matches: int = 0
    odds_by_key: Counter = field(default_factory=Counter)  # (market, timing) -> rows
    skipped: list[SkippedRow] = field(default_factory=list)


def upsert_teams(db: Session, names: set[str]) -> dict[str, int]:
    """Insert missing teams (and refresh short name/aliases); return canonical name -> id."""
    if names:
        rows = [
            {
                "name": n,
                "short_name": team_names.short_name(n),
                "aliases": team_names.aliases(n),
            }
            for n in sorted(names)
        ]
        stmt = insert(Team).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Team.name],
            set_={"short_name": stmt.excluded.short_name, "aliases": stmt.excluded.aliases},
        )
        db.execute(stmt)
    result = db.execute(select(Team.name, Team.id).where(Team.name.in_(names)))
    return {name: team_id for name, team_id in result}


def upsert_matches(
    db: Session, matches: list[ParsedMatch], team_ids: dict[str, int]
) -> dict[tuple[str, str, str], int]:
    """Upsert matches on (season, home, away); return (season, home, away) -> match id."""
    if not matches:
        return {}
    rows = [
        {
            "season": m.season,
            "date": m.date,
            "kickoff_utc": m.kickoff_utc,
            "home_team_id": team_ids[m.home_team],
            "away_team_id": team_ids[m.away_team],
            "status": m.status,
            "referee": m.referee,
            "source": m.source,
            **m.stats,
        }
        for m in matches
    ]
    stmt = insert(Match).values(rows)
    update_cols = {
        c: getattr(stmt.excluded, c)
        for c in rows[0]
        if c not in ("season", "home_team_id", "away_team_id")
    }
    stmt = stmt.on_conflict_do_update(constraint="uq_match_season_teams", set_=update_cols)
    stmt = stmt.returning(Match.id, Match.season, Match.home_team_id, Match.away_team_id)

    names_by_id = {v: k for k, v in team_ids.items()}
    return {
        (season, names_by_id[home_id], names_by_id[away_id]): match_id
        for match_id, season, home_id, away_id in db.execute(stmt)
    }


def upsert_odds(
    db: Session, matches: list[ParsedMatch], match_ids: dict[tuple[str, str, str], int]
) -> Counter:
    """Upsert odds on (match, bookmaker, market, timing); return rows per (market, timing)."""
    rows: list[dict] = []
    counts: Counter = Counter()
    for m in matches:
        match_id = match_ids[(m.season, m.home_team, m.away_team)]
        for o in m.odds:
            rows.append(
                {
                    "match_id": match_id,
                    "bookmaker": o.bookmaker,
                    "market": o.market,
                    "timing": o.timing,
                    "line": o.line,
                    "price_1": o.price_1,
                    "price_x": o.price_x,
                    "price_2": o.price_2,
                }
            )
            counts[(o.market, o.timing)] += 1

    for start in range(0, len(rows), _ODDS_CHUNK):
        stmt = insert(Odds).values(rows[start : start + _ODDS_CHUNK])
        stmt = stmt.on_conflict_do_update(
            constraint="uq_odds_match_book_market_timing",
            set_={c: getattr(stmt.excluded, c) for c in ("line", "price_1", "price_x", "price_2")},
        )
        db.execute(stmt)
    return counts


def ingest_season(
    db: Session, season: str, matches: list[ParsedMatch], skipped: list[SkippedRow]
) -> SeasonReport:
    """Load one season's parsed matches and odds. Safe to call repeatedly."""
    report = SeasonReport(season=season, skipped=list(skipped))
    if matches:
        team_ids = upsert_teams(db, {m.home_team for m in matches} | {m.away_team for m in matches})
        match_ids = upsert_matches(db, matches, team_ids)
        report.odds_by_key = upsert_odds(db, matches, match_ids)
        report.matches = len(match_ids)
    db.flush()
    return report


def ingest_current_season(db: Session, data_dir: Path, today: date | None = None) -> SeasonReport | None:
    """Re-download the current season's CSV and upsert it (results, closing odds); commits.

    Returns None when the season's CSV is not available upstream and nothing is cached.
    """
    year = fd_csv.current_season_start(today)
    label = fd_csv.season_label(year)
    path = fd_csv.fetch_season(year, data_dir, today=today)
    if path is None:
        return None
    matches, skipped = fd_csv.parse_matches(fd_csv.read_csv(path), label)
    report = ingest_season(db, label, matches, skipped)
    db.commit()
    return report


def ingest_fixture_odds(db: Session, path: Path, season: str) -> dict[str, int]:
    """Store the pre-match odds of the upcoming-fixtures CSV on the scheduled matches we already have.

    Only "pre" odds are written, and only for matches that exist, are still scheduled and match on
    (season, home, away); the match rows themselves are never changed. Only Div == E0 rows are read: other
    divisions share club names (West Ham, Wolves...) and must never attach their odds to a Premier League match.
    Flushes, never commits.
    """
    frame = fd_csv.read_csv(path)
    if "Div" in frame.columns:  # the file lists every division: only the Premier League (E0) belongs here
        frame = frame[frame["Div"].astype(str).str.strip() == fd_csv.PREMIER_LEAGUE_DIV].reset_index(drop=True)
    parsed, skipped = fd_csv.parse_matches(frame, season)
    teams = {t.name: t.id for t in db.scalars(select(Team))}
    counts = {"rows": len(parsed), "matched": 0, "odds": 0, "unmatched": 0}
    rows: list[dict] = []
    for m in parsed:
        match = None
        if m.home_team in teams and m.away_team in teams:
            match = db.scalar(select(Match).where(Match.season == season, Match.home_team_id == teams[m.home_team],
                                                  Match.away_team_id == teams[m.away_team]))
        if match is None or match.status != "scheduled":
            counts["unmatched"] += 1
            continue
        counts["matched"] += 1
        for o in m.odds:
            if o.timing == "pre":
                rows.append({"match_id": match.id, "bookmaker": o.bookmaker, "market": o.market, "timing": "pre",
                             "line": o.line, "price_1": o.price_1, "price_x": o.price_x, "price_2": o.price_2})
    if rows:
        stmt = insert(Odds).values(rows)
        db.execute(stmt.on_conflict_do_update(
            constraint="uq_odds_match_book_market_timing",
            set_={c: getattr(stmt.excluded, c) for c in ("line", "price_1", "price_x", "price_2")}))
    counts["odds"] = len(rows)
    db.flush()
    return counts
