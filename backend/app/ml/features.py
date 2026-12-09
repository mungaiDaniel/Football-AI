"""Load the finished matches a model is allowed to learn from.

Rule (CLAUDE.md): a model predicting a match may only see matches *before* it, so the
loader filters strictly on `date < cutoff`.
"""

from datetime import date

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app.models import Match, Team
from app.services.footballdata_csv import current_season_start

COLUMNS = [
    "match_id",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "ht_home_goals",
    "ht_away_goals",
]


def _with_half_goals(
    matches: pd.DataFrame, home: pd.Series, away: pd.Series, valid: pd.Series
) -> pd.DataFrame:
    out = matches.loc[valid].copy()
    out["home_goals"] = home.loc[valid].astype("int64")
    out["away_goals"] = away.loc[valid].astype("int64")
    return out


def half_time_frame(matches: pd.DataFrame) -> pd.DataFrame:
    """Training frame for the first-half model: home_goals/away_goals are the HALF-TIME goals.

    Rows without half-time goals, or with half-time goals above the full-time score
    (bad data), are dropped. Everything else (dates, teams) is unchanged, so the same
    cutoff and decay weights apply.
    """
    ht_h, ht_a = matches["ht_home_goals"], matches["ht_away_goals"]
    valid = (
        ht_h.notna() & ht_a.notna()
        & (ht_h.fillna(0) <= matches["home_goals"])
        & (ht_a.fillna(0) <= matches["away_goals"])
    )
    return _with_half_goals(matches, ht_h, ht_a, valid)


def second_half_frame(matches: pd.DataFrame) -> pd.DataFrame:
    """Training frame for the second-half model: goals are (full time - half time)."""
    ht_h, ht_a = matches["ht_home_goals"], matches["ht_away_goals"]
    valid = (
        ht_h.notna() & ht_a.notna()
        & (ht_h.fillna(0) <= matches["home_goals"])
        & (ht_a.fillna(0) <= matches["away_goals"])
    )
    return _with_half_goals(
        matches, matches["home_goals"] - ht_h, matches["away_goals"] - ht_a, valid
    )


def window_start(cutoff: date, seasons_back: int) -> date:
    """First day (1 August) of the season `seasons_back` seasons before the cutoff's season.

    With seasons_back=3 and a cutoff in December 2026 this is 2023-08-01, so the window
    holds three complete seasons plus the part of the current one already played.
    """
    return date(current_season_start(cutoff) - seasons_back, 8, 1)


def load_finished_matches(
    db: Session, cutoff: date, *, seasons_back: int | None = None
) -> pd.DataFrame:
    """Finished matches with date strictly before `cutoff`, oldest first.

    seasons_back limits how far back to go (see window_start); None loads everything.
    Returns the columns in COLUMNS; `date` is datetime64 and goals are integers
    (half-time goals are nullable Int64).
    """
    home, away = aliased(Team), aliased(Team)
    stmt = (
        select(
            Match.id,
            Match.date,
            home.name,
            away.name,
            Match.home_goals,
            Match.away_goals,
            Match.ht_home_goals,
            Match.ht_away_goals,
        )
        .join(home, Match.home_team_id == home.id)
        .join(away, Match.away_team_id == away.id)
        .where(
            Match.status == "finished",
            Match.home_goals.is_not(None),
            Match.away_goals.is_not(None),
            Match.date < cutoff,
        )
        .order_by(Match.date, Match.id)
    )
    if seasons_back is not None:
        stmt = stmt.where(Match.date >= window_start(cutoff, seasons_back))

    df = pd.DataFrame(db.execute(stmt).all(), columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    for col in ("home_goals", "away_goals"):
        df[col] = df[col].astype("int64")
    for col in ("ht_home_goals", "ht_away_goals"):
        df[col] = df[col].astype("Int64")
    return df
