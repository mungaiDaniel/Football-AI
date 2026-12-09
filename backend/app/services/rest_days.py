"""Rest days before each match, counting every match we know a team played.

A team's rest is the number of days since its previous match of ANY tracked competition
(Premier League plus whatever European fixtures were ingested), capped at REST_CAP so that
a long summer break is just "fully rested". The midweek-European flag says the team played
a European match in the 4 days before kick-off.

Only matches strictly before a match's date are used, so there is no look-ahead.
"""

import numpy as np
import pandas as pd

REST_CAP = 14
EURO_WINDOW_DAYS = 4


def _long(domestic: pd.DataFrame) -> pd.DataFrame:
    sides = [
        domestic[["match_id", "date", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
        domestic[["match_id", "date", "away_team_id"]].rename(columns={"away_team_id": "team_id"}),
    ]
    return pd.concat(sides, ignore_index=True)


def _previous(side: pd.DataFrame, known: pd.DataFrame, tolerance: pd.Timedelta | None = None) -> pd.Series:
    """For each (team_id, date) in `side`, the latest earlier date in `known` for that team."""
    left = side[["team_id", "date"]].reset_index().sort_values("date")
    right = known[["team_id", "date"]].drop_duplicates().rename(columns={"date": "previous"})
    right = right.sort_values("previous")
    merged = pd.merge_asof(
        left, right, left_on="date", right_on="previous", by="team_id",
        direction="backward", allow_exact_matches=False, tolerance=tolerance,
    )
    return merged.set_index("index")["previous"]


def rest_table(domestic: pd.DataFrame, european: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rest days and midweek-European flags for every domestic match.

    domestic: match_id, date, home_team_id, away_team_id (dates as datetime64, any time of day
    is dropped). european: date, home_team_id, away_team_id (a team id may be null for a non-PL
    side). Returns a frame indexed by match_id with home_rest, away_rest (days, capped),
    home_euro, away_euro (bool).
    """
    dom = domestic.copy()
    dom["date"] = pd.to_datetime(dom["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    if european is None or european.empty:
        euro_long = pd.DataFrame({"team_id": pd.Series(dtype="int64"), "date": pd.Series(dtype="datetime64[ns]")})
    else:
        euro = european.copy()
        euro["date"] = pd.to_datetime(euro["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
        euro_long = pd.concat([
            euro[["date", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
            euro[["date", "away_team_id"]].rename(columns={"away_team_id": "team_id"}),
        ], ignore_index=True).dropna(subset=["team_id"])
        euro_long["team_id"] = euro_long["team_id"].astype("int64")

    dom_long = _long(dom)[["team_id", "date"]]
    known = pd.concat([dom_long, euro_long], ignore_index=True)

    out = pd.DataFrame(index=dom["match_id"].to_numpy())
    for side in ("home", "away"):
        s = pd.DataFrame({"team_id": dom[f"{side}_team_id"].to_numpy(), "date": dom["date"].to_numpy()})
        prev = _previous(s, known)
        days = (s["date"] - prev).dt.days.astype("float64")
        out[f"{side}_rest"] = days.fillna(REST_CAP).clip(upper=REST_CAP).to_numpy()
        if len(euro_long):
            prev_euro = _previous(s, euro_long, tolerance=pd.Timedelta(days=EURO_WINDOW_DAYS))
            out[f"{side}_euro"] = prev_euro.notna().to_numpy()
        else:
            out[f"{side}_euro"] = np.zeros(len(s), dtype=bool)
    out.index.name = "match_id"
    return out
