"""Who was missing from a team before a match, from earlier fixtures only.

For a team and a match on day D, look at the team's previous matches (dates strictly before
D), at most WINDOW of them, weighted DECAY**k (k = 0 for the most recent). Whoever played
no minutes in the most recent one (L) but contributed earlier in the window counts as
"missing" now. That uses nobody's minutes from the match itself, and nothing a forecaster
could not know days ahead apart from the previous fixture: absences persist, so "was out
last time" is the leak-free stand-in for "is out this time". The match's own line-up (known
about an hour before kick-off) is deliberately NOT used.

Per team and match:

  miss_att       share of the window's decayed attacking contribution (goals + assists; xG + xA
                 where the season has them) from players who did not play in L
  miss_def       the same share for decayed minutes of goalkeepers and defenders
  gk_changed     1 if the goalkeeper with the most decayed minutes did not play in L
  scorer_missing 1 if the window's top scorer did not play in L
  avail_n        how many previous matches the window held

After a gap of more than GAP_DAYS since L (the summer) nothing is known and the values are NaN,
which the model fills with the training mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 8
DECAY = 0.85
GAP_DAYS = 45
FEATURE_COLUMNS = ["miss_att", "miss_def", "gk_changed", "scorer_missing", "avail_n"]


def _contribution(rows: pd.DataFrame) -> np.ndarray:
    """xG + xA where both exist, else goals + assists."""
    xg = rows["xg"].to_numpy(float)
    xa = rows["xa"].to_numpy(float)
    has_x = ~np.isnan(xg) & ~np.isnan(xa)
    return np.where(has_x, np.nan_to_num(xg) + np.nan_to_num(xa), rows["goals"].to_numpy(float) + rows["assists"].to_numpy(float))


def team_features(history: list[pd.DataFrame]) -> dict[str, float]:
    """Features from a team's previous matches, most recent LAST. Each frame is one match's player rows."""
    if not history:
        return {"miss_att": np.nan, "miss_def": np.nan, "gk_changed": np.nan, "scorer_missing": np.nan, "avail_n": 0}
    window = history[-WINDOW:]
    last = window[-1]
    played_last = set(last.loc[last["minutes"] > 0, "player"])
    att: dict[str, float] = {}
    mins: dict[str, float] = {}
    goals: dict[str, float] = {}
    gk_mins: dict[str, float] = {}
    for k, rows in enumerate(reversed(window)):  # k = 0 is the most recent match
        w = DECAY ** k
        contrib = _contribution(rows)
        for player, pos, m, g, c in zip(rows["player"], rows["position"], rows["minutes"], rows["goals"], contrib):
            att[player] = att.get(player, 0.0) + w * float(c)
            goals[player] = goals.get(player, 0.0) + w * float(g)
            if pos in ("DEF", "GKP"):
                mins[player] = mins.get(player, 0.0) + w * float(m)
            if pos == "GKP":
                gk_mins[player] = gk_mins.get(player, 0.0) + w * float(m)
    total_att = sum(att.values())
    total_def = sum(mins.values())
    miss_att = sum(v for p, v in att.items() if p not in played_last) / total_att if total_att > 0 else np.nan
    miss_def = sum(v for p, v in mins.items() if p not in played_last) / total_def if total_def > 0 else np.nan
    gk_changed = np.nan
    if gk_mins and max(gk_mins.values()) > 0:
        regular = max(gk_mins, key=gk_mins.get)
        gk_changed = float(regular not in played_last)
    scorer_missing = np.nan
    if goals and max(goals.values()) > 0:
        top = max(goals, key=goals.get)
        scorer_missing = float(top not in played_last)
    return {"miss_att": miss_att, "miss_def": miss_def, "gk_changed": gk_changed,
            "scorer_missing": scorer_missing, "avail_n": len(window)}


def availability_table(matches: pd.DataFrame, appearances: pd.DataFrame) -> pd.DataFrame:
    """Features for every match, indexed by match_id, columns {feature}_h and {feature}_a.

    `matches`: match_id, date, home_team, away_team (canonical club names), any order.
    `appearances`: services.vaastav rows (club, date, player, position, minutes, goals, ...).
    A team's "previous matches" are the ones in `matches` dated strictly before the match
    that also have rows in `appearances`.
    """
    by_team_date = {
        (club, date): grp for (club, date), grp in appearances.groupby(["club", "date"], sort=False)
    }
    fixtures: dict[str, list[pd.Timestamp]] = {}
    for d, h, a in zip(matches["date"], matches["home_team"], matches["away_team"]):
        fixtures.setdefault(h, []).append(d)
        fixtures.setdefault(a, []).append(d)
    known = {club: sorted({d for d in dates if (club, d) in by_team_date}) for club, dates in fixtures.items()}

    cache: dict[tuple[str, pd.Timestamp], dict[str, float]] = {}

    def features(club: str, day: pd.Timestamp) -> dict[str, float]:
        key = (club, day)
        if key not in cache:
            earlier = [d for d in known.get(club, []) if d < day]
            if earlier and (day - earlier[-1]).days > GAP_DAYS:
                earlier = []
            cache[key] = team_features([by_team_date[(club, d)] for d in earlier[-WINDOW:]])
        return cache[key]

    rows = []
    for mid, d, h, a in zip(matches["match_id"], matches["date"], matches["home_team"], matches["away_team"]):
        fh, fa = features(h, d), features(a, d)
        rows.append({"match_id": mid, **{f"{k}_h": v for k, v in fh.items()}, **{f"{k}_a": v for k, v in fa.items()}})
    return pd.DataFrame(rows).set_index("match_id")
