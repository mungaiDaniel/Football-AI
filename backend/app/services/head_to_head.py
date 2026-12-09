"""Head-to-head record over the last meetings of two clubs.

For every match, the previous `window` meetings of the same two clubs (either venue, any
earlier date in our data) are summarised from each side's point of view: points per game and
goal difference per game. Only strictly earlier matches count.
"""

import numpy as np
import pandas as pd

WINDOW = 6


def head_to_head(matches: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Per-match head-to-head summary.

    matches: match_id, date, home_team_id, away_team_id, home_goals, away_goals (finished).
    Returns a frame indexed by match_id with
      h2h_n                  meetings used (0..window)
      h2h_ppg_h / h2h_ppg_a  points per game of the home / away side in those meetings
      h2h_gdpg_h / _a        goal difference per game of the home / away side (a = -h)
    The per-game values are NaN when h2h_n == 0.
    """
    df = matches.sort_values(["date", "match_id"])
    pair = np.minimum(df["home_team_id"], df["away_team_id"]).astype("int64") * 100000 + np.maximum(
        df["home_team_id"], df["away_team_id"]).astype("int64")
    cols: dict[str, list] = {k: [] for k in ("match_id", "h2h_n", "h2h_ppg_h", "h2h_ppg_a", "h2h_gdpg_h")}
    for _, group in df.groupby(pair.to_numpy(), sort=False):
        rows = list(group.itertuples())
        for k, row in enumerate(rows):
            past = rows[max(0, k - window):k]
            pts_h = pts_a = gd_h = 0
            for p in past:
                # goals of `row`'s home side in the earlier meeting p
                if p.home_team_id == row.home_team_id:
                    gf, ga = p.home_goals, p.away_goals
                else:
                    gf, ga = p.away_goals, p.home_goals
                pts_h += 3 if gf > ga else 1 if gf == ga else 0
                pts_a += 3 if ga > gf else 1 if gf == ga else 0
                gd_h += gf - ga
            n = len(past)
            cols["match_id"].append(row.match_id)
            cols["h2h_n"].append(n)
            cols["h2h_ppg_h"].append(pts_h / n if n else np.nan)
            cols["h2h_ppg_a"].append(pts_a / n if n else np.nan)
            cols["h2h_gdpg_h"].append(gd_h / n if n else np.nan)
    out = pd.DataFrame(cols).set_index("match_id").sort_index()
    out["h2h_gdpg_a"] = -out["h2h_gdpg_h"]
    return out
