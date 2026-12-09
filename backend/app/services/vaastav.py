"""Per-player, per-fixture Fantasy Premier League history from github.com/vaastav/Fantasy-Premier-League.

One row per player per fixture: minutes played, goals, assists (and xG/xA in the seasons that
have them). The files are downloaded once per season into data/raw/vaastav/ and never
re-fetched (past seasons do not change). Seasons before 2019/20 carry no team column in the
gameweek file, so each FPL team id is matched to a club by comparing its (date, home/away)
pattern with our own match table; a poor match raises instead of guessing.

Only used to describe who was around BEFORE a match; the match's own rows are never a feature
for that match (see services/availability_features.py).
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.core.config import settings
from app.services.team_names import UnknownTeamError, canonical_name

BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
FIRST_SEASON = "2016-2017"  # the first season the repository has gameweek files for
POSITIONS = {"GK": "GKP", "GKP": "GKP", "DEF": "DEF", "MID": "MID", "FWD": "FWD", 1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
MIN_SQUAD_ROWS = 8  # players on one fixture before it counts as that team's fixture
MIN_TEAM_MATCH = 0.85  # share of an FPL team's (date, home/away) pairs that must agree with one club

COLUMNS = ["season", "date", "player", "club", "fpl_team", "position", "minutes", "goals", "assists", "xg", "xa", "was_home"]


class VaastavError(Exception):
    """The files could not be downloaded or do not look as expected."""


def folder_name(season: str) -> str:
    """'2016-2017' -> '2016-17' (the repository's folder naming)."""
    return f"{season[:4]}-{season[7:]}"


def _download(client: httpx.Client, season: str, name: str, directory: Path) -> str | None:
    """File text from the cache, else downloaded once and cached. None if the repository lacks it (404)."""
    path = directory / folder_name(season) / name.replace("/", "_")
    if path.exists():
        return _decode(path.read_bytes())
    try:
        resp = client.get(f"{BASE}/{folder_name(season)}/{name}")
    except httpx.HTTPError as exc:
        raise VaastavError(f"could not reach GitHub for {season}/{name}: {exc}") from exc
    if resp.status_code == 404:
        return None
    if resp.status_code != 200:
        raise VaastavError(f"GitHub returned {resp.status_code} for {season}/{name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return _decode(resp.content)


def _decode(raw: bytes) -> str:
    """Some seasons' files are UTF-8, some Latin-1."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def clean_name(raw: str) -> str:
    """'Aaron_Cresswell' / 'Aaron Cresswell_123' -> 'aaron cresswell' (stable across seasons)."""
    return re.sub(r"\s+\d+$", "", raw.replace("_", " ")).strip().lower()


def _read(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), low_memory=False)


def normalise(gw: pd.DataFrame, season: str, raw_players: pd.DataFrame | None) -> pd.DataFrame:
    """Common shape for any season's gameweek file (see COLUMNS). `club` is None where unknown."""
    gw = gw.copy()
    if "GW" not in gw.columns and "round" in gw.columns:
        gw["GW"] = gw["round"]
    gw = gw[gw["kickoff_time"].notna()]
    out = pd.DataFrame({
        "season": season,
        "date": pd.to_datetime(gw["kickoff_time"], utc=True).dt.tz_localize(None).dt.normalize(),
        "player": gw["name"].astype(str).map(clean_name),
        "minutes": gw["minutes"].astype(float),
        "goals": gw["goals_scored"].astype(float),
        "assists": gw["assists"].astype(float),
        "was_home": gw["was_home"].astype(str).str.lower().eq("true"),
    })
    out["xg"] = gw["expected_goals"].astype(float) if "expected_goals" in gw else np.nan
    out["xa"] = gw["expected_assists"].astype(float) if "expected_assists" in gw else np.nan
    if "team" in gw.columns and "position" in gw.columns:
        out["fpl_team"] = np.nan
        out["position"] = gw["position"].map(POSITIONS)
        out["club"] = [_club(t) for t in gw["team"]]
    else:  # older seasons: team and position come from the season's player table
        if raw_players is None:
            raise VaastavError(f"{season}: no team column and no players_raw.csv to take it from")
        info = raw_players.set_index("id")[["team", "element_type"]]
        out["fpl_team"] = gw["element"].map(info["team"]).to_numpy()
        out["position"] = gw["element"].map(info["element_type"]).map(POSITIONS).to_numpy()
        out["club"] = None
    out = out[out["position"].notna()]
    return out[COLUMNS].reset_index(drop=True)


def _club(name: object) -> str | None:
    try:
        return canonical_name(str(name))
    except UnknownTeamError:
        return None


def assign_clubs(rows: pd.DataFrame, matches: pd.DataFrame, season: str) -> pd.DataFrame:
    """Fill `club` for a season whose file has FPL team ids, by matching fixture patterns.

    `matches` holds our matches (columns season, date, home_team, away_team as canonical
    names). For each FPL team and club, count the (date, home/away) pairs they share; the
    best one-to-one assignment wins. Raises if any team agrees on fewer than MIN_TEAM_MATCH
    of its own pairs.
    """
    mine = matches[matches["season"] == season]
    clubs = sorted(set(mine["home_team"]) | set(mine["away_team"]))
    pairs = {c: set() for c in clubs}
    for d, h, a in zip(mine["date"], mine["home_team"], mine["away_team"]):
        pairs[h].add((d, True))
        pairs[a].add((d, False))
    # The team in players_raw is the player's LAST club, so a mid-season transfer puts his old
    # club's fixtures under the new team. Real fixtures have a whole squad; stray ones have a few.
    counts = rows.groupby(["fpl_team", "date", "was_home"]).size().reset_index(name="n")
    fixtures = counts[counts["n"] >= MIN_SQUAD_ROWS]
    teams = sorted(fixtures["fpl_team"].dropna().unique())
    theirs = {t: set(zip(g["date"], g["was_home"])) for t, g in fixtures.groupby("fpl_team")}
    score = np.array([[len(theirs[t] & pairs[c]) for c in clubs] for t in teams], dtype=float)
    r, c = linear_sum_assignment(-score)
    mapping = {}
    for i, j in zip(r, c):
        share = score[i, j] / max(len(theirs[teams[i]]), 1)
        if share < MIN_TEAM_MATCH:
            raise VaastavError(f"{season}: FPL team {teams[i]} matches {clubs[j]} on only {share:.0%} of its fixtures")
        mapping[teams[i]] = clubs[j]
    out = rows.copy()
    out["club"] = out["fpl_team"].map(mapping)
    # keep only rows that sit on a fixture that club really played (drops the transferred players' old-club rows)
    real = set().union(*({(c, d, h) for d, h in ps} for c, ps in pairs.items()))
    keep = [(c, d, h) in real for c, d, h in zip(out["club"], out["date"], out["was_home"])]
    return out[keep].reset_index(drop=True)


def load_seasons(
    seasons: list[str], matches: pd.DataFrame, *, client: httpx.Client | None = None, directory: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Normalised rows for each season that exists, plus a note per season that could not be loaded.

    `matches`: our matches (season, date, home_team, away_team) for the club assignment.
    A season missing from the repository, or failing to load, is reported, never faked.
    """
    directory = directory or settings.DATA_DIR / "raw" / "vaastav"
    http = client or httpx.Client(timeout=60, follow_redirects=True)
    frames, notes = [], {}
    for season in seasons:
        try:
            text = _download(http, season, "gws/merged_gw.csv", directory)
            if text is None:
                notes[season] = "not in the repository"
                continue
            header = text.split("\n", 1)[0].replace('"', "").strip().split(",")
            raw = None
            if "team" not in header:
                players_text = _download(http, season, "players_raw.csv", directory)
                raw = _read(players_text) if players_text else None
            rows = normalise(_read(text), season, raw)
            if rows["club"].isna().all():
                rows = assign_clubs(rows, matches, season)
            unknown = rows["club"].isna().mean()
            if unknown > 0.02:
                raise VaastavError(f"{unknown:.0%} of rows have no club")
            frames.append(rows[rows["club"].notna()])
        except (VaastavError, ValueError, KeyError) as exc:
            notes[season] = f"{type(exc).__name__}: {exc}"
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return data, notes
