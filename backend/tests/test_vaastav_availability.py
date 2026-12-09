"""vaastav player histories and the "missing strength" features (recorded rows, no live calls).

tests/fixtures/vaastav/ holds trimmed real files: 2016-17 (old layout: no team column, teams
as FPL ids; Arsenal, Leicester, Liverpool, gameweeks 1-4) and 2020-21 (new layout: team names;
Arsenal and Man City, gameweeks 1-3).
"""

import shutil
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from app.services import availability_features as af
from app.services import vaastav

FIXTURES = Path(__file__).parent / "fixtures" / "vaastav"
CLUBS = {1: "Arsenal", 8: "Leicester City", 9: "Liverpool"}


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    shutil.copytree(FIXTURES, tmp_path / "vaastav")  # same layout as data/raw/vaastav/<season>/gws_merged_gw.csv
    return tmp_path / "vaastav"


def our_matches_2016() -> pd.DataFrame:
    """Our match table for the fixture's teams, built from the same fixtures (home/away from `was_home`)."""
    gw = pd.read_csv(FIXTURES / "2016-17" / "gws_merged_gw.csv")
    raw = pd.read_csv(FIXTURES / "2016-17" / "players_raw.csv").set_index("id")["team"]
    gw["team"] = gw["element"].map(raw)
    gw["date"] = pd.to_datetime(gw["kickoff_time"]).dt.tz_localize(None).dt.normalize()
    rows = set()
    for t, d, home, opp in gw[["team", "date", "was_home", "opponent_team"]].drop_duplicates().itertuples(index=False):
        mine, theirs = CLUBS.get(t, f"Club {t}"), CLUBS.get(opp, f"Club {opp}")
        rows.add(("2016-2017", d, mine, theirs) if home else ("2016-2017", d, theirs, mine))
    return pd.DataFrame(sorted(rows), columns=["season", "date", "home_team", "away_team"])


def test_old_layout_gets_clubs_by_matching_fixture_patterns(cache: Path) -> None:
    def no_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError("the cached files should have been used")

    data, notes = vaastav.load_seasons(["2016-2017"], our_matches_2016(), directory=cache,
                                       client=httpx.Client(transport=httpx.MockTransport(no_network)))
    assert notes == {}
    assert set(data["club"]) == {"Arsenal", "Leicester City", "Liverpool"}
    assert set(data.columns) == set(vaastav.COLUMNS)
    arsenal = data[(data["club"] == "Arsenal") & (data["date"] == "2016-08-14")]
    assert len(arsenal) >= 8 and arsenal["was_home"].all()
    assert set(data["position"]) <= {"GKP", "DEF", "MID", "FWD"}
    assert (data["minutes"] >= 0).all() and data["xg"].isna().all()  # no xG in 2016/17


def test_new_layout_uses_the_team_column(cache: Path) -> None:
    data, notes = vaastav.load_seasons(["2020-2021"], pd.DataFrame(columns=["season", "date", "home_team", "away_team"]),
                                       directory=cache)
    assert notes == {} and set(data["club"]) == {"Arsenal", "Manchester City"}  # "Man City" is mapped
    assert set(data["position"]) == {"GKP", "DEF", "MID", "FWD"}  # "GK" is normalised
    assert data["date"].min() == pd.Timestamp("2020-09-12")


def test_a_poor_fixture_match_is_an_error_not_a_guess(cache: Path) -> None:
    wrong = our_matches_2016().assign(date=lambda d: d["date"] + pd.Timedelta(days=3))
    data, notes = vaastav.load_seasons(["2016-2017"], wrong, directory=cache)
    assert data.empty and "matches" in notes["2016-2017"] and "fixtures" in notes["2016-2017"]


def test_files_are_downloaded_once_then_cached_and_a_missing_season_is_reported(tmp_path: Path) -> None:
    body = (FIXTURES / "2020-21" / "gws_merged_gw.csv").read_bytes()
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "2020-21" in str(request.url):
            return httpx.Response(200, content=body)
        return httpx.Response(404, text="404: Not Found")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    empty = pd.DataFrame(columns=["season", "date", "home_team", "away_team"])
    first, notes = vaastav.load_seasons(["2020-2021", "2010-2011"], empty, directory=tmp_path, client=client)
    again, _ = vaastav.load_seasons(["2020-2021"], empty, directory=tmp_path, client=client)
    assert len(first) == len(again) > 0 and notes == {"2010-2011": "not in the repository"}
    assert seen.count("https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/2020-21/gws/merged_gw.csv") == 1
    failing = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    _, notes = vaastav.load_seasons(["2019-2020"], empty, directory=tmp_path, client=failing)
    assert "500" in notes["2019-2020"]


def test_names_are_stable_across_spellings_and_encodings() -> None:
    assert vaastav.clean_name("Aaron_Cresswell") == vaastav.clean_name("Aaron Cresswell") == "aaron cresswell"
    assert vaastav.clean_name("Danny Ward_12") == "danny ward"
    assert vaastav._decode("Mesut Özil".encode("latin-1")) == "Mesut Özil"  # not valid UTF-8: falls back
    assert vaastav._decode("Mesut Özil".encode("utf-8")) == "Mesut Özil"


# ------------------------------------------------------------------ missing strength


def squad(minutes: dict[str, float], goals: dict[str, float] | None = None, assists: dict[str, float] | None = None,
          gk: str = "keeper a") -> pd.DataFrame:
    """One match's player rows: a goalkeeper, defenders d1..d3, attackers named in `minutes`."""
    rows = [(gk, "GKP", minutes.get(gk, 90.0)), *((f"d{i}", "DEF", minutes.get(f"d{i}", 90.0)) for i in (1, 2, 3))]
    rows += [(p, "FWD", m) for p, m in minutes.items() if p not in {gk, "d1", "d2", "d3"}]
    df = pd.DataFrame(rows, columns=["player", "position", "minutes"])
    df["goals"] = df["player"].map(goals or {}).fillna(0.0)
    df["assists"] = df["player"].map(assists or {}).fillna(0.0)
    df["xg"] = np.nan
    df["xa"] = np.nan
    return df


def test_a_star_who_missed_the_last_match_is_missing_strength() -> None:
    star_in = squad({"star": 90, "other": 90}, goals={"star": 1, "other": 0})
    history = [star_in, star_in, squad({"star": 0, "other": 90})]
    f = af.team_features(history)
    # star: 2 goals-weighted matches (k = 1 and 2 back); other: nothing -> all the attack is missing
    assert f["miss_att"] == pytest.approx(1.0) and f["scorer_missing"] == 1.0 and f["gk_changed"] == 0.0
    assert f["avail_n"] == 3
    healthy = af.team_features([star_in, star_in, star_in])
    assert healthy["miss_att"] == 0.0 and healthy["scorer_missing"] == 0.0


def test_attacking_share_uses_decayed_goals_plus_assists() -> None:
    a = squad({"a": 90, "b": 90}, goals={"a": 1.0}, assists={"b": 1.0})  # both contribute 1
    off = squad({"a": 0, "b": 90})  # a missed the last match
    f = af.team_features([a, a, off])
    # a: 1*0.85 + 1*0.85**2 ; b: same. a is missing -> exactly half the attack
    assert f["miss_att"] == pytest.approx(0.5)
    xg_rows = a.assign(xg=[0, 0, 0, 0, 0.9, 0.1], xa=[0, 0, 0, 0, 0.0, 0.0], goals=5.0)  # xG/xA win where present
    assert af._contribution(xg_rows)[4:].tolist() == [0.9, 0.1]


def test_defensive_share_and_goalkeeper_change() -> None:
    normal = squad({}, gk="keeper a")
    sub_gk = squad({"keeper a": 0, "keeper b": 90}, gk="keeper a")
    f = af.team_features([normal, normal, sub_gk])
    assert f["gk_changed"] == 1.0  # the regular keeper did not play last time
    assert 0 < f["miss_def"] < 0.4  # one of four defensive players, decayed
    assert af.team_features([normal, normal, normal])["gk_changed"] == 0.0


def test_the_window_is_the_last_eight_matches_and_empty_history_is_unknown() -> None:
    old_star = squad({"old": 90, "x": 90}, goals={"old": 5})
    quiet = squad({"old": 0, "x": 90}, goals={"x": 0})
    f = af.team_features([old_star] + [quiet] * 8)  # the star's goals are 9 matches back: outside the window
    assert f["avail_n"] == 8 and f["scorer_missing"] != f["scorer_missing"]  # nobody scored in the window: NaN
    empty = af.team_features([])
    assert np.isnan(empty["miss_att"]) and empty["avail_n"] == 0


def make_world() -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.to_datetime(["2020-01-01", "2020-01-08", "2020-01-15", "2020-01-22", "2020-08-30"])
    matches = pd.DataFrame({"match_id": range(1, 6), "date": days, "home_team": "Alpha", "away_team": "Beta"})
    rows = []
    for k, d in enumerate(days[:4]):
        for club, star in (("Alpha", "a star"), ("Beta", "b star")):
            out = k == 3 and club == "Alpha"  # Alpha's star misses 22 Jan
            sq = squad({star: 0 if out else 90, f"{club} other": 90}, goals={star: 1.0})
            sq["club"], sq["date"] = club, d
            rows.append(sq)
    return matches, pd.concat(rows, ignore_index=True)


def test_features_for_each_match_use_only_strictly_earlier_matches() -> None:
    matches, apps = make_world()
    t = af.availability_table(matches, apps)
    assert t.loc[1, "avail_n_h"] == 0 and np.isnan(t.loc[1, "miss_att_h"])  # first match: nothing earlier
    assert t.loc[3, "avail_n_h"] == 2
    assert t.loc[4, "miss_att_h"] == 0.0  # 22 Jan itself: the star was fit before it
    assert t.loc[5, "avail_n_h"] == 0 or np.isnan(t.loc[5, "miss_att_h"])  # 30 Aug: after the summer gap, unknown
    # the match's own appearance rows must not leak: remove 22 Jan's rows and rows before it are unchanged
    cut = apps[apps["date"] < "2020-01-22"]
    t2 = af.availability_table(matches, cut)
    for col in ("miss_att_h", "miss_def_a", "scorer_missing_h"):
        assert t.loc[[1, 2, 3, 4], col].fillna(-9).tolist() == t2.loc[[1, 2, 3, 4], col].fillna(-9).tolist()


def test_the_star_missing_last_time_shows_up_in_the_next_matches_features() -> None:
    matches, apps = make_world()
    matches = pd.concat([matches, pd.DataFrame({"match_id": [6], "date": [pd.Timestamp("2020-01-29")],
                                                "home_team": ["Alpha"], "away_team": ["Beta"]})])
    t = af.availability_table(matches, apps)
    assert t.loc[6, "scorer_missing_h"] == 1.0 and t.loc[6, "miss_att_h"] > 0.2  # Alpha's star missed 22 Jan
    assert t.loc[6, "scorer_missing_a"] == 0.0 and t.loc[6, "miss_att_a"] == 0.0
