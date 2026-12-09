from datetime import date

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from app.ml.features import (
    COLUMNS,
    half_time_frame,
    load_finished_matches,
    second_half_frame,
    window_start,
)
from app.models import Match, Team

SEASON = "1999-2000"


def test_window_start() -> None:
    assert window_start(date(2026, 12, 9), 3) == date(2023, 8, 1)
    assert window_start(date(2027, 3, 1), 3) == date(2023, 8, 1)  # still the 2026/27 season
    assert window_start(date(2026, 7, 31), 1) == date(2025, 8, 1)  # July belongs to the old season
    assert window_start(date(2026, 8, 1), 1) == date(2025, 8, 1)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"] * 5),
            "home_team": list("ABCDE"),
            "away_team": list("VWXYZ"),
            "home_goals": [3, 2, 1, 0, 2],
            "away_goals": [1, 2, 0, 0, 1],
            "ht_home_goals": pd.array([1, 0, pd.NA, 0, 3], dtype="Int64"),  # row C missing, row E bad (3 > 2)
            "ht_away_goals": pd.array([0, 2, 0, 0, 0], dtype="Int64"),
        }
    )


def test_half_time_frame_uses_half_time_goals_and_drops_bad_rows() -> None:
    out = half_time_frame(_frame())
    assert list(out["home_team"]) == ["A", "B", "D"]  # C has no HT goals, E has HT > FT
    assert list(out["home_goals"]) == [1, 0, 0]
    assert list(out["away_goals"]) == [0, 2, 0]
    assert out["home_goals"].dtype == "int64" and out["away_goals"].dtype == "int64"
    assert list(out["date"]) == list(_frame().loc[[0, 1, 3], "date"])  # dates untouched


def test_second_half_frame_is_full_time_minus_half_time() -> None:
    out = second_half_frame(_frame())
    assert list(out["home_team"]) == ["A", "B", "D"]
    assert list(out["home_goals"]) == [2, 2, 0]  # 3-1, 2-0, 0-0
    assert list(out["away_goals"]) == [1, 0, 0]  # 1-0, 2-2, 0-0
    assert (out["home_goals"] >= 0).all() and (out["away_goals"] >= 0).all()
    assert not _frame().equals(out)  # the input frame is left alone
    assert list(_frame()["home_goals"]) == [3, 2, 1, 0, 2]


def test_half_frames_of_empty_input() -> None:
    assert half_time_frame(_frame().iloc[0:0]).empty
    assert second_half_frame(_frame().iloc[0:0]).empty


@pytest.fixture
def seeded(db: Session) -> None:
    a, b = Team(name="Feature A"), Team(name="Feature B")
    db.add_all([a, b])
    db.flush()

    def add(season: str, day: date, status: str, hg: int | None, ag: int | None, ht=None) -> None:
        db.add(
            Match(
                season=season, date=day, home_team_id=a.id, away_team_id=b.id, status=status,
                home_goals=hg, away_goals=ag, ht_home_goals=ht, ht_away_goals=ht,
            )
        )

    # one fixture per season for the pair (unique constraint), covering a date range
    add("2020-2021", date(2020, 9, 1), "finished", 1, 0, ht=0)
    add("2021-2022", date(2021, 9, 1), "finished", 2, 2)
    add("2022-2023", date(2022, 9, 1), "finished", 0, 3)
    add("2023-2024", date(2023, 9, 1), "finished", 4, 1)
    add("2024-2025", date(2024, 9, 1), "scheduled", None, None)  # never loaded
    add("2025-2026", date(2025, 9, 1), "finished", 1, 1)
    db.flush()


def _ours(df):
    return df[df["home_team"] == "Feature A"]


def test_loads_finished_matches_strictly_before_cutoff(db: Session, seeded) -> None:
    df = _ours(load_finished_matches(db, date(2023, 9, 1)))
    assert list(df["date"].dt.date) == [date(2020, 9, 1), date(2021, 9, 1), date(2022, 9, 1)]

    on_the_day = _ours(load_finished_matches(db, date(2023, 9, 2)))
    assert date(2023, 9, 1) in set(on_the_day["date"].dt.date)  # day before cutoff is included
    assert _ours(load_finished_matches(db, date(2020, 9, 1))).empty  # the cutoff day is not


def test_scheduled_matches_are_never_loaded(db: Session, seeded) -> None:
    df = _ours(load_finished_matches(db, date(2030, 1, 1)))
    assert date(2024, 9, 1) not in set(df["date"].dt.date)
    assert len(df) == 5


def test_seasons_back_limits_the_window(db: Session, seeded) -> None:
    # cutoff in the 2025/26 season, 2 seasons back -> from 2023-08-01
    df = _ours(load_finished_matches(db, date(2025, 12, 1), seasons_back=2))
    assert list(df["date"].dt.date) == [date(2023, 9, 1), date(2025, 9, 1)]


def test_columns_types_and_order(db: Session, seeded) -> None:
    df = load_finished_matches(db, date(2023, 9, 1))
    assert list(df.columns) == COLUMNS
    assert str(df["date"].dtype).startswith("datetime64")
    assert df["home_goals"].dtype == "int64" and df["away_goals"].dtype == "int64"
    assert df["date"].is_monotonic_increasing
    first = _ours(df).iloc[0]
    assert (first.home_team, first.away_team, first.home_goals, first.away_goals) == (
        "Feature A", "Feature B", 1, 0,
    )
    assert first.ht_home_goals == 0
    assert _ours(df).iloc[1].ht_home_goals is not None and str(_ours(df).iloc[1].ht_home_goals) == "<NA>"
