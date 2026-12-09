import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError

from app.core.database import Base, engine
import app.models  # noqa: F401

EXPECTED_TABLES = {"teams", "matches", "odds", "model_runs", "predictions", "market_prices"}


def test_models_register_all_tables() -> None:
    assert EXPECTED_TABLES <= set(Base.metadata.tables)


def test_match_unique_constraint_declared() -> None:
    cols = {
        tuple(c.name for c in con.columns)
        for con in Base.metadata.tables["matches"].constraints
        if con.__class__.__name__ == "UniqueConstraint"
    }
    assert ("season", "home_team_id", "away_team_id") in cols


def test_tables_exist_after_migration() -> None:
    """Requires `alembic upgrade head` to have been run against DATABASE_URL."""
    try:
        existing = set(inspect(engine).get_table_names())
    except OperationalError as exc:
        pytest.skip(f"database not reachable: {exc.orig}")
    assert EXPECTED_TABLES <= existing
