"""The competition's name and emblem URL, cached in the app_settings table.

The emblem URL comes from the football-data.org response during a fixture sync. Until a
sync has run there is no emblem, so the endpoint falls back to defaults with a null URL.
"""

from datetime import date
from typing import Any

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import AppSetting
from app.schemas.competition import CompetitionOut
from app.services import footballdata_csv as fd_csv

SETTING_KEY = "competition"
DEFAULT_NAME = "Premier League"
DEFAULT_CODE = "PL"


def save_competition(db: Session, competition: dict[str, Any] | None) -> bool:
    """Store name/code/emblem from an API `competition` object. Flushes; caller commits.

    Returns False (and stores nothing) when the object has no usable emblem or name.
    """
    if not competition:
        return False
    name, emblem = competition.get("name"), competition.get("emblem")
    if not name or not emblem:
        return False
    value = {"name": name, "code": competition.get("code") or DEFAULT_CODE, "emblem_url": emblem}
    stmt = insert(AppSetting).values(key=SETTING_KEY, value=value)
    db.execute(stmt.on_conflict_do_update(index_elements=[AppSetting.key], set_={"value": value}))
    db.flush()
    return True


def get_competition(db: Session, today: date | None = None) -> CompetitionOut:
    """Competition name, emblem URL (if known) and the current season label."""
    setting = db.get(AppSetting, SETTING_KEY)
    stored = setting.value if setting else {}
    return CompetitionOut(
        name=stored.get("name", DEFAULT_NAME),
        code=stored.get("code", DEFAULT_CODE),
        emblem_url=stored.get("emblem_url"),
        current_season=fd_csv.season_label(fd_csv.current_season_start(today)),
    )
