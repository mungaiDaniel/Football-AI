from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.controllers import fixture_controller
from app.core.database import get_db
from app.schemas.fixture import FixtureOut, SyncReportOut
from app.services.footballdata_api import FootballDataClient

router = APIRouter(prefix="/fixtures", tags=["fixtures"])


def get_football_data_client() -> FootballDataClient:
    return FootballDataClient()


@router.post("/sync", response_model=SyncReportOut)
def sync(
    refresh: bool = Query(default=False, description="bypass the 1-hour response cache"),
    db: Session = Depends(get_db),
    client: FootballDataClient = Depends(get_football_data_client),
):
    return fixture_controller.sync_current_season(db, client, refresh=refresh).to_schema()


@router.get("/upcoming", response_model=list[FixtureOut])
def upcoming(days: int = Query(default=14, ge=1, le=120), db: Session = Depends(get_db)):
    return fixture_controller.upcoming_fixtures(db, days)
