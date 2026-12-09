from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.controllers import team_controller
from app.core.database import get_db

router = APIRouter(tags=["seasons"])


@router.get("/seasons")
def seasons(db: Session = Depends(get_db)) -> list[str]:
    return team_controller.list_seasons(db)
