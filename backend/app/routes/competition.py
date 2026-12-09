from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.controllers import competition_controller
from app.core.database import get_db
from app.schemas.competition import CompetitionOut

router = APIRouter(tags=["competition"])


@router.get("/competition", response_model=CompetitionOut)
def competition(db: Session = Depends(get_db)):
    return competition_controller.get_competition(db)
