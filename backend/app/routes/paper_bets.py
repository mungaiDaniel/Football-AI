from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.controllers import paper_bet_controller
from app.core.database import get_db
from app.schemas.market import PaperBetsOut

router = APIRouter(prefix="/paper-bets", tags=["paper-bets"])


@router.get("", response_model=PaperBetsOut)
def paper_bets(limit: int = Query(default=200, ge=1, le=2000), db: Session = Depends(get_db)):
    """Hypothetical 1-unit bets and how they are doing, per model. Nothing is ever placed anywhere."""
    return paper_bet_controller.overview(db, limit)
