from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.controllers import health_controller
from app.core.database import get_db

router = APIRouter(tags=["health"])


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    return health_controller.check_health(db)
