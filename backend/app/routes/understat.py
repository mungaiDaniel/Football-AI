from fastapi import APIRouter

from app.controllers import understat_controller
from app.schemas.understat import UnderstatStatusOut

router = APIRouter(prefix="/understat", tags=["understat"])


@router.get("/status", response_model=UnderstatStatusOut)
def status():
    """Whether the daily check has seen Understat's xG endpoint return data. Makes no request to Understat."""
    return understat_controller.status()
