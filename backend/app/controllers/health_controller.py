from sqlalchemy import text
from sqlalchemy.orm import Session


def check_health(db: Session) -> dict[str, str]:
    """Run SELECT 1 and report API and database status."""
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:  # report any DB failure instead of raising
        return {"status": "ok", "db": "error", "message": str(exc)}
    return {"status": "ok", "db": "ok"}
